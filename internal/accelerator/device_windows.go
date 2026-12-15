package accelerator

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
)

type Device struct {
	Provider string
	Runtime  string
	EPDir    string
	cmd      *exec.Cmd
	in       io.WriteCloser
	out      io.ReadCloser
	dir      string
	features []int16
	reply    []byte
	net      *nnue.Net
	input    []byte
}

func packageDir(variable, pattern string) (string, error) {
	if p := os.Getenv(variable); p != "" {
		return filepath.Abs(p)
	}
	// Query the registered framework, including on machines where WindowsApps
	// itself cannot be enumerated by an unpackaged desktop application.
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", `[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); (Get-AppxPackage '`+pattern+`' | Where-Object Architecture -eq 'X64' | Sort-Object Version -Descending | Select-Object -First 1).InstallLocation`)
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("Windows ML discovery: %w", err)
	}
	p := strings.TrimSpace(string(out))
	if p == "" {
		return "", fmt.Errorf("%s not installed; set %s", pattern, variable)
	}
	return p, nil
}

func hasFile(dir, file string) bool {
	info, err := os.Stat(filepath.Join(dir, file))
	return err == nil && info.Mode().IsRegular()
}

// Resolve relative to the worker, never to the chess GUI's working directory.
func runtimeDir(worker string) (string, error) {
	if p := os.Getenv("SLOP_ORT_DIR"); p != "" {
		return filepath.Abs(p)
	}
	dir := filepath.Dir(worker)
	for _, p := range []string{filepath.Join(dir, "runtime"), dir} {
		if hasFile(p, "onnxruntime.dll") {
			return p, nil
		}
	}
	return packageDir("SLOP_ORT_DIR", "WindowsWorkload.WinMLShared.*")
}

func providerDir(worker, backend string) (string, error) {
	if backend == "gpu" {
		return "-", nil
	}
	dir := filepath.Join(filepath.Dir(worker), "runtime")
	if backend == "npu-intel" {
		if p := os.Getenv("SLOP_OPENVINO_DIR"); p != "" {
			return filepath.Abs(p)
		}
		return filepath.Join(dir, "openvino"), nil
	}
	if p := os.Getenv("SLOP_EP_DIR"); p != "" {
		return filepath.Abs(p)
	}
	if p := filepath.Join(dir, "vitisai"); os.Getenv("SLOP_VITIS_PACKAGE") == "" && hasFile(p, "onnxruntime_vitisai_ep.dll") {
		return p, nil
	}
	p, err := packageDir("SLOP_VITIS_PACKAGE", "WindowsWorkload.EP.AMD.VitisAI.Framework.*")
	if err != nil {
		return "", fmt.Errorf("missing runtime/vitisai/onnxruntime_vitisai_ep.dll; use the AMD ZIP or install the AMD VitisAI EP (%w)", err)
	}
	return filepath.Join(p, "ExecutionProvider"), nil
}

func Open(backend string, n *nnue.Net) (*Device, error) {
	switch backend {
	case "gpu", "npu", "npu-amd", "npu-intel":
	default:
		return nil, fmt.Errorf("unknown backend %s", backend)
	}
	worker := os.Getenv("SLOP_WORKER")
	if worker == "" {
		exe, err := os.Executable()
		if err != nil {
			return nil, err
		}
		worker = filepath.Join(filepath.Dir(exe), "nnue-device.exe")
	}
	worker, err := filepath.Abs(worker)
	if err != nil {
		return nil, err
	}
	if _, err := os.Stat(worker); err != nil {
		return nil, fmt.Errorf("device worker: %w", err)
	}
	rt, err := runtimeDir(worker)
	if err != nil {
		return nil, fmt.Errorf("missing runtime/onnxruntime.dll beside nnue-device.exe; Windows ML fallback: %w", err)
	}
	if !hasFile(rt, "onnxruntime.dll") {
		return nil, fmt.Errorf("missing onnxruntime.dll in %s", rt)
	}
	if backend != "npu" {
		return openDevice(worker, rt, backend, n)
	}
	// CPU vendor is only an ordering hint. The worker requires a physical NPU
	// from the matching EP, even on a machine with multiple providers.
	first, second := "npu-amd", "npu-intel"
	if os.Getenv("SLOP_OPENVINO_DIR") != "" || strings.Contains(strings.ToLower(os.Getenv("PROCESSOR_IDENTIFIER")), "intel") {
		first, second = second, first
	}
	d, firstErr := openDevice(worker, rt, first, n)
	if firstErr == nil {
		return d, nil
	}
	d, err = openDevice(worker, rt, second, n)
	if err != nil {
		return nil, fmt.Errorf("%s: %v; %s: %w", first, firstErr, second, err)
	}
	return d, nil
}

func openDevice(worker, rt, backend string, n *nnue.Net) (*Device, error) {
	ep, err := providerDir(worker, backend)
	if err != nil {
		return nil, err
	}
	mode, provider, readyByte := backend, "DirectML", byte('R')
	switch backend {
	case "npu-amd":
		mode, provider = "npu", "AMD VitisAI"
		if !hasFile(ep, "onnxruntime_vitisai_ep.dll") {
			return nil, fmt.Errorf("missing onnxruntime_vitisai_ep.dll in %s", ep)
		}
	case "npu-intel":
		provider, readyByte = "Intel OpenVINO", 'I'
		if !hasFile(ep, "onnxruntime_providers_openvino_plugin.dll") {
			return nil, fmt.Errorf("missing Intel OpenVINO EP in %s; include runtime/openvino or set SLOP_OPENVINO_DIR", ep)
		}
	}
	adapter := "0"
	if id := os.Getenv("SLOP_GPU_ID"); backend == "gpu" && id != "" {
		if _, err := strconv.ParseUint(id, 10, 31); err != nil {
			return nil, fmt.Errorf("invalid SLOP_GPU_ID %q: expected a nonnegative adapter index", id)
		}
		adapter = id
	}
	dir, err := os.MkdirTemp("", "slop-nnue-")
	if err != nil {
		return nil, err
	}
	success := false
	defer func() {
		if !success {
			os.RemoveAll(dir)
		}
	}()
	model := ONNX(n, backend != "gpu")
	path := filepath.Join(dir, "network.onnx")
	if err = os.WriteFile(path, model, 0600); err != nil {
		return nil, err
	}
	views := 1
	if n.Dual() {
		views = 2
	}
	d := &Device{Provider: provider, Runtime: rt, dir: dir, net: n, input: make([]byte, views*n.InputSize())}
	if backend != "gpu" {
		d.EPDir = ep
	}
	if backend == "npu-amd" && strings.Contains(strings.ToLower(filepath.ToSlash(ep)), "/windowsapps/") {
		// The AMD compiler needs an enumerable path for GetShortPathName;
		// normal users can open the EP DLL but cannot enumerate WindowsApps.
		link := filepath.Join(dir, "ep")
		cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", `$ErrorActionPreference='Stop'; New-Item -ItemType Junction -Path $env:SLOP_LINK -Target $env:SLOP_TARGET | Out-Null`)
		cmd.Env = append(os.Environ(), "SLOP_LINK="+link, "SLOP_TARGET="+ep)
		if out, e := cmd.CombinedOutput(); e != nil {
			return nil, fmt.Errorf("create NPU compiler directory junction: %w: %s", e, out)
		}
		ep = link
	}
	if backend == "npu-amd" {
		config := `{"passes":[{"name":"init","plugin":"vaip-pass_init"},{"name":"vaiml_partition","plugin":"vaip-pass_vaiml_partition","vaiml_config":{"optimize_level":1,"enable_f32_to_bf16_conversion":true,"threshold_gops_percent":0}}],"target":"VAIML","targets":[{"name":"VAIML","pass":["init","vaiml_partition"]}]}`
		if err = os.WriteFile(filepath.Join(dir, "vaiml.json"), []byte(config), 0600); err != nil {
			return nil, err
		}
	}
	cacheKey := fmt.Sprintf("%x", sha256.Sum256(model))
	// DirectML consumes both views in one batch. NPUs reuse the same
	// single-view compiled feature graph for each perspective.
	inputSize := len(d.input)
	if backend != "gpu" {
		inputSize = n.InputSize()
	}
	cmd := exec.Command(worker, mode, path, rt, ep, adapter, cacheKey, strconv.Itoa(len(n.B)), strconv.Itoa(inputSize))
	cmd.Dir = dir
	log, err := os.Create(filepath.Join(dir, "device.log"))
	if err != nil {
		return nil, err
	}
	defer log.Close()
	cmd.Stderr = log
	d.cmd = cmd
	d.in, err = cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if backend != "gpu" {
		d.features = make([]int16, views*len(n.B))
		d.reply = make([]byte, len(n.B)*4)
	}
	d.out, err = cmd.StdoutPipe()
	if err != nil {
		d.in.Close()
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		return nil, err
	}
	timer := time.AfterFunc(3*time.Minute, func() { cmd.Process.Kill() })
	var ready [1]byte
	_, err = io.ReadFull(d.out, ready[:])
	timer.Stop()
	if err != nil || ready[0] != readyByte {
		cmd.Process.Kill()
		exit := cmd.Wait()
		return nil, d.failure(fmt.Sprintf("%s initialization with %s (%v; %v)", provider, rt, err, exit))
	}
	success = true
	return d, nil
}
func (d *Device) failure(op string) error {
	text, _ := os.ReadFile(filepath.Join(d.dir, "device.log"))
	if len(text) > 4000 {
		text = text[len(text)-4000:]
	}
	return fmt.Errorf("%s failed: %s", op, strings.TrimSpace(string(text)))
}
func (d *Device) Close() { d.in.Close(); d.cmd.Wait(); os.RemoveAll(d.dir) }
func (d *Device) Eval(b *chess.Board) (int, error) {
	clear(d.input)
	size := d.net.InputSize()
	for start, side := 0, b.Side; start < len(d.input); start, side = start+size, -side {
		offset := start + d.net.InputOffset(b, side)
		for occ := b.Occ; occ != 0; occ &= occ - 1 {
			s := bits.TrailingZeros64(occ)
			d.input[offset+nnue.Feature(b.Squares[s], s, side)] = 1
		}
	}
	if d.features != nil {
		width := len(d.net.B)
		for i := 0; i < len(d.features)/width; i++ {
			if _, err := d.in.Write(d.input[i*size : (i+1)*size]); err != nil {
				return 0, d.failure("write board")
			}
			if _, err := io.ReadFull(d.out, d.reply); err != nil {
				return 0, d.failure("feature inference")
			}
			for j := 0; j < width; j++ {
				v := math.Float32frombits(binary.LittleEndian.Uint32(d.reply[4*j:]))
				d.features[i*width+j] = int16(math.Round(float64(max(0, min(127, v)))))
			}
		}
		return d.net.Readout(d.features[:width], d.features[width:]), nil
	}
	if _, err := d.in.Write(d.input); err != nil {
		return 0, d.failure("write board")
	}
	var y [4]byte
	if _, err := io.ReadFull(d.out, y[:]); err != nil {
		return 0, d.failure("inference")
	}
	return int(math.Float32frombits(binary.LittleEndian.Uint32(y[:])) * 400), nil
}
