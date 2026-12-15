package accelerator

import (
	"os"
	"path/filepath"
	"testing"
)

func TestPortableRuntimePaths(t *testing.T) {
	for _, key := range []string{"SLOP_ORT_DIR", "SLOP_EP_DIR", "SLOP_OPENVINO_DIR", "SLOP_VITIS_PACKAGE"} {
		t.Setenv(key, "")
	}
	// A GUI may launch the engine from a directory unrelated to the worker.
	home := filepath.Join(t.TempDir(), "测试 engine")
	worker := filepath.Join(home, "nnue-device.exe")
	rt := filepath.Join(home, "runtime")
	for _, p := range []string{
		filepath.Join(rt, "onnxruntime.dll"),
		filepath.Join(rt, "openvino", "onnxruntime_providers_openvino_plugin.dll"),
		filepath.Join(rt, "vitisai", "onnxruntime_vitisai_ep.dll"),
	} {
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := runtimeDir(worker); err != nil || got != rt {
		t.Fatalf("portable ORT: got %q, %v", got, err)
	}
	for backend, subdir := range map[string]string{"npu-intel": "openvino", "npu-amd": "vitisai"} {
		if got, err := providerDir(worker, backend); err != nil || got != filepath.Join(rt, subdir) {
			t.Fatalf("%s: got %q, %v", backend, got, err)
		}
	}
	t.Setenv("SLOP_ORT_DIR", home)
	if got, err := runtimeDir(worker); err != nil || got != home {
		t.Fatalf("override ignored: got %q, %v", got, err)
	}
}
