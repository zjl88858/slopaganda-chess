package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"slopaganda-chess/internal/accelerator"
	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
	"slopaganda-chess/internal/parallel"
)

const defaultSearch = engine.NMP

type uci struct {
	board         chess.Board
	history       []uint64
	player        engine.Engine
	device        *accelerator.Device
	file, backend string
	arch          nnue.Architecture // empty: detect checkpoint or use Mini for <random>
	mode          engine.SearchMode
	threads       int
	hashMB        int
	dirty         bool
	cancel        context.CancelFunc
	done          chan struct{}
	output        sync.Mutex
}

func (u *uci) say(format string, v ...any) {
	u.output.Lock()
	defer u.output.Unlock()
	fmt.Printf(format+"\n", v...)
}
func (u *uci) stop() {
	if u.cancel != nil {
		u.cancel()
		<-u.done
		u.cancel = nil
	}
}
func (u *uci) ready() error {
	if !u.dirty {
		return nil
	}
	u.stop()
	if u.device != nil {
		u.device.Close()
		u.device = nil
	}
	m, file, err := loadEvalFile(u.file, u.arch)
	if err != nil {
		return err
	}
	u.player = engine.Engine{Net: m.Quantize(), Threads: u.threads, Mode: u.mode}
	if u.backend != "cpu" {
		u.device, err = accelerator.Open(u.backend, u.player.Net)
		if err != nil {
			return err
		}
		u.player.DeviceEval = u.device.Eval
		u.say("info string device %s runtime %s", u.device.Provider, u.device.Runtime)
		if u.device.EPDir != "" {
			u.say("info string EP directory %s", u.device.EPDir)
		}
	}
	u.dirty = false
	u.say("info string backend %s kernel %s checkpoint %s games %d updates %d search threads %d network %s mode %s", u.backend, nnue.Kernel, file, m.Games, m.Updates, u.searchThreads(), m.Architecture(), u.mode)
	return nil
}
func (u *uci) searchThreads() int {
	if u.backend != "cpu" {
		return 1
	}
	return u.threads
}
func (u *uci) position(f []string) error {
	u.stop()
	if len(f) == 0 {
		return fmt.Errorf("missing position")
	}
	b := chess.Start()
	switch f[0] {
	case "startpos":
		f = f[1:]
	case "fen":
		if len(f) < 7 {
			return fmt.Errorf("expected six FEN fields")
		}
		var err error
		b, err = chess.Parse(strings.Join(f[1:7], " "))
		if err != nil {
			return err
		}
		f = f[7:]
	default:
		return fmt.Errorf("expected startpos or fen")
	}
	h := []uint64{b.Hash()}
	if len(f) > 0 {
		if f[0] != "moves" {
			return fmt.Errorf("expected moves")
		}
		for _, s := range f[1:] {
			m, ok := b.Find(s)
			if !ok {
				return fmt.Errorf("illegal move %s", s)
			}
			b, _ = b.Play(m)
			h = append(h, b.Hash())
		}
	}
	u.board, u.history = b, h
	return nil
}
func (u *uci) option(args []string) error {
	if len(args) < 4 || args[0] != "name" {
		return fmt.Errorf("expected setoption name ... value ...")
	}
	i := slices.Index(args, "value")
	if i < 2 || i+1 >= len(args) {
		return fmt.Errorf("missing option value")
	}
	value := strings.Join(args[i+1:], " ")
	switch strings.ToLower(strings.Join(args[1:i], " ")) {
	case "searchmode":
		var mode engine.SearchMode
		if err := mode.Set(value); err != nil {
			return err
		}
		u.stop()
		u.mode, u.player.Mode = mode, mode
		u.say("info string search mode %s", u.mode)
		return nil
	case "hash":
		n, err := strconv.Atoi(value)
		if err != nil || n < 1 || n > engine.MaxHashMB {
			return fmt.Errorf("Hash must be in [1,%d] MiB", engine.MaxHashMB)
		}
		u.stop()
		u.hashMB = n
		u.say("info string hash %d MiB", n)
		return nil
	case "network":
		var arch nnue.Architecture
		if !strings.EqualFold(value, "auto") {
			var err error
			arch, err = nnue.ParseArchitecture(value)
			if err != nil {
				return err
			}
		}
		u.stop()
		u.arch = arch
	case "threads":
		n, err := strconv.Atoi(value)
		if err != nil || n < 1 || n > parallel.MaxThreads {
			return fmt.Errorf("Threads must be in [1,%d]", parallel.MaxThreads)
		}
		u.stop()
		u.threads = n
		u.player.Threads = n
		u.say("info string search threads %d", u.searchThreads())
		return nil
	case "evalfile":
		u.stop()
		u.file = value
	case "backend":
		value = strings.ToLower(value)
		if value != "cpu" && value != "gpu" && value != "npu" && value != "npu-intel" && value != "npu-amd" {
			return fmt.Errorf("unknown backend %s", value)
		}
		u.stop()
		u.backend = value
	default:
		return fmt.Errorf("unknown option")
	}
	u.dirty = true
	return nil
}
func (u *uci) goSearch(f []string) error {
	u.stop()
	fail := func(err error) error {
		u.say("info string %s", strings.Join(strings.Fields(err.Error()), " "))
		u.say("bestmove 0000")
		return nil
	}
	if err := u.ready(); err != nil {
		return fail(err)
	}
	l := engine.Limits{Depth: engine.MaxDepth, HashMB: u.hashMB}
	values := map[string]int{}
	infinite := false
	for i := 0; i < len(f); i++ {
		k := f[i]
		switch k {
		case "infinite":
			infinite = true
		case "searchmoves":
			l.Moves = []chess.Move{}
			for i+1 < len(f) {
				m, ok := u.board.Find(f[i+1])
				if !ok {
					break
				}
				i++
				l.Moves = append(l.Moves, m)
			}
			if len(l.Moves) == 0 {
				return fail(fmt.Errorf("empty or illegal searchmoves"))
			}
		case "depth", "nodes", "movetime", "wtime", "btime", "winc", "binc", "movestogo", "mate":
			if i+1 >= len(f) {
				return fail(fmt.Errorf("missing %s value", k))
			}
			i++
			n, err := strconv.Atoi(f[i])
			if err != nil || n < 0 {
				return fail(fmt.Errorf("invalid %s", k))
			}
			values[k] = n
		default:
			return fail(fmt.Errorf("unsupported go parameter %s", k))
		}
	}
	if n, ok := values["nodes"]; ok {
		l.Nodes = uint64(max(1, n))
	}
	if n, ok := values["depth"]; ok {
		l.Depth = max(1, min(engine.MaxDepth, n))
	}
	if n, ok := values["mate"]; ok {
		l.Depth = min(l.Depth, 2*max(1, min(n, engine.MaxDepth))-1)
	}
	ms, timed := values["movetime"]
	if !timed && !infinite {
		side := "w"
		if u.board.Side < 0 {
			side = "b"
		}
		if clock, ok := values[side+"time"]; ok {
			mtg := values["movestogo"]
			if mtg < 1 {
				mtg = 30
			}
			ms = max(1, min(clock-max(5, clock/20), clock/mtg+values[side+"inc"]/2))
			timed = true
		}
	}
	var ctx context.Context
	if timed && !infinite {
		ctx, u.cancel = context.WithTimeout(context.Background(), time.Duration(min(ms, 86400000))*time.Millisecond)
	} else {
		ctx, u.cancel = context.WithCancel(context.Background())
	}
	u.done = make(chan struct{})
	go func() {
		defer close(u.done)
		res := u.player.Search(ctx, u.board, u.history, l, func(r engine.Result) {
			score := fmt.Sprintf("cp %d", r.Score)
			if r.Score >= engine.MateThreshold {
				score = fmt.Sprintf("mate %d", (engine.Mate-r.Score+1)/2)
			}
			if r.Score <= -engine.MateThreshold {
				score = fmt.Sprintf("mate -%d", (engine.Mate+r.Score+1)/2)
			}
			u.say("info depth %d score %s nodes %d time %d nps %d pv %s", r.Depth, score, r.Nodes, r.Elapsed.Milliseconds(), r.Nodes*1000/uint64(max(1, r.Elapsed.Milliseconds())), r.Best)
		})
		if res.Err != nil {
			u.say("info string inference failed: %s", strings.Join(strings.Fields(res.Err.Error()), " "))
			u.say("bestmove 0000")
			return
		}
		if infinite {
			<-ctx.Done()
		}
		u.say("bestmove %s", res.Best)
	}()
	return nil
}
func main() {
	if err := nnue.Select(nnue.Kernel); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	u := uci{board: chess.Start(), file: autoEvalFile, backend: "cpu", mode: defaultSearch, threads: 1, hashMB: engine.DefaultHashMB, dirty: true}
	u.history = []uint64{u.board.Hash()}
	defer func() {
		u.stop()
		if u.device != nil {
			u.device.Close()
		}
	}()
	input := bufio.NewScanner(os.Stdin)
	input.Buffer(make([]byte, 4096), 1<<20)
	for input.Scan() {
		f := strings.Fields(input.Text())
		if len(f) == 0 {
			continue
		}
		var err error
		switch f[0] {
		case "uci":
			u.say("id name slopaganda-chess v1.0.1")
			u.say("id author Turmi.Jeong & GPT-6.3 Astra")
			u.say("option name EvalFile type string default %s", autoEvalFile)
			networks := "option name Network type combo default auto var auto"
			for _, arch := range nnue.Architectures() {
				networks += " var " + string(arch)
			}
			u.say("%s", networks)
			u.say("option name Backend type combo default cpu var cpu var gpu var npu var npu-intel var npu-amd")
			u.say("option name SearchMode type combo default %s var exact var qsearch var lmr var nmp", defaultSearch)
			u.say("option name Threads type spin default 1 min 1 max %d", parallel.MaxThreads)
			u.say("option name Hash type spin default %d min 1 max %d", engine.DefaultHashMB, engine.MaxHashMB)
			u.say("uciok")
		case "isready":
			if err = u.ready(); err != nil {
				u.say("info string %s", strings.Join(strings.Fields(err.Error()), " "))
				err = nil
			}
			u.say("readyok")
		case "ucinewgame":
			err = u.position([]string{"startpos"})
		case "position":
			err = u.position(f[1:])
		case "setoption":
			err = u.option(f[1:])
		case "go":
			err = u.goSearch(f[1:])
		case "stop":
			u.stop()
		case "quit":
			return
		case "eval": // diagnostic, side-to-move centipawn-like network units
			u.stop()
			if err = u.ready(); err == nil {
				a := u.player.Net.Start(u.board)
				v := u.player.Net.Eval(&u.board, &a)
				if u.device != nil {
					v, err = u.device.Eval(&u.board)
				}
				if err == nil {
					u.say("info string eval %d", v)
				}
			}
		}
		if err != nil {
			u.say("info string %s", strings.Join(strings.Fields(err.Error()), " "))
		}
	}
}
