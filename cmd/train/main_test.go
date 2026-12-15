package main

import (
	"bytes"
	"crypto/sha256"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
)

func TestLegacyMiniBaseline(t *testing.T) {
	m := nnue.New(1)
	s := nnue.BatchState{Size: 1}
	cfg := settings{depth: 1, opening: 32, cap: 400, samples: 64, candidates: 1, explore: engine.Exploration{Probability: .2}, rate: .003}
	train(m, &s, 8, 1, cfg, func(gameResult) {})
	path := filepath.Join(t.TempDir(), "net-00000008.nnue")
	if err := m.SaveTraining(path, s); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const original = "9cfa0e1f93af88a07120bde40c848cb93c7e3a4c471d07472ccc26b7c1cb5ef6"
	if got := fmt.Sprintf("%x", sha256.Sum256(data)); got != original {
		t.Fatalf("Mini baseline changed: %s", got)
	}
}

func TestPolicyLossBeforeLocalTraining(t *testing.T) {
	m := nnue.New(71)
	n := m.Quantize()
	// This frozen policy predicts exactly 1/2, unlike the training model.
	clear(n.V[:])
	cfg := settings{depth: 1, cap: 400, samples: 32, candidates: 1, rate: .003}
	res := play(m, n, 1, cfg)
	if res.count < 2 || math.Abs(res.policyLoss/float64(res.count)-math.Ln2) > 1e-12 {
		t.Fatalf("expected a constant policy loss, got %v for %d samples", res.policyLoss, res.count)
	}
	cfg.cap = 1
	res = play(m, n, 1, cfg)
	if !res.out.Capped || res.count != 0 || res.local != nil || res.policyLoss != 0 {
		t.Fatal("capped game contributed training samples or a loss")
	}
}

func TestFirstMoveMateAfterRandomOpening(t *testing.T) {
	m := nnue.New(1)
	n := m.Quantize()
	// This seed leaves White a queen capture with mate after 20 opening plies.
	cfg := settings{opening: 32, candidates: 1, depth: 1, cap: 1, samples: 64, rate: .003}
	res := play(m, n, 1756, cfg)
	if res.out != (engine.Outcome{White: 1, Plies: 1}) || res.count != 1 || res.openingPlies != 20 {
		t.Fatalf("unexpected outcome %+v, opening=%d samples=%d", res.out, res.openingPlies, res.count)
	}
	b := chess.Start()
	for _, move := range res.mateOpening {
		b, _ = b.Play(move)
	}
	if res.policyLoss != n.Loss(&b, 1) {
		t.Fatal("expected the position before the mating move as the only sample")
	}
	end, _ := b.Play(res.mateMove)
	if !end.InCheck(end.Side) || len(end.Legal(nil)) != 0 {
		t.Fatal("logged moves do not reproduce checkmate")
	}
	cfg.quietOnly = true
	filtered := play(m, n, 1756, cfg)
	if filtered.count != 0 || filtered.mateMove != res.mateMove || filtered.out != res.out {
		t.Fatal("sample filtering lost the actual checkmate")
	}
}

func TestBatchResumeAndWorkerCount(t *testing.T) {
	for _, arch := range nnue.Architectures() {
		t.Run(string(arch), func(t *testing.T) {
			cfg := settings{depth: 1, opening: 12, cap: 400, samples: 8, candidates: 4, explore: engine.Exploration{Probability: .2, Plies: 16}, quietOnly: true, rate: .003}
			run := func(m *nnue.Model, s *nnue.BatchState, n, workers int) {
				train(m, s, n, workers, cfg, func(gameResult) {})
			}
			m := nnue.NewModel(arch, 5)
			state := nnue.BatchState{Size: 4}
			run(m, &state, 3, 2)
			if state.Base == nil || state.Base.Games != 0 || m.Updates == 0 {
				t.Fatal("missing partial batch")
			}
			dir := t.TempDir()
			save := func(name string, m *nnue.Model, s nnue.BatchState) string {
				p := filepath.Join(dir, name)
				if err := m.SaveTraining(p, s); err != nil {
					t.Fatal(err)
				}
				return p
			}
			path := save("partial.nnue", m, state)
			inference, err := nnue.Load(path)
			if err != nil || !reflect.DeepEqual(inference, m) {
				t.Fatal("inference checkpoint mismatch", err)
			}
			resumed, s, err := nnue.LoadTraining(path)
			if err != nil {
				t.Fatal(err)
			}
			run(resumed, &s, 5, 3)
			direct := nnue.NewModel(arch, 5)
			fresh := nnue.BatchState{Size: 4}
			run(direct, &fresh, 8, 1)
			a, err := os.ReadFile(save("a.nnue", resumed, s))
			if err != nil {
				t.Fatal(err)
			}
			b, err := os.ReadFile(save("b.nnue", direct, fresh))
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(a, b) || s.Base != nil || s.Size != 4 {
				t.Fatal("split run or worker count changed checkpoint")
			}
		})
	}
}

func TestOpeningDisagreement(t *testing.T) {
	n := nnue.New(1).Quantize()
	cfg := settings{opening: 32, candidates: 8}
	improved := false
	for seed := int64(1); seed <= 8; seed++ {
		r := rand.New(rand.NewSource(seed))
		best, first, gap := chooseOpening(r, seed, n, cfg)
		if gap < first || gap > 1 || best.Board.Hash() != best.History[len(best.History)-1] {
			t.Fatal("invalid selection")
		}
		improved = improved || gap > first
	}
	if !improved {
		t.Fatal("always selected the first candidate")
	}
}

func TestResumeSeedCLI(t *testing.T) {
	args, flags, logFlags := os.Args, flag.CommandLine, log.Flags()
	t.Cleanup(func() {
		os.Args, flag.CommandLine = args, flags
		log.SetFlags(logFlags)
	})
	root := t.TempDir()
	run := func(dir string, args ...string) string {
		t.Helper()
		out := filepath.Join(root, dir)
		os.Args = append([]string{"train", "-out", out, "-every", "1000"}, args...)
		flag.CommandLine = flag.NewFlagSet("train", flag.ExitOnError)
		main()
		files, err := filepath.Glob(filepath.Join(out, "*.nnue"))
		if err != nil || len(files) != 1 {
			t.Fatalf("expected one checkpoint in %s: %v, %v", dir, files, err)
		}
		return files[0]
	}
	load := func(path string) (*nnue.Model, nnue.BatchState) {
		t.Helper()
		m, state, err := nnue.LoadTraining(path)
		if err != nil {
			t.Fatal(err)
		}
		return m, state
	}
	start := run("start", "-seed", "83", "-games", "1", "-batch-size", "4")
	original, state := load(start)
	if state.Base == nil {
		t.Fatal("expected a partial batch")
	}
	fork := run("fork", "-resume", start, "-seed", "1", "-games", "0")
	m, s := load(fork)
	original.Seed, state.Base.Seed = 1, 1
	if !reflect.DeepEqual(m, original) || !reflect.DeepEqual(s, state) {
		t.Fatal("reseed should change only the seed, including in the frozen batch")
	}

	// Explicit zero is also an override. Stop within the original batch,
	// then finish it without passing -seed. Both routes must agree.
	partial := run("partial", "-resume", fork, "-seed", "0", "-games", "1")
	split, _ := load(run("split", "-resume", partial, "-games", "2", "-threads", "2"))
	direct, _ := load(run("direct", "-resume", start, "-seed", "0", "-games", "3"))
	control, _ := load(run("control", "-resume", start, "-games", "3"))
	if split.Seed != 0 || !reflect.DeepEqual(split, direct) {
		t.Fatal("the new stream was not preserved across resume")
	}
	if control.Seed != 83 || reflect.DeepEqual(direct.W, control.W) {
		t.Fatal("the seed override did not change training in the partial batch")
	}
}
