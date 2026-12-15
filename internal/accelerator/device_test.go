package accelerator

import (
	"math"
	"math/rand"
	"os"
	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
	"testing"
)

func TestDevice(t *testing.T) {
	backend := os.Getenv("SLOP_TEST_DEVICE")
	if backend == "" {
		t.Skip("set SLOP_TEST_DEVICE to gpu, npu, npu-amd or npu-intel for hardware test")
	}
	for _, arch := range nnue.Architectures() {
		t.Run(string(arch), func(t *testing.T) {
			m := nnue.NewModel(arch, 47)
			if arch == nnue.K4Residual || arch.DeepWidth() > 0 || arch.StackWidth() > 0 {
				for i := 0; i < 32; i++ {
					m.Learn(chess.Start(), 1, .01)
				}
			}
			n := m.Quantize()
			if arch == nnue.HeavyK4 || arch == nnue.K4Compact {
				for i := range n.W {
					n.W[i] += int16(i / (nnue.Inputs * len(n.B)))
				}
			}
			d, e := Open(backend, n)
			if e != nil {
				t.Fatal(e)
			}
			defer d.Close()
			maxError := 0.
			positions := 0
			check := func(b chess.Board) {
				t.Helper()
				a := n.Start(b)
				want := n.Eval(&b, &a)
				got, e := d.Eval(&b)
				if e != nil {
					t.Fatal(e)
				}
				diff := math.Abs(float64(want - got))
				maxError = max(diff, maxError)
				// These small integer feature sums are exactly representable
				// on the NPU. DirectML's full graph rounds the final FP32 score.
				if diff > 1 || (backend != "gpu" && got != want) {
					t.Fatalf("position %d: device %d, CPU %d", positions, got, want)
				}
				positions++
			}
			if arch.UsesKingBuckets() {
				// A random opening can keep both kings in their home bank.
				for _, fen := range []string{
					"2k5/p6p/8/8/8/8/P6P/2K5 w - - 0 1",
					"6k1/p6p/8/8/8/8/P6P/6K1 w - - 0 1",
					"8/p6p/2k5/8/8/2K5/P6P/8 w - - 0 1",
					"8/p6p/6k1/8/8/6K1/P6P/8 w - - 0 1",
				} {
					b, err := chess.Parse(fen)
					if err != nil {
						t.Fatal(err)
					}
					check(b)
					b.Side = -1
					check(b)
				}
			}
			b := chess.Start()
			r := rand.New(rand.NewSource(123))
			for i := 0; i < 64; i++ {
				check(b)
				m := b.Legal(nil)
				if len(m) == 0 {
					b = chess.Start()
				} else {
					b, _ = b.Play(m[r.Intn(len(m))])
				}
			}
			t.Logf("%s: %d positions, maximum difference %.0f cp", backend, positions, maxError)
		})
	}
}
