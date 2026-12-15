package engine

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"testing"

	"slopaganda-chess/internal/nnue"
)

// One iteration covers the same four openings, including their draw histories.
// Use the training path (one CPU search thread and a fresh table per move).
func BenchmarkSearch(b *testing.B) {
	if err := nnue.Select("auto"); err != nil {
		b.Fatal(err)
	}
	model := nnue.New(1)
	if path := os.Getenv("SLOP_BENCH_NET"); path != "" {
		var err error
		model, err = nnue.Load(path)
		if err != nil {
			b.Fatal(err)
		}
	}
	e := Engine{Net: model.Quantize()}
	if mode := os.Getenv("SLOP_BENCH_SEARCH"); mode != "" {
		if err := e.Mode.Set(mode); err != nil {
			b.Fatal(err)
		}
	}
	rng := rand.New(rand.NewSource(12020))
	var openings []Opening
	for _, plies := range []int{0, 8, 17, 26} {
		openings = append(openings, RandomOpening(rng, plies))
	}
	for _, depth := range []int{4, 5, 6} {
		b.Run(fmt.Sprintf("%s/depth%d/%s", model.Architecture(), depth, e.Mode), func(b *testing.B) {
			var nodes uint64
			last := make([]Result, len(openings))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				for j, o := range openings {
					r := e.Search(context.Background(), o.Board, o.History, Limits{Depth: depth}, nil)
					nodes += r.Nodes
					last[j] = r
				}
			}
			b.StopTimer()
			positions := float64(b.N * len(openings))
			b.ReportMetric(float64(nodes)/positions, "nodes/pos")
			b.ReportMetric(b.Elapsed().Seconds()*1000/positions, "ms/pos")
			for j, r := range last {
				b.Logf("opening %d: depth %d %s score %d nodes %d", j, r.Depth, r.Best, r.Score, r.Nodes)
			}
		})
	}
}
