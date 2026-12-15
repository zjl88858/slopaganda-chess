package engine

import (
	"context"
	"math/rand"
	"testing"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
)

func TestSearchTerminalAndBudget(t *testing.T) {
	e := Engine{Net: nnue.New(1).Quantize()}
	b, err := chess.Parse("7k/5Q2/6K1/8/8/8/8/8 w - - 99 1")
	if err != nil {
		t.Fatal(err)
	}
	r := e.Search(context.Background(), b, nil, Limits{Depth: 2}, nil)
	after, _ := b.Play(r.Best)
	if r.Score != Mate-1 || !after.InCheck(after.Side) || len(after.Legal(nil)) != 0 {
		t.Fatal("checkmate must precede the 50-move draw", r)
	}
	b = chess.Start()
	r = e.Search(context.Background(), b, nil, Limits{Depth: 8, Nodes: 25}, nil)
	if r.Nodes != 25 || r.Depth != 1 {
		t.Fatal("incomplete iteration replaced depth one", r)
	}
}

// No pruning, transposition table or incremental updates. This is deliberately
// independent of both search windows and the choice of accumulator perspective.
func exhaustive(n *nnue.Net, b chess.Board, h []uint64, depth, ply int) int {
	moves := b.Legal(nil)
	if len(moves) == 0 && b.InCheck(b.Side) {
		return -Mate + ply
	}
	if len(moves) == 0 || b.Draw(h) {
		return 0
	}
	if depth == 0 {
		a := n.Start(b)
		return n.Eval(&b, &a)
	}
	best := -Mate - 1
	for _, m := range moves {
		child, _ := b.Play(m)
		best = max(best, -exhaustive(n, child, append(h, child.Hash()), depth-1, ply+1))
	}
	return best
}

func TestFixedDepthAgainstExhaustive(t *testing.T) {
	for _, tc := range []struct {
		arch  nnue.Architecture
		fen   string
		depth int
	}{
		{nnue.Mini, chess.StartFEN, 3},
		{nnue.Mini, "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4},
		{nnue.K4Compact, "8/3k4/8/3pP3/8/8/4K3/8 b - - 0 1", 3},
		{nnue.S3, "8/3k4/8/3pP3/8/8/4K3/8 b - - 0 1", 3},
	} {
		b, err := chess.Parse(tc.fen)
		if err != nil {
			t.Fatal(err)
		}
		model := nnue.NewModel(tc.arch, 42)
		if tc.arch.StackWidth() > 0 {
			model.Learn(b, 1, .05)
		}
		n := model.Quantize()
		if tc.arch.UsesKingBuckets() {
			// Make the initially identical banks distinguishable on king moves.
			for i := range n.W {
				n.W[i] += int16(4 * (i / (nnue.Inputs * len(n.B))))
			}
		}
		h := []uint64{b.Hash()}
		for depth := 1; depth <= tc.depth; depth++ {
			want := exhaustive(n, b, h, depth, 0)
			for _, threads := range []int{1, 3} {
				e := Engine{Net: n, Threads: threads}
				got := e.Search(context.Background(), b, h, Limits{Depth: depth}, nil)
				child, _ := b.Play(got.Best)
				value := -exhaustive(n, child, append(h, child.Hash()), depth-1, 1)
				if got.Score != want || value != want {
					t.Fatalf("%s depth %d threads %d: %s scores %d, reported %d, want %d", tc.fen, depth, threads, got.Best, value, got.Score, want)
				}
			}
		}
	}
}

func TestRootWorkers(t *testing.T) {
	for _, arch := range nnue.Architectures() {
		t.Run(string(arch), func(t *testing.T) {
			e := Engine{Net: nnue.NewModel(arch, 12).Quantize()}
			rng := rand.New(rand.NewSource(23))
			for i := 0; i < 6; i++ {
				o := RandomOpening(rng, i*3)
				l := Limits{Depth: 3}
				if i%2 != 0 {
					moves := o.Board.Legal(nil)
					l.Moves = moves[:min(5, len(moves))]
				}
				e.Threads = 1
				want := e.Search(context.Background(), o.Board, o.History, l, nil)
				var nodes uint64
				for _, workers := range []int{2, 8} {
					e.Threads = workers
					got := e.Search(context.Background(), o.Board, o.History, l, nil)
					if got.Score != want.Score || got.Best != want.Best || got.Depth != want.Depth {
						t.Fatalf("workers=%d got %+v want %+v", workers, got, want)
					}
					if nodes != 0 && nodes != got.Nodes {
						t.Fatal("scheduling changed full-depth parallel node count")
					}
					nodes = got.Nodes
				}
			}
			b := chess.Start()
			for _, limit := range []uint64{1, 21, 23, 81, 500} {
				r := e.Search(context.Background(), b, nil, Limits{Depth: 8, Nodes: limit}, nil)
				if r.Nodes != limit {
					t.Fatalf("global node budget %d got %d", limit, r.Nodes)
				}
			}
			ctx, cancel := context.WithCancel(context.Background())
			r := e.Search(ctx, b, nil, Limits{Depth: 20}, func(r Result) {
				if r.Depth == 2 {
					cancel()
				}
			})
			if r.Depth != 2 {
				t.Fatal("cancel did not preserve last completed iteration", r)
			}
		})
	}
}
