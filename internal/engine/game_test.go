package engine

import (
	"math/rand"
	"testing"

	"slopaganda-chess/internal/chess"
)

func TestExplorationAfterOpening(t *testing.T) {
	start := RandomOpening(rand.New(rand.NewSource(33)), 5)
	for _, window := range []int{0, 1, 2, 4} {
		var searched [4]bool
		ply := 0
		player := Engine{DeviceEval: func(*chess.Board) (int, error) {
			searched[ply] = true
			return 0, nil
		}}
		r := rand.New(rand.NewSource(29))
		out := Game(start, player, player, Limits{Depth: 1}, len(searched), r,
			Exploration{Probability: 1, Plies: window}, func(chess.Board, chess.Move) { ply++ })
		if !out.Capped {
			t.Fatal("expected four nonterminal plies")
		}
		for i, got := range searched {
			if got != (window != 0 && i >= window) {
				t.Errorf("window %d: ply %d searched=%t", window, i, got)
			}
		}
	}
}

func TestQuietSample(t *testing.T) {
	for _, tc := range []struct {
		fen, move string
		want      bool
	}{
		{chess.StartFEN, "e2e4", true},
		{"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9", "e5d6", false},
		{"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 9", "e5e6", true},
		{"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", false},
		{"4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", "e1d1", false},
		{"4k3/8/8/8/8/8/1r6/1R2K3 w - - 0 1", "b1b2", false},
	} {
		b, err := chess.Parse(tc.fen)
		if err != nil {
			t.Fatal(err)
		}
		m, ok := b.Find(tc.move)
		if !ok || QuietSample(&b, m) != tc.want {
			t.Fatalf("unexpected sample decision for %s %s", tc.fen, tc.move)
		}
	}
}
