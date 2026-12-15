package engine

import (
	"context"
	"testing"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
)

func TestQuiescenceRecapture(t *testing.T) {
	b, err := chess.Parse("3r3k/8/8/3p4/8/8/8/K2Q4 w - - 0 1")
	if err != nil {
		t.Fatal(err)
	}
	take, _ := b.Find("d1d5")
	quiet, _ := b.Find("a1a2")
	// A synthetic evaluator likes Qxd5, but not the subsequent ...Rxd5.
	e := Engine{DeviceEval: func(b *chess.Board) (int, error) {
		switch b.Squares[chess.Square("d5")] {
		case chess.Queen:
			return -100, nil
		case -chess.Rook:
			return -200, nil
		}
		return 0, nil
	}}
	l := Limits{Depth: 1, Moves: []chess.Move{take, quiet}}
	if r := e.Search(context.Background(), b, nil, l, nil); r.Best != take || r.Score != 100 {
		t.Fatalf("unexpected exact result: %+v", r)
	}
	e.Mode = QSearch
	if r := e.Search(context.Background(), b, nil, l, nil); r.Best != quiet || r.Score != 0 {
		t.Fatalf("missed recapture: %+v", r)
	}
}

func TestQuiescenceCheckAndDraw(t *testing.T) {
	for _, tc := range []struct {
		fen  string
		want int
	}{
		{"7k/8/8/8/8/8/8/K6R b - - 0 1", -137}, // only quiet evasions
		{"7k/8/8/8/8/8/8/K6R b - - 99 1", 0},   // evasion reaches fifty moves
		{"7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", -Mate + 2},
		{"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 0},
	} {
		b, err := chess.Parse(tc.fen)
		if err != nil {
			t.Fatal(err)
		}
		s := cachedSearch()
		s.Mode = QSearch
		got, _ := s.visit(b, nil, []uint64{b.Hash()}, 0, 2, -Mate, Mate)
		if got != tc.want {
			t.Errorf("%s: got %d want %d", tc.fen, got, tc.want)
		}
	}
}

func TestNullMoveIsolation(t *testing.T) {
	b, err := chess.Parse("4k3/8/8/3pP3/8/8/8/3K3R w - d6 0 1")
	if err != nil {
		t.Fatal(err)
	}
	s := cachedSearch()
	s.Mode = NMP
	s.DeviceEval = func(pos *chess.Board) (int, error) {
		if pos.Side == 1 {
			return 200, nil
		}
		if pos.EP != -1 {
			t.Fatal("pass retained en passant")
		}
		return -100, nil
	}
	pass := b
	pass.EP, pass.Side = -1, -1
	b.Half = 8
	h := []uint64{pass.Hash(), 0, 0, 0, pass.Hash(), 0, 0, b.Hash()}
	if !s.nullCut(b, nil, h, 3, 1, 50) || s.inNull || s.nodes != 1 {
		t.Fatal("pass inherited a draw or leaked its state")
	}
	b.Half = 99
	if s.nullCut(b, nil, h, 3, 1, 50) {
		t.Fatal("pass near a fifty-move draw")
	}
}

func TestSelectivePerspectivesAndBudget(t *testing.T) {
	b, err := chess.Parse("4k3/8/8/3pP3/8/8/8/3K2R1 w - d6 0 1")
	if err != nil {
		t.Fatal(err)
	}
	n := nnue.NewModel(nnue.K4Compact, 73).Quantize()
	for i := range n.W {
		n.W[i] += int16(i / (nnue.Inputs * len(n.B)))
	}
	for _, mode := range []SearchMode{QSearch, LMR, NMP} {
		e := Engine{Net: n, Mode: mode}
		full := e
		full.DeviceEval = func(b *chess.Board) (int, error) {
			a := n.Start(*b)
			return n.Eval(b, &a), nil
		}
		l := Limits{Depth: 4}
		want := full.Search(context.Background(), b, nil, l, nil)
		got := e.Search(context.Background(), b, nil, l, nil)
		if got.Best != want.Best || got.Score != want.Score || got.Nodes != want.Nodes {
			t.Fatalf("%s: incremental %+v vs fresh %+v", mode, got, want)
		}
		for _, threads := range []int{1, 3} {
			e.Threads = threads
			limited := e.Search(context.Background(), chess.Start(), nil, Limits{Depth: 8, Nodes: 500}, nil)
			if limited.Nodes != 500 || limited.Depth == 0 || limited.Depth == 8 {
				t.Fatalf("%s threads=%d: %+v", mode, threads, limited)
			}
		}
	}
}
