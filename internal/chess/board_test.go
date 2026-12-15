package chess

import (
	"math/bits"
	"slices"
	"testing"
)

func TestCapturesAndPromotions(t *testing.T) {
	var check func(Board, int)
	check = func(b Board, depth int) {
		var want []Move
		for _, m := range b.Legal(nil) {
			child, _ := b.Play(m)
			// A capture, including EP, always decreases occupancy by one.
			if m.Promo != 0 || bits.OnesCount64(child.Occ) < bits.OnesCount64(b.Occ) {
				want = append(want, m)
			}
			if depth > 0 {
				check(child, depth-1)
			}
		}
		if got := b.CapturesAndPromotions(nil); !slices.Equal(got, want) {
			t.Fatalf("board %+v: got %v want %v", b, got, want)
		}
	}
	for _, fen := range []string{
		"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
		"1r2k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1",
		"8/8/8/K1Pp3r/8/8/8/4k3 w - d6 0 1",
	} {
		b, err := Parse(fen)
		if err != nil {
			t.Fatal(err)
		}
		check(b, 2)
	}
}

func TestFirstLegal(t *testing.T) {
	for _, fen := range []string{
		StartFEN,
		"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
		"7k/6Q1/6K1/8/8/8/8/8 b - - 100 1", // checkmate
		"7k/5Q2/6K1/8/8/8/8/8 b - - 100 1", // stalemate
		"7k/8/8/8/8/8/p7/3K4 b - - 0 1",    // promotion
	} {
		b, err := Parse(fen)
		if err != nil {
			t.Fatal(err)
		}
		all := b.Legal(nil)
		first := b.AppendFirstLegal(nil)
		if len(first) != min(1, len(all)) || len(first) != 0 && first[0] != all[0] {
			t.Fatalf("%s: first %v, legal %v", fen, first, all)
		}
	}
}

func perft(b Board, depth int) int {
	var buf [256]Move
	m := b.Legal(buf[:0])
	if depth == 1 {
		return len(m)
	}
	n := 0
	for _, v := range m {
		next, _ := b.Play(v)
		n += perft(next, depth-1)
	}
	return n
}
func TestPerft(t *testing.T) {
	for _, tc := range []struct {
		fen    string
		counts []int
	}{
		{StartFEN, []int{20, 400, 8902, 197281}},
		{"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", []int{48, 2039, 97862, 4085603}},
		{"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", []int{14, 191, 2812, 43238}},
		{"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", []int{6, 264, 9467, 422333}},
	} {
		b, e := Parse(tc.fen)
		if e != nil {
			t.Fatal(e)
		}
		for i, want := range tc.counts {
			if got := perft(b, i+1); got != want {
				t.Fatalf("%s depth=%d got=%d want=%d", tc.fen, i+1, got, want)
			}
		}
	}
}

func TestPinnedMoves(t *testing.T) {
	for _, tc := range []struct {
		fen, move string
		legal     bool
	}{
		// EP removes two blockers from the same rank; neither is pinned alone.
		{"8/8/8/K1Pp3r/8/8/8/4k3 w - d6 0 1", "c5d6", false},
		{"4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2a2", false},
		{"4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2e8", true},
		{"4k3/3n4/2B5/8/8/8/8/4K3 b - - 0 1", "d7f6", false},
	} {
		b, err := Parse(tc.fen)
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := b.Find(tc.move); ok != tc.legal {
			t.Errorf("%s %s: legal=%v", tc.fen, tc.move, ok)
		}
	}
}
func TestRepetition(t *testing.T) {
	b := Start()
	h := []uint64{b.Hash()}
	for i, m := range []string{"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"} {
		mv, ok := b.Find(m)
		if !ok {
			t.Fatal(m)
		}
		b, _ = b.Play(mv)
		h = append(h, b.Hash())
		if b.Draw(h) != (i == 7) {
			t.Fatal("incorrect repetition at", i)
		}
	}
	// The white pawn on e5 cannot capture en passant: it is pinned.
	b, e := Parse("4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
	if e != nil {
		t.Fatal(e)
	}
	key := b.Hash()
	b.EP = -1
	if b.Hash() != key {
		t.Fatal("phantom en-passant right")
	}
}
