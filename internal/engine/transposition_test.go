package engine

import (
	"context"
	"testing"
	"unsafe"

	"slopaganda-chess/internal/chess"
)

func TestHashBudget(t *testing.T) {
	for _, tc := range []struct{ depth, branches, mb, slots int }{
		{1, 1, MaxHashMB, 0},
		{4, 1, 64, 4096}, // no need to fill the budget at shallow depths
		{MaxDepth, 1, 0, 65536},
		{MaxDepth, 20, DefaultHashMB, 2048},
		{MaxDepth, 1, 1, 32768},
		{MaxDepth, 1, 64, 1 << 21},
		{MaxDepth, 20, 64, 65536},
	} {
		table := newTable(tc.depth, tc.branches, tc.mb)
		if table.slots != tc.slots {
			t.Errorf("%+v: got %d slots", tc, table.slots)
		}
	}
	for _, mb := range []int{3, 6, 16, 19, 64, MaxHashMB} {
		for _, branches := range []int{1, 3, 20, 128} {
			table := newTable(MaxDepth, branches, mb)
			bytes := table.slots*int(unsafe.Sizeof(tableEntry{})) + len(table.pages)*int(unsafe.Sizeof((*tablePage)(nil)))
			if bytes*branches > mb<<20 {
				t.Fatalf("%d MiB, %d branches: table budgets sum to %d bytes", mb, branches, bytes*branches)
			}
		}
	}
	table := newTable(MaxDepth, 1, 64)
	last := uint64(table.slots - 1)
	if table.pages[len(table.pages)-1] != nil {
		t.Fatal("large table eagerly allocated its last page")
	}
	table.slot(last).depth = 7
	if table.slot(0).depth != 0 || table.slot(last).depth != 7 {
		t.Fatal("paged table slots alias or lose writes")
	}
}

// A nonzero constant makes a drawable continuation distinguishable from a
// quiet leaf; using DeviceEval also exercises the non-CPU search path.
func cachedSearch() search {
	return search{
		Engine: &Engine{DeviceEval: func(*chess.Board) (int, error) { return 137, nil }},
		ctx:    context.Background(),
		table:  newTable(4, 1, 0),
	}
}

func TestTranspositionWindows(t *testing.T) {
	b := chess.Start()
	h := []uint64{b.Hash()}
	for _, tc := range []struct {
		name        string
		alpha, beta int
		want        bound
	}{
		{"exact", -Mate, Mate, exact},
		{"fail high", -138, -137, lower},
		{"fail low", -137, -136, upper},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := cachedSearch()
			score, move := s.visit(b, nil, h, 1, 1, tc.alpha, tc.beta)
			entry := s.table.slot(b.Hash())
			if score != -137 || entry.depth != 1 || entry.bound != tc.want {
				t.Fatalf("score %d, entry %+v", score, entry)
			}
			before := s.nodes
			got, best := s.visit(b, nil, h, 1, 1, tc.alpha, tc.beta)
			if got != score || best != move || s.nodes != before+1 {
				t.Fatal("expected a one-node cutoff", got, best, s.nodes-before)
			}
			before = s.nodes
			got, _ = s.visit(b, nil, h, 1, 1, -Mate, Mate)
			if got != score || (s.nodes == before+1) != (tc.want == exact) {
				t.Fatal("only an exact entry may answer the full window", got, s.nodes-before)
			}
			if got, _ := s.visit(b, nil, h, 2, 1, -Mate, Mate); got != 137 {
				t.Fatal("reused a different horizon", got)
			}
		})
	}
}

func TestTranspositionDrawHistory(t *testing.T) {
	s := cachedSearch()
	b := chess.Start()
	h := []uint64{b.Hash()}
	for _, text := range []string{"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"} {
		mv, ok := b.Find(text)
		if !ok {
			t.Fatal(text)
		}
		b, _ = b.Play(mv)
		h = append(h, b.Hash())
	}
	check := func(h []uint64, want int) {
		t.Helper()
		got, _ := s.visit(b, nil, h, 1, 1, -Mate, Mate)
		if got != want {
			t.Fatalf("half=%d history=%d: got %d, want %d", b.Half, len(h), got, want)
		}
	}
	fenHistory := []uint64{b.Hash()}
	check(fenHistory, -137)
	check(h, 0) // ...Nf6-g8 now claims threefold
	check(fenHistory, -137)
	b.Half = 98
	check(fenHistory, -137)
	b.Half = 99
	check(fenHistory, 0) // a quiet move now claims the 50-move draw
}

func TestTranspositionMateDistance(t *testing.T) {
	for _, tc := range []struct {
		fen         string
		depth, sign int
	}{
		{"7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 1, 1},
		{"4k2r/3r1R2/3p4/4p2p/Q3P3/3Pb3/PPP3PP/5R1K b - - 0 34", 2, -1},
	} {
		b, err := chess.Parse(tc.fen)
		if err != nil {
			t.Fatal(err)
		}
		s := cachedSearch()
		for _, ply := range []int{5, 1} {
			before := s.nodes
			got, _ := s.visit(b, nil, []uint64{b.Hash()}, tc.depth, ply, -Mate, Mate)
			if want := tc.sign * (Mate - tc.depth - ply); got != want {
				t.Fatalf("ply %d: got %d, want %d", ply, got, want)
			}
			if ply == 1 && s.nodes != before+1 {
				t.Fatal("expected a mate score from the table")
			}
		}
	}
}
