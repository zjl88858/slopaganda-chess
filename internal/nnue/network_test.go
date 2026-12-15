package nnue

import (
	"math"
	"math/rand"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"slopaganda-chess/internal/chess"
)

func TestKernelsAndIncremental(t *testing.T) {
	nets := []*Net{New(37).Quantize(), NewModel(Heavy, 37).Quantize()}
	// The buckets intentionally start identical; make wrong-bank refreshes visible.
	for _, arch := range []Architecture{HeavyK4, K4Compact} {
		n := NewModel(arch, 37).Quantize()
		for i := range n.W {
			n.W[i] += int16(i / (Inputs * len(n.B)))
		}
		nets = append(nets, n)
	}
	residual := NewModel(K4Residual, 37)
	for i := 0; i < KingBuckets*Inputs; i++ {
		for k := range residual.residualRow(i) {
			residual.residualRow(i)[k] = float32(i/Inputs+1) * .015
		}
	}
	nets = append(nets, residual.Quantize())
	for _, arch := range []Architecture{K4ResDeep16, K4ResDeep32, K4ResDeep64} {
		m := residual.Clone()
		if err := m.AddDeep(arch); err != nil {
			t.Fatal(err)
		}
		for i := range m.deep {
			m.deep[i].V = float32(i%7-3) * .123
		}
		nets = append(nets, m.Quantize())
	}
	for _, arch := range []Architecture{S1, S2, S3, L1, L2, L3} {
		m := NewModel(arch, 37)
		for i := range m.stack.V {
			m.stack.V[i] = float32(i%9-4) * .047
		}
		for i := range m.residual {
			m.residual[i] = float32(i/(Inputs*len(m.channels))+1) * .015
		}
		nets = append(nets, m.Quantize())
	}
	for _, kernel := range []string{"popcnt", "avx2", "avx-vnni", "avx512f", "vnni512"} {
		t.Run(kernel, func(t *testing.T) {
			if err := Select(kernel); err != nil {
				t.Skip(err)
			}
			defer Select("popcnt")
			r := rand.New(rand.NewSource(789))
			var h [Hidden]uint8
			var w [Hidden]int8
			for i := 0; i < 1000; i++ {
				for j := range h {
					h[j] = uint8(r.Intn(128))
					w[j] = int8(r.Intn(256) - 128)
				}
				if dot(&h, &w) != scalar(&h, &w) {
					t.Fatalf("incorrect dot product %d", i)
				}
			}
			for _, fen := range []string{chess.StartFEN, "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1", "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "8/4k3/8/8/8/8/3K4/R7 b - - 0 1", "8/4k3/8/8/8/8/3K4/R7 w - - 0 1"} {
				b, e := chess.Parse(fen)
				if e != nil {
					t.Fatal(e)
				}
				for _, n := range nets {
					root := n.Start(b)
					for _, m := range b.Legal(nil) {
						child, d := b.Play(m)
						var a Acc
						n.Next(&a, root, b.Kings, &child, d)
						if !slices.Equal(a, n.Start(child)) {
							t.Fatal("incremental mismatch", m)
						}
						if got, want := n.rawScore(n.View(a, child.Side), n.View(a, -child.Side)), referenceRaw(n, child); got != want {
							t.Fatalf("eval %d want %d", got, want)
						}
					}
				}
			}
		})
	}
}

// Check every intermediate output, including lanes masked by the final dot.
func TestFusedReadout(t *testing.T) {
	if err := Select("vnni512"); err != nil || !wideUpdate {
		t.Skip("requires VNNI512 and AVX2")
	}
	defer Select("popcnt")
	var mix mixingLayer[int8, int32]
	r := rand.New(rand.NewSource(391))
	var pre [HeavyWidth]int16
	for trial := 0; trial < 100; trial++ {
		for i := range pre {
			pre[i] = int16(r.Intn(1024) - 512)
		}
		for i := range mix.B {
			mix.B[i] = int32(r.Intn(2*Denom+1) - Denom)
			for j := range mix.W[i] {
				mix.W[i][j] = int8(r.Intn(255) - 127)
			}
		}
		var got [Hidden]uint8
		mixVNNI512(&got, &pre, &mix.W, &mix.B)
		for i, x := range got {
			sum := mix.B[i]
			for j, w := range mix.W[i] {
				sum += int32(w) * int32(max(0, min(127, pre[i/2*Hidden+j])))
			}
			if want := uint8((max(0, min(Denom, sum)) + 32) / 64); x != want {
				t.Fatalf("trial %d lane %d: got %d want %d", trial, i, x, want)
			}
		}
	}
}

func TestCheckpoint(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a.nnue")
	m := New(-3)
	m.Learn(chess.Start(), 1, .003)
	if e := m.Save(path); e != nil {
		t.Fatal(e)
	}
	copy, e := Load(path)
	if e != nil {
		t.Fatal(e)
	}
	if !reflect.DeepEqual(copy, m) {
		t.Fatal("float checkpoint changed")
	}
}

// Dense integer reference, independent of the incremental and SIMD paths.
func referenceHead(n *Net, b chess.Board) (head [Hidden]int32) {
	width := len(n.B)
	act := make([]int32, width)
	for j, bias := range n.B {
		act[j] = int32(bias)
	}
	for s, p := range b.Squares {
		if p == 0 {
			continue
		}
		feature := Feature(p, s, b.Side)
		if len(n.W) > width*Inputs {
			king := b.Kings[chess.Color(b.Side)]
			bucket := 0
			if king%8 >= 4 {
				bucket++
			}
			if b.Side > 0 && king/8 >= 2 || b.Side < 0 && king/8 < 6 {
				bucket += 2
			}
			feature += bucket * Inputs
		}
		start := feature * width
		for j, w := range n.W[start : start+width] {
			act[j] += int32(w)
		}
	}
	for j := range head {
		x := max(0, min(127, act[j]))
		if n.Mix != nil {
			a := n.Mix.B[j]
			for k, w := range n.Mix.W[j] {
				perGroup := Hidden / (width / Hidden)
				a += int32(w) * max(0, min(127, act[j/perGroup*Hidden+k]))
			}
			x = (max(0, min(Denom, a)) + 32) / 64
		}
		head[j] = x
	}
	return head
}

func referenceRaw(n *Net, b chess.Board) int32 {
	head := referenceHead(n, b)
	sum := n.Out
	for j, v := range n.V {
		sum += int32(v) * head[j]
	}
	if n.Stack != nil {
		b.Side = -b.Side
		sum += referenceStack(n.Stack, head, referenceHead(n, b))
	}
	if d := n.Deep; d != nil {
		var delta int64
		for i, weights := range d.W {
			x := d.B[i]
			for j, w := range weights {
				x += int32(w) * head[j]
			}
			delta += int64(d.V[i]) * int64(max(0, min(127, (x+32)/64)))
		}
		sum += int32(math.Floor(float64(delta)/DeepScale + .5))
	}
	return sum
}

func TestFrozenLoss(t *testing.T) {
	b, err := chess.Parse("8/4k3/8/8/8/8/3K4/R7 b - - 0 1")
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []Architecture{Mini, K4Compact, K4Residual} {
		n := NewModel(arch, 63).Quantize()
		if n.bucketed {
			// Make an accidental lookup of the wrong king bank observable.
			clear(n.W[:Inputs*len(n.B)])
		}
		for _, bias := range []int32{-8 * Denom, 13, 8 * Denom} {
			n.Out = bias
			z := float64(referenceRaw(n, b)) / Denom
			p := 1 / (1 + math.Exp(-z))
			for _, target := range []float64{0, .5, 1} {
				want := -target*math.Log(p) - (1-target)*math.Log1p(-p)
				if got := n.Loss(&b, float32(target)); math.Abs(got-want) > 1e-6 {
					t.Fatalf("%s target %g: got %.8f want %.8f", arch, target, got, want)
				}
			}
		}
	}
}

func TestK4Specialization(t *testing.T) {
	heavy, k4 := NewModel(Heavy, 73), NewModel(HeavyK4, 73)
	block := len(heavy.W)
	if !slices.Equal(k4.B, heavy.B) || *k4.Mix != *heavy.Mix || k4.V != heavy.V || k4.Out != heavy.Out {
		t.Fatal("readout differs before training")
	}
	for bank := 0; bank < KingBuckets; bank++ {
		if !slices.Equal(k4.W[bank*block:(bank+1)*block], heavy.W) {
			t.Fatal("initial king bank differs from Heavy", bank)
		}
	}
	original := slices.Clone(heavy.W)
	board := chess.Start() // e1, home e-h (bank 1)
	if heavy.Learn(board, 1, .003) != k4.Learn(board, 1, .003) || slices.Equal(original, heavy.W) {
		t.Fatal("incorrect initial forward pass or no SGD update")
	}
	for bank := 0; bank < KingBuckets; bank++ {
		want := original
		if bank == 1 {
			want = heavy.W
		}
		if !slices.Equal(k4.W[bank*block:(bank+1)*block], want) {
			t.Fatal("SGD updated incorrect rows", bank)
		}
	}
}

func TestResidualFolding(t *testing.T) {
	heavy := NewModel(Heavy, 61).Quantize()
	m := NewModel(K4Residual, 61)
	n := m.Quantize()
	if !slices.Equal(n.B, heavy.B) || *n.Mix != *heavy.Mix || n.V != heavy.V || n.Out != heavy.Out {
		t.Fatal("initial readout differs from Heavy")
	}
	for bank := 0; bank < KingBuckets; bank++ {
		if !slices.Equal(n.W[bank*len(heavy.W):(bank+1)*len(heavy.W)], heavy.W) {
			t.Fatal("initial bank differs from Heavy", bank)
		}
	}
	// In the second group only lanes 64 and 65 can be corrected. The
	// small terms must be added before rounding; the large sum exceeds 1.
	const feature = 135
	row := m.W[feature*HeavyWidth:]
	row[64], row[65], row[66] = .003, -.9, .5
	for bank := 0; bank < KingBuckets; bank++ {
		r := m.residualRow(bank*Inputs + feature)
		r[2], r[3] = float32(bank)*.003, -.1*float32(bank)
	}
	n = m.Quantize()
	masked, err := m.QuantizeWithoutResidual()
	if err != nil || masked.InputSize() != Inputs || m.arch != K4Residual || m.residual == nil {
		t.Fatal("invalid residual ablation", err)
	}
	if masked.W[feature*HeavyWidth+64] != 0 || masked.W[feature*HeavyWidth+65] != -114 ||
		masked.W[feature*HeavyWidth+66] != 64 || masked.V != n.V || *masked.Mix != *n.Mix {
		t.Fatal("ablation changed shared coefficients")
	}
	for bank := 0; bank < KingBuckets; bank++ {
		w := n.W[(bank*Inputs+feature)*HeavyWidth:]
		want := [KingBuckets]int16{0, 1, 1, 2}
		if w[64] != want[bank] || w[65] != int16(math.Round((-0.9-0.1*float64(bank))*127)) || w[66] != 64 {
			t.Fatalf("bank %d folded lanes: %v", bank, w[64:67])
		}
	}
}

func TestResidualGradient(t *testing.T) {
	m := empty(K4Residual)
	board := chess.Start()
	feature := Feature(chess.King, 4, board.Side)
	shared := &m.W[feature*HeavyWidth+65]
	local := &m.residualRow(Inputs + feature)[3] // e1: home e-h, group 1, lane 1
	*shared, *local = .1, .2
	m.Mix.W[2][1], m.V[2] = .4, .5
	const eps = .001
	before := *local
	*local = before + eps
	plus := m.Learn(board, 1, 0)
	*local = before - eps
	minus := m.Learn(board, 1, 0)
	*local = before
	want := (plus - minus) / (2 * eps)
	beforeShared := *shared
	base := m.Clone()
	m.Learn(board, 1, .01)
	if math.Abs(want) < .01 || math.Abs(float64(before-*local)/.01-want) > .0001 ||
		math.Abs(float64(beforeShared-*shared)/.01-want) > .0001 {
		t.Fatalf("incorrect local/shared updates; numerical gradient %g", want)
	}
	for _, bank := range []int{0, 2, 3} {
		if !slices.Equal(m.residualRow(bank*Inputs+feature), make([]float32, Hidden)) {
			t.Fatal("updated unselected bank", bank)
		}
	}
	// Frozen-policy training must commit the local correction with the
	// same factor as the shared update, leaving the batch base untouched.
	merged := base.Clone()
	merged.MergeLocal(base, m, 4)
	if base.residualRow(Inputs + feature)[3] != before ||
		merged.residualRow(Inputs + feature)[3] != before+(*local-before)/4 {
		t.Fatal("incorrect residual clone or batch merge")
	}
}

func TestHeavyGradient(t *testing.T) {
	for _, arch := range []Architecture{Heavy, K4Compact} {
		t.Run(string(arch), func(t *testing.T) { checkGroupGradient(t, arch) })
	}
}

func checkGroupGradient(t *testing.T, arch Architecture) {
	t.Helper()
	m := empty(arch)
	b := chess.Start()
	width := len(m.B)
	feature := Feature(b.Squares[4], 4, b.Side)
	if arch.UsesKingBuckets() {
		feature += Inputs // e1 is in the home e-h bank
	}
	i := feature*width + width - 1
	m.W[i] = .03
	m.B[width-1] = .35
	m.Mix.B[63] = .2
	m.Mix.W[63][63] = .4
	m.V[63] = .5
	m.Out = .1
	for _, weight := range []func(*Model) *float32{
		func(m *Model) *float32 { return &m.W[i] }, func(m *Model) *float32 { return &m.B[width-1] },
		func(m *Model) *float32 { return &m.Mix.W[63][63] }, func(m *Model) *float32 { return &m.Mix.B[63] },
		func(m *Model) *float32 { return &m.V[63] }, func(m *Model) *float32 { return &m.Out },
	} {
		plus, minus, trained := m.Clone(), m.Clone(), m.Clone()
		const eps = .001
		*weight(plus) += eps
		*weight(minus) -= eps
		want := (plus.Learn(b, 1, 0) - minus.Learn(b, 1, 0)) / (2 * eps)
		trained.Learn(b, 1, .01)
		got := float64(*weight(m)-*weight(trained)) / .01
		if math.Abs(want-got) > .0001 {
			t.Fatalf("SGD gradient %g; numerical gradient %g", got, want)
		}
	}
}

// Same board and occupancy for both king moves: only e1-d1 crosses a bank.
func BenchmarkKingMoveEval(b *testing.B) {
	if err := Select("auto"); err != nil {
		b.Fatal(err)
	}
	board, err := chess.Parse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1K1NR w KQkq - 0 1")
	if err != nil {
		b.Fatal(err)
	}
	for _, arch := range []Architecture{Heavy, HeavyK4, K4Compact, K4Residual, K4ResDeep16, K4ResDeep32, K4ResDeep64} {
		n := NewModel(arch, 1).Quantize()
		parent := n.Start(board)
		for _, move := range board.Legal(nil) {
			if move.String() != "e1d1" && move.String() != "e1f1" {
				continue
			}
			b.Run(string(arch)+"/"+move.String(), func(b *testing.B) {
				child, d := board.Play(move)
				dst := n.Start(child)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					n.Next(&dst, parent, board.Kings, &child, d)
					n.Eval(&child, &dst)
				}
			})
		}
	}
}
