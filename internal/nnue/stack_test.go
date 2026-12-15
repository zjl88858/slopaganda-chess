package nnue

import (
	"math"
	"slices"
	"testing"

	"slopaganda-chess/internal/chess"
)

// Independent, unbatched reference. Round in floating point to compare
// the integer paths, including negative output and saturated skip values.
func referenceStack(s *quantizedStack, a, b [Hidden]int32) int32 {
	x := a[:]
	if s.Inputs() >= 128 {
		x = append(x, b[:]...)
	}
	if s.Inputs() == 192 {
		for i := range a {
			x = append(x, int32(math.Round(float64(a[i]*b[i])/127)))
		}
	}
	var first []int32
	for l, layer := range s.Layers {
		y := make([]int32, len(layer.B))
		for i, bias := range layer.B {
			v := int64(bias)
			for j, h := range x {
				v += int64(h) * int64(layer.W[i*len(x)+j])
			}
			if l == 2 {
				v += int64(first[i]) * 64
			}
			y[i] = int32(math.Round(max(0, min(127, float64(v)/64))))
		}
		if l == 0 {
			first = y
		}
		x = y
	}
	var score int64
	for i, v := range s.V {
		score += int64(x[i]) * int64(v)
	}
	return int32(math.Floor(float64(score)/64 + .5))
}

func TestStackFork(t *testing.T) {
	base := NewModel(K4Residual, 5668)
	base.Games, base.Updates = 400000, 21957090
	for i := range base.residual {
		base.residual[i] = float32(i%23-11) / 127
	}
	ref := base.Quantize()
	board := chess.Start()
	for _, tc := range []struct {
		arch Architecture
		size int
	}{
		{S1, 500481}, {S2, 502529}, {S3, 504577},
		{L1, 2996865}, {L2, 3005057}, {L3, 3013249},
	} {
		m := base.Clone()
		err := m.AddDeep(tc.arch)
		if tc.arch.StackWidth() == 32 {
			if err == nil {
				t.Fatal("lossy S conversion accepted")
			}
			m = NewModel(tc.arch, 5668)
		} else {
			if err != nil {
				t.Fatal(err)
			}
			got := m.Quantize()
			if m.Seed != base.Seed || m.Games != base.Games || m.Updates != base.Updates ||
				!slices.Equal(ref.W, got.W) || ref.Loss(&board, 1) != got.Loss(&board, 1) ||
				!slices.Equal(ref.B, got.B) || *ref.Mix != *got.Mix || ref.V != got.V {
				t.Fatal("trained checkpoint altered at fork", tc.arch)
			}
		}
		if m.Parameters() != tc.size || m.Architecture() != tc.arch || m.AddDeep(L1) == nil {
			t.Fatal("wrong architecture, size or destructive conversion", tc.arch)
		}
		local := m.Clone()
		local.Learn(board, 1, .003)
		if slices.Equal(m.stack.V, local.stack.V) {
			t.Fatal("output failed to learn", tc.arch)
		}
		merged := m.Clone()
		merged.MergeLocal(m, local, 4)
		for j, v := range merged.stack.V {
			if v != local.stack.V[j]/4 {
				t.Fatal("incorrect frozen batch merge", tc.arch)
			}
		}
	}
}

func TestStackGradient(t *testing.T) {
	// Opposite wings select different banks. The symmetric start also
	// exercises a shared row appearing in both views of the same sample.
	for _, fen := range []string{chess.StartFEN, "2k5/7p/8/8/8/8/P7/4K3 w - - 0 1"} {
		b, err := chess.Parse(fen)
		if err != nil {
			t.Fatal(err)
		}
		for _, arch := range []Architecture{S3, L3} {
			m := empty(arch)
			us := Feature(chess.King, 4, 1)
			them := Feature(-chess.King, b.Kings[1], -1)
			otherBank := KingBucket(b.Kings[1], -1) * Inputs
			m.B[2] = .2
			m.W[us*len(m.B)+2] = .15
			m.residualRow(otherBank + them)[2] = .05
			m.Mix.W[0][2], m.Mix.B[0], m.V[0] = .6, .1, .2
			h := &m.stack.Layers
			h[0].W[0], h[0].W[64], h[0].W[128], h[0].B[0] = .2, .3, .5, .03
			h[1].W[0], h[1].B[0] = .6, .1
			h[2].W[0], h[2].B[0], m.stack.V[0] = .5, .1, .7
			const lr = .01
			r := StackRates{Extra: .02, Hidden: .03, Readout: .04}
			params := []struct {
				p    *float32
				rate float32
			}{
				{&m.B[2], lr}, {&m.W[us*len(m.B)+2], lr}, {&m.W[them*len(m.B)+2], lr},
				{&m.residualRow(Inputs + us)[2], r.Extra}, {&m.residualRow(otherBank + them)[2], r.Extra},
				{&m.Mix.W[0][2], lr}, {&m.V[0], lr}, {&h[0].W[128], r.Hidden},
				{&h[0].B[0], r.Hidden}, {&h[1].W[0], r.Hidden}, {&h[2].W[0], r.Hidden}, {&m.stack.V[0], r.Readout},
			}
			before, want := make([]float32, len(params)), make([]float64, len(params))
			for i, param := range params {
				const eps = .001
				before[i] = *param.p
				*param.p = before[i] + eps
				plus := m.Learn(b, 1, 0)
				*param.p = before[i] - eps
				minus := m.Learn(b, 1, 0)
				*param.p = before[i]
				want[i] = (plus - minus) / (2 * eps)
			}
			m.LearnWithRates(b, 1, lr, r, nil)
			for i, param := range params {
				got := float64((before[i] - *param.p) / param.rate)
				if math.Abs(want[i]) < .001 || math.Abs(want[i]-got) > .0001 {
					t.Fatalf("%s %s parameter %d: SGD gradient %g, numerical %g", arch, fen, i, got, want[i])
				}
			}
		}
	}
}
