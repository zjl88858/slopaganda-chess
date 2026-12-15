package nnue

import (
	"math"
	"slices"
	"testing"

	"slopaganda-chess/internal/chess"
)

func TestDeepFork(t *testing.T) {
	b := chess.Start()
	base := NewModel(K4Residual, 123)
	base.Learn(b, 1, .003)
	base.Games = 400000
	n := base.Quantize()
	masks := [4]uint64{0x3333333333333333, 0xaaaaaaaaaaaaaaaa, 0xffffffff, 0x0f0f0f0f0f0f0f0f}
	var prefix []deepUnit
	for _, arch := range []Architecture{K4ResDeep16, K4ResDeep32, K4ResDeep64} {
		m := base.Clone()
		if err := m.AddDeep(arch); err != nil {
			t.Fatal(err)
		}
		if m.Seed != base.Seed || m.Games != base.Games || m.Updates != base.Updates ||
			m.Parameters()-base.Parameters() != 66*arch.DeepWidth() ||
			!slices.Equal(m.deep[:len(prefix)], prefix) {
			t.Fatal("fork changed training state or initial prefix", arch)
		}
		prefix = slices.Clone(m.deep)
		deep := m.Quantize()
		if !slices.Equal(n.W, deep.W) || *n.Mix != *deep.Mix || n.Loss(&b, 0) != deep.Loss(&b, 0) ||
			n.Disagreement(b, masks) != deep.Disagreement(b, masks) {
			t.Fatal("fork changed the frozen policy", arch)
		}
		if m.Learn(b, 0, .003) != base.Clone().Learn(b, 0, .003) {
			t.Fatal("fork changed the initial floating point loss", arch)
		}
		if slices.Equal(m.deep, prefix) {
			t.Fatal("zero readout did not start learning", arch)
		}
		if m.AddDeep(arch) == nil || New(1).AddDeep(arch) == nil {
			t.Fatal("accepted a destructive conversion")
		}
	}
}

func TestDeepGradient(t *testing.T) {
	m := empty(K4ResDeep32)
	b := chess.Start()
	feature := Feature(chess.King, 4, b.Side)
	m.W[feature*HeavyWidth] = .25
	m.residualRow(Inputs + feature)[0] = .125
	m.Mix.W[0][0], m.Mix.B[63] = .5, .3
	m.V[0] = -.1
	u := &m.deep[31]
	u.W[0], u.W[63], u.B, u.V = .5, .3, .2, .7
	// Exercise both paths to the first group and only the dense path to
	// the last group. Check the gradient all the way back to the king bank.
	params := []*float32{&u.W[0], &u.W[63], &u.B, &u.V, &m.Mix.B[63], &m.V[0],
		&m.Mix.W[0][0], &m.W[feature*HeavyWidth], &m.residualRow(Inputs + feature)[0]}
	before, want := make([]float32, len(params)), make([]float64, len(params))
	for i, p := range params {
		before[i] = *p
		const eps = .001
		*p = before[i] + eps
		plus := m.Learn(b, 1, 0)
		*p = before[i] - eps
		minus := m.Learn(b, 1, 0)
		*p = before[i]
		want[i] = (plus - minus) / (2 * eps)
	}
	base := m.Clone()
	m.Learn(b, 1, .01)
	for i, p := range params {
		if got := float64(before[i]-*p) / .01; math.Abs(want[i]) < .001 || math.Abs(got-want[i]) > .0001 {
			t.Fatalf("parameter %d: SGD gradient %g, numerical gradient %g", i, got, want[i])
		}
	}
	merged := base.Clone()
	merged.MergeLocal(base, m, 4)
	if base.deep[31].V != before[3] || merged.deep[31].V != before[3]+(u.V-before[3])/4 {
		t.Fatal("deep readout not averaged from a frozen base")
	}
}
