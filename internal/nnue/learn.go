package nnue

import (
	"math"
	"math/bits"

	"slopaganda-chess/internal/chess"
)

// Each local model started from the same base. The caller reduces in game order.
func (m *Model) MergeLocal(base, local *Model, batch int) {
	scale := 1 / float32(batch)
	merge := func(dst, from, updated []float32) {
		for i := range dst {
			dst[i] += (updated[i] - from[i]) * scale
		}
	}
	merge(m.W, base.W, local.W)
	merge(m.residual, base.residual, local.residual)
	merge(m.B, base.B, local.B)
	merge(m.V[:], base.V[:], local.V[:])
	for i := range m.deep {
		u, b, l := &m.deep[i], &base.deep[i], &local.deep[i]
		merge(u.W[:], b.W[:], l.W[:])
		u.B += (l.B - b.B) * scale
		u.V += (l.V - b.V) * scale
	}
	if m.stack != nil {
		for i, layer := range m.stack.Layers {
			merge(layer.W, base.stack.Layers[i].W, local.stack.Layers[i].W)
			merge(layer.B, base.stack.Layers[i].B, local.stack.Layers[i].B)
		}
		merge(m.stack.V, base.stack.V, local.stack.V)
	}
	m.Out += (local.Out - base.Out) * scale
	if m.Mix != nil {
		merge(m.Mix.B[:], base.Mix.B[:], local.Mix.B[:])
		for j := range m.Mix.W {
			merge(m.Mix.W[j][:], base.Mix.W[j][:], local.Mix.W[j][:])
		}
	}
	m.Updates += local.Updates - base.Updates
}

func clip(x float32) float32                { return max(0, min(1, x)) }
func adjustWeight(w, delta float32) float32 { return max(-127./64, min(127./64, w-delta)) }

func logLoss(z, target float32) float64 {
	return math.Max(float64(z), 0) - float64(target*z) + math.Log1p(math.Exp(-math.Abs(float64(z))))
}

// Loss measures the frozen playing network before training on the outcome.
// Use the integer readout directly, without rounding to UCI display units.
func (n *Net) Loss(b *chess.Board, target float32) float64 {
	var pre [HeavyWidth]int16
	view := pre[:len(n.B)]
	n.refresh(view, b, b.Side, n.InputOffset(b, b.Side))
	var opponent []int16
	if n.Dual() {
		var other [HeavyWidth]int16
		opponent = other[:len(n.B)]
		n.refresh(opponent, b, -b.Side, n.InputOffset(b, -b.Side))
	}
	return logLoss(float32(n.rawScore(view, opponent))/Denom, target)
}

// The separate workspace sizes keep Mini's training cost independent of Heavy.
func (m *Model) Learn(b chess.Board, target, rate float32) float64 {
	return m.LearnWithRates(b, target, rate, StackRates{}, nil)
}

func (m *Model) LearnWithRates(b chess.Board, target, rate float32, rates StackRates, stats *StackStats) float64 {
	if m.stack != nil {
		return m.learnStack(b, target, rate, rates, stats)
	}
	if m.Mix == nil {
		var pre, grad [Hidden]float32
		return m.learn(b, target, rate, pre[:], grad[:])
	}
	var pre, grad [HeavyWidth]float32
	return m.learn(b, target, rate, pre[:len(m.B)], grad[:len(m.B)])
}

type trainingView struct {
	features    [64]int
	count, base int
	head        [Hidden]float32 // grouped preactivations, before clipping
}

func (m *Model) forward(b *chess.Board, side int8, pre []float32) (v trainingView) {
	width := len(pre)
	if m.arch.UsesKingBuckets() {
		v.base = KingBucket(b.Kings[chess.Color(side)], side) * Inputs
	}
	weightBase := v.base
	if m.residual != nil {
		weightBase = 0
	}
	copy(pre, m.B)
	for occ := b.Occ; occ != 0; occ &= occ - 1 {
		s := bits.TrailingZeros64(occ)
		feature := Feature(b.Squares[s], s, side)
		offset := (weightBase + feature) * width
		v.features[v.count] = feature
		v.count++
		for j, w := range m.W[offset : offset+width] {
			pre[j] += w
		}
		if m.residual != nil {
			for k, delta := range m.residualRow(v.base + feature) {
				pre[m.channels[k]] += delta
			}
		}
	}
	outputsPerGroup := Hidden * Hidden / width
	if m.Mix != nil {
		v.head = m.Mix.B
		for j := range v.head {
			group := pre[j/outputsPerGroup*Hidden:]
			for k, w := range m.Mix.W[j] {
				v.head[j] += w * clip(group[k])
			}
		}
	} else {
		copy(v.head[:], pre)
	}
	return v
}

func (m *Model) learn(b chess.Board, target, rate float32, pre, grad []float32) float64 {
	v := m.forward(&b, b.Side, pre)
	head := v.head[:]
	width := len(pre)
	outputsPerGroup := Hidden * Hidden / width
	z := m.Out
	for j, x := range head {
		z += m.V[j] * clip(x)
	}
	var deepPre, deepGrad [Hidden]float32
	for i := range m.deep {
		u := &m.deep[i]
		x := u.B
		for j, w := range u.W {
			x += w * clip(head[j])
		}
		deepPre[i] = x
		z += u.V * clip(x)
	}
	p := 1 / (1 + math.Exp(-float64(z)))
	g := rate * (float32(p) - target)
	m.Out = max(-8, min(8, m.Out-g))
	for i := range m.deep {
		u := &m.deep[i]
		d := g * u.V
		u.V = adjustWeight(u.V, g*clip(deepPre[i]))
		if deepPre[i] <= 0 || deepPre[i] >= 1 {
			continue
		}
		u.B = max(-1, min(1, u.B-d))
		for j, w := range u.W {
			deepGrad[j] += d * w
			u.W[j] = adjustWeight(w, d*clip(head[j]))
		}
	}
	for j, x := range head {
		d := g*m.V[j] + deepGrad[j] // both paths, before updating V
		m.V[j] = adjustWeight(m.V[j], g*clip(x))
		if x <= 0 || x >= 1 {
			continue
		}
		if m.Mix == nil {
			grad[j] = d
			continue
		}
		m.Mix.B[j] = max(-1, min(1, m.Mix.B[j]-d))
		start := j / outputsPerGroup * Hidden
		for k, w := range m.Mix.W[j] {
			i := start + k
			if pre[i] > 0 && pre[i] < 1 {
				grad[i] += d * w
			}
			m.Mix.W[j][k] = adjustWeight(w, d*clip(pre[i]))
		}
	}
	for j, d := range grad {
		m.B[j] = max(-1, min(1, m.B[j]-d))
	}
	weightBase := v.base
	if m.residual != nil {
		weightBase = 0
	}
	for _, feature := range v.features[:v.count] {
		offset := (weightBase + feature) * width
		row := m.W[offset : offset+width]
		for j, d := range grad {
			row[j] = max(-1, min(1, row[j]-d))
		}
		if m.residual != nil {
			correction := m.residualRow(v.base + feature)
			for k, w := range correction {
				correction[k] = max(-1, min(1, w-grad[m.channels[k]]))
			}
		}
	}
	m.Updates++
	return logLoss(z, target)
}
