package nnue

import (
	"math"

	"slopaganda-chess/internal/chess"
)

// Zero inherits the base learning rate. Extra refers to newly allocated
// king lanes (all S lanes, or lanes 2..13 in each L group).
type StackRates struct {
	Extra, Hidden, Readout float32
}

// Measured before the SGD step, summed over the samples of finished games.
type StackStats struct {
	Units   int
	Clipped [3]int
	GradSq  [3]float64
}

func (s *StackStats) Add(other StackStats) {
	s.Units += other.Units
	for i := range s.Clipped {
		s.Clipped[i] += other.Clipped[i]
		s.GradSq[i] += other.GradSq[i]
	}
}

// StackWeights snapshots the three quantized weight matrices and the
// higher-precision output vector, without expanding the four feature banks.
func (m *Model) StackWeights() [4][]int16 {
	var weights [4][]int16
	if m.stack != nil {
		for i, layer := range m.stack.Layers {
			weights[i] = make([]int16, len(layer.W))
			for j, w := range layer.W {
				weights[i][j] = int16(q(w, 64, 127))
			}
		}
		for _, v := range m.stack.V {
			weights[3] = append(weights[3], int16(q(v, 64*DeepScale, 127*DeepScale)))
		}
	}
	return weights
}

type stackPass struct {
	input [3 * Hidden]float32
	h     [3][maxStackWidth]float32
}

func (p *stackPass) forward(s *stack[float32, float32], views *[2]trainingView) float32 {
	inputs := s.Inputs()
	for i := 0; i < Hidden; i++ {
		p.input[i] = clip(views[0].head[i])
		if inputs > Hidden {
			p.input[Hidden+i] = clip(views[1].head[i])
			if inputs == 3*Hidden {
				p.input[2*Hidden+i] = p.input[i] * p.input[Hidden+i]
			}
		}
	}
	x := p.input[:inputs]
	for l, layer := range s.Layers {
		for i, b := range layer.B {
			sum := b
			for j, w := range layer.W[i*len(x) : (i+1)*len(x)] {
				sum += x[j] * w
			}
			if l == 2 {
				sum += p.h[0][i]
			}
			p.h[l][i] = clip(sum)
		}
		x = p.h[l][:len(s.V)]
	}
	var correction float32
	for i, w := range s.V {
		correction += w * x[i]
	}
	return correction
}

// Backpropagate unscaled loss gradients. The layer-specific rates apply
// only to parameter updates, never to gradients traveling to earlier layers.
func (p *stackPass) backward(s *stack[float32, float32], g float32, rates StackRates, stats *StackStats) (dx [3 * Hidden]float32) {
	var dh [3][maxStackWidth]float32
	for i, v := range s.V {
		dh[2][i] = g * v
		s.V[i] = adjustWeight(v, rates.Readout*g*p.h[2][i])
	}
	if stats != nil {
		stats.Units += len(s.V)
	}
	for l := 2; l >= 0; l-- {
		layer := s.Layers[l]
		x, prev := p.input[:s.Inputs()], dx[:]
		if l != 0 {
			x, prev = p.h[l-1][:len(s.V)], dh[l-1][:]
		}
		for i, b := range layer.B {
			if y := p.h[l][i]; y == 0 || y == 1 {
				if stats != nil {
					stats.Clipped[l]++
				}
				continue
			}
			d := dh[l][i]
			if stats != nil {
				stats.GradSq[l] += float64(d) * float64(d)
			}
			if l == 2 {
				dh[0][i] += d
			}
			step := rates.Hidden * d
			layer.B[i] = max(-1, min(1, b-step))
			row := layer.W[i*len(x) : (i+1)*len(x)]
			for j, w := range row {
				prev[j] += d * w
				row[j] = adjustWeight(w, step*x[j])
			}
		}
	}
	return dx
}

func (m *Model) learnStack(b chess.Board, target, rate float32, rates StackRates, stats *StackStats) float64 {
	if rates.Hidden == 0 {
		rates.Hidden = rate
	}
	if rates.Readout == 0 {
		rates.Readout = rate
	}
	if rates.Extra == 0 {
		rates.Extra = rate
	}
	width, inputs := len(m.B), m.stack.Inputs()
	var views [2]trainingView
	var pre, grad [2][HeavyWidth]float32
	views[0] = m.forward(&b, b.Side, pre[0][:width])
	if inputs > Hidden {
		views[1] = m.forward(&b, -b.Side, pre[1][:width])
	}
	var p stackPass
	z := m.Out
	for j, v := range m.V {
		z += v * clip(views[0].head[j])
	}
	z += p.forward(m.stack, &views)
	g := float32(1/(1+math.Exp(-float64(z)))) - target
	m.Out = max(-8, min(8, m.Out-rate*g))
	dx := p.backward(m.stack, g, rates, stats)

	// Both uses of the grouped layer see the same pre-update weights.
	perGroup := Hidden * Hidden / width
	for i, v := range m.V {
		da, db := g*v+dx[i], dx[Hidden+i]
		if inputs == 3*Hidden {
			da += dx[2*Hidden+i] * p.input[Hidden+i]
			db += dx[2*Hidden+i] * p.input[i]
		}
		m.V[i] = adjustWeight(v, rate*g*p.input[i])
		if x := p.input[i]; x == 0 || x == 1 {
			da = 0
		}
		if x := p.input[Hidden+i]; x == 0 || x == 1 {
			db = 0
		}
		if da == 0 && db == 0 {
			continue
		}
		m.Mix.B[i] = max(-1, min(1, m.Mix.B[i]-rate*(da+db)))
		for k, w := range m.Mix.W[i] {
			j := i/perGroup*Hidden + k
			grad[0][j] += da * w
			grad[1][j] += db * w
			dw := da*clip(pre[0][j]) + db*clip(pre[1][j])
			m.Mix.W[i][k] = adjustWeight(w, rate*dw)
		}
	}
	var sum [HeavyWidth]float32
	for j := range m.B {
		for side := range views {
			if x := pre[side][j]; x <= 0 || x >= 1 {
				grad[side][j] = 0
			}
		}
		sum[j] = grad[0][j] + grad[1][j]
		m.B[j] = max(-1, min(1, m.B[j]-rate*sum[j]))
	}

	// A piece-square row may be active in both views. Combine such updates
	// before clipping, including king corrections when the banks coincide.
	var used [Inputs]uint8
	for side := range views {
		v := &views[side]
		for _, f := range v.features[:v.count] {
			used[f] |= 1 << side
		}
	}
	for side := range views {
		v := &views[side]
		for _, f := range v.features[:v.count] {
			both := used[f] == 3
			d := grad[side][:width]
			if both {
				d = sum[:width]
			}
			if !both || side == 0 {
				row := m.W[f*width : (f+1)*width]
				for j, w := range row {
					row[j] = max(-1, min(1, w-rate*d[j]))
				}
			}
			if views[0].base != views[1].base {
				d = grad[side][:width]
			} else if both && side == 1 {
				continue
			}
			row := m.residualRow(v.base + f)
			for k, channel := range m.channels {
				lr := rates.Extra
				if width == HeavyWidth && channel%Hidden < 2 {
					lr = rate
				}
				row[k] = max(-1, min(1, row[k]-lr*d[channel]))
			}
		}
	}
	m.Updates++
	return logLoss(z, target)
}
