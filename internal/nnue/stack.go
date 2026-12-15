package nnue

import (
	"math"
	"math/rand"
	"slices"
)

const largeLanes = 14
const maxStackWidth = 128

func (a Architecture) StackWidth() int {
	switch a {
	case S1, S2, S3:
		return 32
	case L1, L2, L3:
		return 128
	}
	return 0
}

// Variant 1 sees the moving side, 2 adds the opponent, and 3 also sees
// their elementwise product. Both perspectives share the entire trunk.
func (a Architecture) stackInputs() int {
	switch a {
	case S1, L1:
		return Hidden
	case S2, L2:
		return 2 * Hidden
	case S3, L3:
		return 3 * Hidden
	}
	return 0
}

type dense[W, B any] struct {
	W []W // output-major
	B []B
}

type stack[W, B any] struct {
	Layers [3]dense[W, B]
	V      []B // shares the base readout's bias
}

func (s *stack[W, B]) Inputs() int { return len(s.Layers[0].W) / len(s.V) }

func makeStack[W, B any](inputs, width int) *stack[W, B] {
	s := &stack[W, B]{V: make([]B, width)}
	for i := range s.Layers {
		s.Layers[i] = dense[W, B]{W: make([]W, inputs*width), B: make([]B, width)}
		inputs = width
	}
	return s
}

func (m *Model) initStack(a Architecture) {
	if a.StackWidth() == 32 {
		m.initBanks(CompactWidth, 4)
	} else {
		m.initBanks(HeavyWidth, largeLanes)
	}
	m.stack = makeStack[float32, float32](a.stackInputs(), a.StackWidth())
}

func (s *stack[W, B]) clone() *stack[W, B] {
	c := *s
	c.V = slices.Clone(s.V)
	for i, layer := range s.Layers {
		c.Layers[i] = dense[W, B]{W: slices.Clone(layer.W), B: slices.Clone(layer.B)}
	}
	return &c
}

// Start with zero correction, but nonzero hidden weights so the output
// vector learns on the first sample. Layer 3 receives H1 before clipping.
func initializeStack(s *stack[float32, float32], seed int64) {
	for l, layer := range s.Layers {
		r := rand.New(rand.NewSource(seed ^ (0x534c3300 + int64(l))))
		scale := 1 / math.Sqrt(float64(len(layer.W)/len(layer.B)))
		for i := range layer.W {
			layer.W[i] = float32(r.NormFloat64() * scale)
		}
		if l < 2 {
			for i := range layer.B {
				layer.B[i] = .2
			}
		}
	}
}

type quantizedStack struct {
	*stack[int8, int32]
	packed [3][]int8 // VNNI: 16 output lanes, 4 input bytes per lane
}

func quantizeStack(s *stack[float32, float32]) *quantizedStack {
	d := &quantizedStack{stack: makeStack[int8, int32](s.Inputs(), len(s.V))}
	for i, v := range s.V {
		d.V[i] = int32(q(v, 64*DeepScale, 127*DeepScale))
	}
	for l, layer := range s.Layers {
		dst := d.Layers[l]
		d.packed[l] = make([]int8, len(layer.W))
		inputs := len(layer.W) / len(layer.B)
		for i, b := range layer.B {
			dst.B[i] = int32(q(b, Denom, Denom))
			for j := 0; j < inputs; j++ {
				v := int8(q(layer.W[i*inputs+j], 64, 127))
				dst.W[i*inputs+j] = v
				d.packed[l][i/16*16*inputs+j/4*64+i%16*4+j%4] = v
			}
		}
	}
	return d
}

func (s *quantizedStack) correction(us, them *[Hidden]uint8) int32 {
	var input [3 * Hidden]uint8
	n, width := s.Inputs(), len(s.V)
	copy(input[:], us[:])
	if n >= 2*Hidden {
		copy(input[Hidden:], them[:])
	}
	if n == 3*Hidden {
		for i, x := range us {
			input[2*Hidden+i] = uint8((int(x)*int(them[i]) + 63) / 127)
		}
	}
	var h [3][maxStackWidth]uint8
	x := input[:n]
	for l, layer := range s.Layers {
		var skip *uint8
		if l == 2 {
			skip = &h[0][0]
		}
		if activeKernel == vnni512 {
			denseVNNI512(&h[l][0], &x[0], &s.packed[l][0], &layer.B[0], skip, len(x), width)
		} else {
			for i, bias := range layer.B {
				sum := bias
				row := layer.W[i*len(x) : (i+1)*len(x)]
				if len(x) < Hidden {
					for j, w := range row {
						sum += int32(x[j]) * int32(w)
					}
				} else {
					for j := 0; j < len(x); j += Hidden {
						sum += dot((*[Hidden]uint8)(x[j:]), (*[Hidden]int8)(row[j:]))
					}
				}
				if skip != nil {
					sum += int32(h[0][i]) * 64
				}
				h[l][i] = uint8((max(0, min(Denom, sum)) + 32) / 64)
			}
		}
		x = h[l][:width]
	}
	var sum int32
	for i, v := range s.V {
		sum += v * int32(x[i])
	}
	return (sum + DeepScale/2) >> 6
}
