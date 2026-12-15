package nnue

import (
	"fmt"
	"math/rand"
)

// A dense correction parallel to the original 64 -> 1 readout. Both paths
// consume the same clipped outputs of the grouped layer and share m.Out.
type deepUnit struct {
	W    [Hidden]float32
	B, V float32
}

// AddDeep is deliberately one-way. Reinitializing an already trained branch
// or silently resizing it would discard part of the checkpoint.
func (m *Model) AddDeep(arch Architecture) error {
	if m.arch != K4Residual || arch.DeepWidth() == 0 && arch.StackWidth() != 128 {
		return fmt.Errorf("cannot convert %s to %s; only K4Residual -> K4ResDeep16/32/64 or L1/L2/L3 is supported", m.arch, arch)
	}
	m.arch = arch
	if arch.StackWidth() == 128 {
		old := *m
		m.initStack(arch)
		for i := 0; i < KingBuckets*Inputs; i++ {
			src, dst := old.residualRow(i), m.residualRow(i)
			for group := 0; group < HeavyWidth/Hidden; group++ {
				copy(dst[group*largeLanes:], src[2*group:2*group+2])
			}
		}
		initializeStack(m.stack, m.Seed)
		return nil
	}
	m.deep = make([]deepUnit, arch.DeepWidth())
	m.initDeep()
	return nil
}

func (m *Model) initDeep() {
	if len(m.deep) == 0 {
		return
	}
	// A separate stream gives all widths an identical prefix. Zero output
	// coefficients preserve the original score, but allow V to learn immediately.
	r := rand.New(rand.NewSource(m.Seed ^ 0x4b34526573446565))
	for i := range m.deep {
		u := &m.deep[i]
		u.B = .2
		for k := range u.W {
			u.W[k] = float32(r.NormFloat64() * .125)
		}
	}
}

// Deep output weights start at zero. Keep six extra fractional bits so
// small corrections survive quantization during low-rate continuation.
const DeepScale = 64

type deepLayer struct {
	W      [][Hidden]int8
	B, V   []int32
	packed [][Hidden]int8 // 16 output lanes per tile, four inputs per dword
}

func quantizeDeep(units []deepUnit) *deepLayer {
	width := len(units)
	if width == 0 {
		return nil
	}
	d := &deepLayer{
		W: make([][Hidden]int8, width), packed: make([][Hidden]int8, width),
		B: make([]int32, width), V: make([]int32, width),
	}
	for i := range units {
		u := &units[i]
		d.B[i] = int32(q(u.B, Denom, Denom))
		d.V[i] = int32(q(u.V, 64*DeepScale, 127*DeepScale))
		for j, w := range u.W {
			v := int8(q(w, 64, 127))
			d.W[i][j] = v
			d.packed[i/16*16+j/4][i%16*4+j%4] = v
		}
	}
	return d
}

func (d *deepLayer) correction(h *[Hidden]uint8) int32 {
	var sum int32
	if activeKernel == vnni512 {
		sum = deepVNNI512(h, &d.packed[0], &d.B[0], &d.V[0], len(d.W))
	} else {
		for i := range d.W {
			x := d.B[i] + dot(h, &d.W[i])
			sum += ((max(0, min(Denom, x)) + 32) / 64) * d.V[i]
		}
	}
	// Signed floor((sum + 32) / 64), including negative corrections.
	return (sum + DeepScale/2) >> 6
}
