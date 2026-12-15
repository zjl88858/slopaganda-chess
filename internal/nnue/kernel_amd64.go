package nnue

import "fmt"

// Kernel is set at link time for each distribution executable.
var Kernel = "auto"

// Direct calls keep the hot 64-byte activation blocks on the stack.
type kernelID int

const (
	reference kernelID = iota
	sse2
	avx2
	vex
	avx512
	vnni512
)

var activeKernel = reference

func dot(a *[Hidden]uint8, w *[Hidden]int8) int32 {
	switch activeKernel {
	case sse2:
		return dotSSE2(a, w)
	case avx2:
		return dotAVX2(a, w)
	case vex:
		return dotVEX(a, w)
	case avx512:
		return dotF(a, w)
	case vnni512:
		return dotZ(a, w)
	default:
		return scalar(a, w)
	}
}

var wideUpdate bool

func scalar(a *[Hidden]uint8, w *[Hidden]int8) int32 {
	var n int32
	for i, x := range a {
		n += int32(x) * int32(w[i])
	}
	return n
}
func cpuid(leaf, sub uint32) (a, b, c, d uint32)
func xgetbv() uint32

//go:noescape
func dotSSE2(a *[Hidden]uint8, w *[Hidden]int8) int32

//go:noescape
func dotAVX2(a *[Hidden]uint8, w *[Hidden]int8) int32

//go:noescape
func dotVEX(a *[Hidden]uint8, w *[Hidden]int8) int32

//go:noescape
func dotF(a *[Hidden]uint8, w *[Hidden]int8) int32

//go:noescape
func dotZ(a *[Hidden]uint8, w *[Hidden]int8) int32

//go:noescape
func updateAVX2(a, w *int16, width int, sign int16)

//go:noescape
func moveAVX2(dst, parent, remove, add, captured *int16, width int)

//go:noescape
func activateAVX2(dst *[Hidden]uint8, src *[Hidden]int16)

//go:noescape
func mixVNNI512(dst *[Hidden]uint8, src *[HeavyWidth]int16, w *[Hidden][Hidden]int8, bias *[Hidden]int32)

//go:noescape
func deepVNNI512(h *[Hidden]uint8, packed *[Hidden]int8, bias, v *int32, width int) int32

//go:noescape
func denseVNNI512(dst, src *uint8, packed *int8, bias *int32, skip *uint8, inputs, width int)

func Select(name string) error {
	if name == "auto" {
		for _, candidate := range []string{"vnni512", "avx-vnni", "avx512f", "avx2", "popcnt"} {
			if Select(candidate) == nil {
				return nil
			}
		}
		return fmt.Errorf("no supported x86-64 kernel")
	}
	_, _, c, _ := cpuid(1, 0)
	var x uint32
	if c&(1<<27) != 0 {
		x = xgetbv()
	}
	maxLeaf, _, _, _ := cpuid(0, 0)
	var b7, c7, a71 uint32
	if maxLeaf >= 7 {
		var subs uint32
		subs, b7, c7, _ = cpuid(7, 0)
		if subs >= 1 {
			a71, _, _, _ = cpuid(7, 1)
		}
	}
	y := x&6 == 6 && c&(1<<28) != 0
	z := y && x&0xe0 == 0xe0 && b7&(1<<16) != 0
	switch {
	case name == "popcnt" && c&(1<<23) != 0:
		activeKernel = sse2
	case name == "avx2" && y && b7&(1<<5) != 0:
		activeKernel = avx2
	case name == "avx-vnni" && y && a71&(1<<4) != 0:
		activeKernel = vex
	case name == "avx512f" && z:
		activeKernel = avx512
	case name == "vnni512" && z && c7&(1<<11) != 0:
		activeKernel = vnni512
	default:
		return fmt.Errorf("CPU/OS does not support kernel %s", name)
	}
	wideUpdate = name != "popcnt" && y && b7&(1<<5) != 0
	Kernel = name
	return nil
}
