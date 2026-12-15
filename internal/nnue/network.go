// Package nnue defines the trainable models and their quantized inference images.
package nnue

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"slices"
	"strings"

	"slopaganda-chess/internal/chess"
)

const Hidden = 64 // SIMD block and shared readout width
const Inputs = 12 * 64
const Denom = 127 * 64
const HeavyWidth = 2048
const KingBuckets = 4
const CompactWidth = HeavyWidth / KingBuckets

type Architecture string

const Mini Architecture = "Mini"
const Heavy Architecture = "Heavy"
const HeavyK4 Architecture = "HeavyK4"
const K4Compact Architecture = "K4Compact"
const K4Residual Architecture = "K4Residual"
const K4ResDeep16 Architecture = "K4ResDeep16"
const K4ResDeep32 Architecture = "K4ResDeep32"
const K4ResDeep64 Architecture = "K4ResDeep64"
const S1 Architecture = "S1"
const S2 Architecture = "S2"
const S3 Architecture = "S3"
const L1 Architecture = "L1"
const L2 Architecture = "L2"
const L3 Architecture = "L3"

func (a Architecture) DeepWidth() int {
	switch a {
	case K4ResDeep16:
		return 16
	case K4ResDeep32:
		return 32
	case K4ResDeep64:
		return 64
	}
	return 0
}

func (a Architecture) UsesKingBuckets() bool {
	return a == HeavyK4 || a == K4Compact || a == K4Residual || a.DeepWidth() != 0 || a.StackWidth() != 0
}

func Architectures() []Architecture {
	return []Architecture{Mini, Heavy, HeavyK4, K4Compact, K4Residual, K4ResDeep16, K4ResDeep32, K4ResDeep64, S1, S2, S3, L1, L2, L3}
}

func ParseArchitecture(s string) (Architecture, error) {
	for _, a := range Architectures() {
		if strings.EqualFold(s, string(a)) {
			return a, nil
		}
	}
	return "", fmt.Errorf("unknown architecture %q (expected one of %v)", s, Architectures())
}

// Each output has a local block of 64 inputs. Mini skips this layer.
type mixingLayer[W, B any] struct {
	W [Hidden][Hidden]W
	B [Hidden]B
}

type Model struct {
	arch           Architecture
	Seed           int64 // active self-play seed; also used to initialize weights on a new run
	Games, Updates uint64
	W, B           []float32 // feature-major, width = len(B)
	V              [Hidden]float32
	Out            float32
	Mix            *mixingLayer[float32, float32]
	residual       []float32 // one correction row per (king bucket, piece-square)
	channels       []int     // immutable map from a correction lane to a feature channel
	deep           []deepUnit
	stack          *stack[float32, float32]
}

func (m *Model) initBanks(width, perGroup int) {
	m.channels = make([]int, width/Hidden*perGroup)
	for k := range m.channels {
		m.channels[k] = k/perGroup*Hidden + k%perGroup
	}
	m.residual = make([]float32, KingBuckets*Inputs*len(m.channels))
}

func (m *Model) residualRow(i int) []float32 {
	return m.residual[i*len(m.channels) : (i+1)*len(m.channels)]
}

func empty(arch Architecture) *Model {
	m := &Model{arch: arch}
	width := Hidden
	rows := Inputs
	switch arch {
	case Mini:
	case Heavy, HeavyK4, K4Compact, K4Residual, K4ResDeep16, K4ResDeep32, K4ResDeep64, S1, S2, S3, L1, L2, L3:
		width = HeavyWidth
		m.Mix = new(mixingLayer[float32, float32])
		if arch == K4Compact || arch.StackWidth() == 32 {
			width = CompactWidth
		}
		if arch.StackWidth() != 0 {
			m.initStack(arch)
		} else if arch == K4Residual || arch.DeepWidth() != 0 {
			m.initBanks(width, 2)
			if arch.DeepWidth() != 0 {
				m.deep = make([]deepUnit, arch.DeepWidth())
			}
		} else if arch.UsesKingBuckets() {
			rows *= KingBuckets
		}
	default:
		panic(fmt.Sprintf("invalid NNUE architecture %q", arch))
	}
	m.W = make([]float32, rows*width)
	m.B = make([]float32, width)
	return m
}
func (m *Model) Architecture() Architecture {
	return m.arch
}
func (m *Model) Parameters() int {
	count := len(m.W) + len(m.B) + len(m.V) + 1 + len(m.residual)
	if m.Mix != nil {
		count += Hidden * (Hidden + 1)
	}
	if m.stack != nil {
		for i := range m.stack.Layers {
			count += len(m.stack.Layers[i].W) + len(m.stack.Layers[i].B)
		}
		count += len(m.stack.V)
	}
	return count + len(m.deep)*(Hidden+2)
}
func New(seed int64) *Model { return NewModel(Mini, seed) }
func NewModel(arch Architecture, seed int64) *Model {
	r := rand.New(rand.NewSource(seed))
	m := empty(arch)
	m.Seed = seed
	// Equal seeds give Heavy and HeavyK4 identical initial evaluations.
	// Specialization starts with the first update to a bucket's own rows.
	block := Inputs * len(m.B)
	for i := range m.W[:block] {
		m.W[i] = float32(r.NormFloat64() * .055)
	}
	for i := block; i < len(m.W); i += block {
		copy(m.W[i:i+block], m.W[:block])
	}
	for j := range m.B {
		m.B[j] = .2
	}
	if m.Mix != nil {
		for j := range m.Mix.B {
			m.Mix.B[j] = .2
			for k := range m.Mix.W[j] {
				m.Mix.W[j][k] = float32(r.NormFloat64() * .125)
			}
		}
	}
	for j := range m.V {
		m.V[j] = float32(r.NormFloat64() * .12)
	}
	m.initDeep()
	if m.stack != nil {
		initializeStack(m.stack, seed)
	}
	return m
}
func (m *Model) Clone() *Model {
	c := *m
	c.W = slices.Clone(m.W)
	c.B = slices.Clone(m.B)
	c.residual = slices.Clone(m.residual)
	c.deep = slices.Clone(m.deep)
	if m.stack != nil {
		c.stack = m.stack.clone()
	}
	if m.Mix != nil {
		mix := *m.Mix
		c.Mix = &mix
	}
	return &c
}

type Net struct {
	bucketed bool
	W, B     []int16
	V        [Hidden]int8
	Out      int32
	Mix      *mixingLayer[int8, int32]
	Deep     *deepLayer
	Stack    *quantizedStack
}

func q(x float32, scale, limit int) int {
	return max(-limit, min(limit, int(math.Round(float64(x)*float64(scale)))))
}

func (m *Model) quantizedRows() []int16 {
	size := len(m.W)
	if m.residual != nil {
		size *= KingBuckets
	}
	rows := make([]int16, size)
	for i, w := range m.W {
		rows[i] = int16(q(w, 127, 127))
	}
	if m.residual == nil {
		return rows
	}
	// Copy the shared table first, then fold each bank's corrections into
	// its selected channels. Round the sum once, not each term separately.
	for offset := len(m.W); offset < size; offset += len(m.W) {
		copy(rows[offset:], rows[:len(m.W)])
	}
	width := len(m.B)
	for i := 0; i < KingBuckets*Inputs; i++ {
		base := i % Inputs * width
		for k, delta := range m.residualRow(i) {
			j := m.channels[k]
			rows[i*width+j] = int16(q(m.W[base+j]+delta, 127, 254))
		}
	}
	return rows
}

func (m *Model) Quantize() *Net {
	n := &Net{bucketed: m.arch.UsesKingBuckets(), W: m.quantizedRows(), B: make([]int16, len(m.B)), Out: int32(q(m.Out, Denom, 8*Denom))}
	for j, b := range m.B {
		n.B[j] = int16(q(b, 127, 127))
	}
	for j, v := range m.V {
		n.V[j] = int8(q(v, 64, 127))
	}
	if m.Mix != nil {
		n.Mix = new(mixingLayer[int8, int32])
		for j, b := range m.Mix.B {
			n.Mix.B[j] = int32(q(b, Denom, Denom))
			for k, w := range m.Mix.W[j] {
				n.Mix.W[j][k] = int8(q(w, 64, 127))
			}
		}
	}
	n.Deep = quantizeDeep(m.deep)
	if m.stack != nil {
		n.Stack = quantizeStack(m.stack)
	}
	return n
}

// QuantizeWithoutResidual evaluates the very same trained checkpoint with
// its king corrections masked. The value receiver keeps the master intact.
func (m Model) QuantizeWithoutResidual() (*Net, error) {
	if m.residual == nil {
		return nil, fmt.Errorf("%s has no king-bucket corrections", m.arch)
	}
	m.arch = Heavy
	m.residual = nil
	return m.Quantize(), nil
}

func Feature(p int8, s int, side int8) int {
	if side < 0 {
		s ^= 56
		p = -p
	}
	return chess.PieceIndex(p)*64 + s
}

// Start and Next store two contiguous perspectives; View selects just one.
type Acc []int16

// KingBucket uses absolute files and ranks relative to the perspective.
// 0/1: a-d/e-h, home two ranks; 2/3: a-d/e-h, beyond those ranks.
func KingBucket(square int, side int8) int {
	if side < 0 {
		square ^= 56
	}
	wing := (square % 8) / 4
	if square >= 16 {
		return wing + 2
	}
	return wing
}

func (n *Net) InputSize() int { return len(n.W) / len(n.B) }

func (n *Net) inputOffset(king int, side int8) int {
	if n.bucketed {
		return KingBucket(king, side) * Inputs
	}
	return 0
}

// InputOffset selects a block of 768 piece-square rows for one perspective.
func (n *Net) InputOffset(b *chess.Board, side int8) int {
	return n.inputOffset(b.Kings[chess.Color(side)], side)
}

func (n *Net) change(dst Acc, feature int, sign int16) {
	i := feature * len(dst)
	w := n.W[i : i+len(dst)]
	if wideUpdate && len(dst)%Hidden == 0 {
		updateAVX2(&dst[0], &w[0], len(dst), sign)
	} else {
		for j := range w {
			dst[j] += sign * w[j]
		}
	}
}

func (n *Net) refresh(dst Acc, b *chess.Board, side int8, offset int) {
	copy(dst, n.B)
	for occ := b.Occ; occ != 0; occ &= occ - 1 {
		s := bits.TrailingZeros64(occ)
		n.change(dst, offset+Feature(b.Squares[s], s, side), 1)
	}
}
func (n *Net) Start(b chess.Board) Acc {
	width := len(n.B)
	a := make(Acc, 2*width)
	for c, side := range [2]int8{1, -1} {
		n.refresh(a[c*width:(c+1)*width], &b, side, n.InputOffset(&b, side))
	}
	return a
}

func (n *Net) View(a Acc, side int8) Acc {
	start := chess.Color(side) * len(n.B)
	return a[start : start+len(n.B)]
}

func (n *Net) Next(dst *Acc, parent Acc, oldKings [2]int, child *chess.Board, d chess.Delta) {
	if len(*dst) != len(parent) {
		*dst = make(Acc, len(parent))
	}
	for _, side := range [2]int8{1, -1} {
		view := n.View(*dst, side)
		n.NextView(&view, n.View(parent, side), oldKings, child, d, side)
	}
}

// NextView updates only the perspective requested by the caller. Parent is
// a single view of that same side, even when it is not that side's turn.
func (n *Net) NextView(dst *Acc, parent Acc, oldKings [2]int, child *chess.Board, d chess.Delta, side int8) {
	if len(*dst) != len(n.B) {
		*dst = make(Acc, len(n.B))
	}
	a := *dst
	i := chess.Color(side)
	offset := n.inputOffset(child.Kings[i], side)
	if n.bucketed && child.Kings[i] != oldKings[i] && offset != n.inputOffset(oldKings[i], side) {
		n.refresh(a, child, side, offset)
		return
	}
	if wideUpdate && d.N == 2 && len(a)%Hidden == 0 && len(parent) == len(a) {
		// Play records origin then destination, except for EP and castling
		// which take the generic path below.
		from, to := d.Changes[0], d.Changes[1]
		row := func(p int8, sq uint8) *int16 {
			start := (offset + Feature(p, int(sq), side)) * len(a)
			return &n.W[start : start+len(a)][0]
		}
		var captured *int16
		if to.Before != 0 {
			captured = row(to.Before, to.Sq)
		}
		moveAVX2(&a[0], &parent[0], row(from.Before, from.Sq), row(to.After, to.Sq), captured, len(a))
		return
	}
	copy(a, parent)
	for _, c := range d.Changes[:d.N] {
		if c.Before != 0 {
			n.change(a, offset+Feature(c.Before, int(c.Sq), side), -1)
		}
		if c.After != 0 {
			n.change(a, offset+Feature(c.After, int(c.Sq), side), 1)
		}
	}
}
func activation(pre []int16) (h [Hidden]uint8) {
	if wideUpdate {
		activateAVX2(&h, (*[Hidden]int16)(pre))
		return h
	}
	for i, x := range pre[:Hidden] {
		h[i] = uint8(max(0, min(127, x)))
	}
	return h
}
func (n *Net) readoutUnits(pre []int16) (out [Hidden]uint8) {
	if n.Mix == nil {
		return activation(pre)
	}
	if activeKernel == vnni512 && wideUpdate && len(n.B) == HeavyWidth {
		mixVNNI512(&out, (*[HeavyWidth]int16)(pre), &n.Mix.W, &n.Mix.B)
		return out
	}
	groups := len(n.B) / Hidden
	groupOutputs := Hidden / groups
	for group := 0; group < groups; group++ {
		h := activation(pre[group*Hidden:])
		for j := group * groupOutputs; j < (group+1)*groupOutputs; j++ {
			sum := n.Mix.B[j] + dot(&h, &n.Mix.W[j])
			out[j] = uint8((max(0, min(Denom, sum)) + 32) / 64)
		}
	}
	return out
}

func (n *Net) Dual() bool { return n.Stack != nil && n.Stack.Inputs() > Hidden }

func (n *Net) correctedBias(h *[Hidden]uint8, opponent []int16) int32 {
	if n.Deep != nil {
		return n.Out + n.Deep.correction(h)
	}
	if n.Stack != nil {
		var other [Hidden]uint8
		if n.Dual() {
			other = n.readoutUnits(opponent)
		}
		return n.Out + n.Stack.correction(h, &other)
	}
	return n.Out
}

func (n *Net) rawScore(pre, opponent []int16) int32 {
	h := n.readoutUnits(pre)
	return n.correctedBias(&h, opponent) + dot(&h, &n.V)
}

// Readout takes the moving side first. Single-view networks ignore opponent.
func (n *Net) Readout(pre, opponent []int16) int {
	return int(n.rawScore(pre, opponent)) * 400 / Denom
}
func (n *Net) Eval(b *chess.Board, a *Acc) int {
	return n.Readout(n.View(*a, b.Side), n.View(*a, -b.Side))
}

func (n *Net) Disagreement(b chess.Board, masks [4]uint64) float64 {
	a := n.Start(b)
	h := n.readoutUnits(a[chess.Color(b.Side)*len(n.B):])
	var contributions [Hidden]int32
	total := int32(0)
	for j, x := range h {
		contributions[j] = int32(x) * int32(n.V[j])
		total += contributions[j]
	}
	// Keep the same 64-way split for every width. Both predictors see the
	// common nonlinear correction, just as they share the output bias.
	bias := n.correctedBias(&h, n.View(a, -b.Side))
	predict := func(sum int32) float64 { return 1 / (1 + math.Exp(-float64(bias+2*sum)/Denom)) }
	var gap float64
	for _, mask := range masks {
		var left int32
		for mask != 0 {
			left += contributions[bits.TrailingZeros64(mask)]
			mask &= mask - 1
		}
		gap += math.Abs(predict(left) - predict(total-left))
	}
	return gap / float64(len(masks))
}
