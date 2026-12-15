package accelerator

import (
	"encoding/binary"
	"math"
	"strconv"

	"slopaganda-chess/internal/nnue"
)

// A minimal encoder for the ONNX protobuf fields this fixed graph uses.
type pb []byte

func (p *pb) integer(field int, v uint64) {
	*p = binary.AppendUvarint(*p, uint64(field<<3))
	*p = binary.AppendUvarint(*p, v)
}
func (p *pb) bytes(field int, data []byte) {
	*p = binary.AppendUvarint(*p, uint64(field<<3|2))
	*p = binary.AppendUvarint(*p, uint64(len(data)))
	*p = append(*p, data...)
}
func (p *pb) text(field int, s string) { p.bytes(field, []byte(s)) }
func value(name string, shape []int) pb {
	var dims, tensor, typ, v pb
	for _, d := range shape {
		var dim pb
		dim.integer(1, uint64(d))
		dims.bytes(1, dim)
	}
	tensor.integer(1, 1)
	tensor.bytes(2, dims)
	typ.bytes(1, tensor)
	v.text(1, name)
	v.bytes(2, typ)
	return v
}
func tensor(name string, shape []int, vals []float32) pb {
	var t pb
	for _, v := range shape {
		t.integer(1, uint64(v))
	}
	t.integer(2, 1)
	t.text(8, name)
	raw := make([]byte, 0, 4*len(vals))
	for _, v := range vals {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
	}
	t.bytes(9, raw)
	return t
}
func node(op, out string, inputs ...string) pb {
	var n pb
	for _, v := range inputs {
		n.text(1, v)
	}
	n.text(2, out)
	n.text(3, out)
	n.text(4, op)
	return n
}

// Full dense equivalent of the incremental CPU graph, or just the feature
// transform for NPUs that share the CPU's integer readout.
func ONNX(n *nnue.Net, featureOnly bool) []byte {
	I := n.InputSize()
	H := len(n.B)
	w := make([]float32, I*H)
	b := make([]float32, H)
	// All quantized first-layer weights (up to ±254) are exact in BF16 and
	// FP16. Dividing them by 127 before an NPU convolution loses that property.
	// Only the full Mini graph expects normalized features at its readout.
	firstScale := float32(1)
	if n.Mix == nil && !featureOnly {
		firstScale = 127
	}
	for j := range b {
		b[j] = float32(n.B[j]) / firstScale
		for i := 0; i < I; i++ {
			w[j*I+i] = float32(n.W[i*H+j]) / firstScale
		}
	}
	var g pb
	g.bytes(1, node("Conv", "pre", "board", "W", "B"))
	g.bytes(5, tensor("W", []int{H, I, 1, 1}, w))
	g.bytes(5, tensor("B", []int{H}, b[:]))
	if featureOnly {
		g.bytes(12, value("pre", []int{1, H, 1, 1}))
	} else {
		limit := float32(1)
		head := "hidden"
		scale := float32(64)
		if n.Mix != nil {
			limit = 127
			head = "mixed"
			scale = nnue.Denom
		}
		g.bytes(1, node("Clip", "hidden", "pre", "zero", "limit"))
		if n.Mix != nil {
			appendMix(&g, n)
		}
		if n.Dual() {
			// Split along the batch axis only after the shared trunk.
			split := node("Split", "us", "mixed")
			split.text(2, "them")
			g.bytes(1, split)
			head = "us"
		}
		output := "score"
		outBias := float32(n.Out) / nnue.Denom
		if n.Deep != nil || n.Stack != nil {
			// Keep both paths in integer units until after the residual add.
			output, scale, outBias = "base", 1, float32(n.Out)
		}
		g.bytes(1, node("Conv", output, head, "V", "outBias"))
		var v [nnue.Hidden]float32
		for i, q := range n.V {
			v[i] = float32(q) / scale
		}
		for _, t := range []pb{
			tensor("zero", nil, []float32{0}), tensor("limit", nil, []float32{limit}),
			tensor("V", []int{1, nnue.Hidden, 1, 1}, v[:]), tensor("outBias", []int{1}, []float32{outBias}),
		} {
			g.bytes(5, t)
		}
		if n.Deep != nil {
			appendDeep(&g, n)
		} else if n.Stack != nil {
			appendStack(&g, n, head)
		}
		g.bytes(12, value("score", []int{1, 1, 1, 1}))
	}
	g.text(2, "slopaganda-chess")
	batch := 1
	if !featureOnly && n.Dual() {
		batch = 2
	}
	g.bytes(11, value("board", []int{batch, I, 1, 1}))
	var m, ops pb
	ops.integer(2, 13)
	m.integer(1, 8)
	m.text(2, "slopaganda-chess")
	m.bytes(7, g)
	m.bytes(8, ops)
	return m
}

func appendDeep(g *pb, n *nnue.Net) {
	d := n.Deep
	width := len(d.W)
	weights := make([]float32, width*nnue.Hidden)
	bias := make([]float32, width)
	for i, row := range d.W {
		bias[i] = float32(d.B[i])
		for j, w := range row {
			weights[i*nnue.Hidden+j] = float32(w)
		}
	}
	g.bytes(5, tensor("deepW", []int{width, nnue.Hidden, 1, 1}, weights))
	g.bytes(5, tensor("deepB", []int{width}, bias))
	g.bytes(1, node("Conv", "deepPre", "mixed", "deepW", "deepB"))
	appendActivation(g, "deepPre", "deep")
	appendCorrection(g, "deep", d.V)
}

func appendStack(g *pb, n *nnue.Net, head string) {
	s := n.Stack
	if n.Dual() {
		names := []string{"us", "them"}
		if s.Inputs() == 3*nnue.Hidden {
			// floor((a*b+63.5)/127) is exact for integer activations and
			// avoids an FP32 rounding boundary at multiples of 127.
			g.bytes(5, tensor("productRound", nil, []float32{63.5}))
			g.bytes(5, tensor("inverse127", nil, []float32{1. / 127}))
			g.bytes(1, node("Mul", "product", "us", "them"))
			g.bytes(1, node("Add", "roundedProduct", "product", "productRound"))
			g.bytes(1, node("Mul", "scaledProduct", "roundedProduct", "inverse127"))
			g.bytes(1, node("Floor", "interaction", "scaledProduct"))
			names = append(names, "interaction")
		}
		head = "joint"
		concat := node("Concat", head, names...)
		var axis pb
		axis.text(1, "axis")
		axis.integer(3, 1)
		axis.integer(20, 2) // AttributeProto.INT
		concat.bytes(5, axis)
		g.bytes(1, concat)
	}
	for i, layer := range s.Layers {
		name := "h" + strconv.Itoa(i+1)
		w, b := make([]float32, len(layer.W)), make([]float32, len(layer.B))
		for j, v := range layer.W {
			w[j] = float32(v)
		}
		for j, v := range layer.B {
			b[j] = float32(v)
		}
		g.bytes(5, tensor(name+"W", []int{len(b), len(w) / len(b), 1, 1}, w))
		g.bytes(5, tensor(name+"B", []int{len(b)}, b))
		g.bytes(1, node("Conv", name+"Pre", head, name+"W", name+"B"))
		pre := name + "Pre"
		if i == 2 {
			g.bytes(5, tensor("skipScale", nil, []float32{64}))
			g.bytes(1, node("Mul", "skip", "h1", "skipScale"))
			g.bytes(1, node("Add", "residual", pre, "skip"))
			pre = "residual"
		}
		appendActivation(g, pre, name)
		head = name
	}
	appendCorrection(g, head, s.V)
}

func appendActivation(g *pb, pre, out string) {
	g.bytes(1, node("Clip", out+"Clip", pre, "zero", "denom"))
	g.bytes(1, node("Add", out+"Round", out+"Clip", "half"))
	g.bytes(1, node("Mul", out+"Scaled", out+"Round", "inverse64"))
	g.bytes(1, node("Floor", out, out+"Scaled"))
}

func appendCorrection(g *pb, head string, v []int32) {
	out := make([]float32, len(v))
	for i, w := range v {
		out[i] = float32(w)
	}
	for _, t := range []pb{
		tensor("deepV", []int{1, len(out), 1, 1}, out),
		tensor("roundBias", []int{1}, []float32{nnue.DeepScale / 2}),
		tensor("invDeep", nil, []float32{1. / nnue.DeepScale}),
		tensor("invDenom", nil, []float32{1. / nnue.Denom}),
	} {
		g.bytes(5, t)
	}
	g.bytes(1, node("Conv", "delta", head, "deepV", "roundBias"))
	g.bytes(1, node("Mul", "deltaScaled", "delta", "invDeep"))
	g.bytes(1, node("Floor", "correction", "deltaScaled"))
	g.bytes(1, node("Add", "raw", "base", "correction"))
	g.bytes(1, node("Mul", "score", "raw", "invDenom"))
}

func appendMix(g *pb, n *nnue.Net) {
	const H = nnue.Hidden
	conv := node("Conv", "mixPre", "hidden", "M", "C")
	var group pb
	group.text(1, "group")
	group.integer(3, uint64(len(n.B)/H))
	group.integer(20, 2) // AttributeProto.INT
	conv.bytes(5, group)
	g.bytes(1, conv)
	g.bytes(1, node("Clip", "bounded", "mixPre", "zero", "denom"))
	g.bytes(1, node("Add", "halfUp", "bounded", "half"))
	g.bytes(1, node("Mul", "scaled", "halfUp", "inverse64"))
	g.bytes(1, node("Floor", "mixed", "scaled"))
	weights := make([]float32, H*H)
	var bias [H]float32
	for j, row := range n.Mix.W {
		bias[j] = float32(n.Mix.B[j])
		for k, w := range row {
			weights[j*H+k] = float32(w)
		}
	}
	for _, t := range []pb{
		tensor("M", []int{H, H, 1, 1}, weights), tensor("C", []int{H}, bias[:]),
		tensor("denom", nil, []float32{nnue.Denom}), tensor("half", nil, []float32{32}), tensor("inverse64", nil, []float32{1. / 64}),
	} {
		g.bytes(5, t)
	}
}
