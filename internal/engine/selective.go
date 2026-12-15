package engine

import (
	"fmt"
	"strings"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
)

// Each mode adds one heuristic to the preceding mode. The zero value retains
// the original fixed-depth policy, including for resumed training runs.
type SearchMode uint8

const (
	Exact SearchMode = iota
	QSearch
	LMR
	NMP
)

const ModeHelp = "search policy: exact, qsearch, lmr (qsearch + late move reductions), nmp (lmr + null move pruning)"

var modeNames = [...]string{"exact", "qsearch", "lmr", "nmp"}

func (m SearchMode) String() string { return modeNames[m] }

func (m *SearchMode) Set(name string) error {
	for i, value := range modeNames {
		if strings.EqualFold(name, value) {
			*m = SearchMode(i)
			return nil
		}
	}
	return fmt.Errorf("unknown search mode %q; %s", name, ModeHelp)
}

const qPlies = 4
const MateThreshold = Mate - MaxDepth

func (m SearchMode) extension() int {
	if m == Exact {
		return 0
	}
	return qPlies
}

func tactical(b *chess.Board, m chess.Move) bool {
	return b.Squares[m.To] != 0 || m.Promo != 0 ||
		int8(m.To) == b.EP && b.Squares[m.From] == chess.Pawn*b.Side
}

// leafSide is set only for fixed-depth searches of single-view networks.
func (s *search) advance(a nnue.Acc, kings [2]int, child *chess.Board, d chess.Delta, ply int) nnue.Acc {
	if s.DeviceEval != nil {
		return nil
	}
	dst := &s.accumulators[ply]
	if s.leafSide != 0 {
		s.Net.NextView(dst, a, kings, child, d, s.leafSide)
	} else {
		s.Net.Next(dst, a, kings, child, d)
	}
	return *dst
}

func (s *search) evaluate(b *chess.Board, a nnue.Acc) int {
	var value int
	if s.DeviceEval == nil {
		if s.leafSide != 0 {
			value = s.Net.Readout(a, nil)
		} else {
			value = s.Net.Eval(b, &a)
		}
	} else {
		leaf := *b
		var err error
		value, err = s.DeviceEval(&leaf)
		if err != nil {
			s.err, s.stopped = err, true
		}
	}
	return max(-MateThreshold+1, min(MateThreshold-1, value))
}

// The caller charged this node to the budget. Terminal rules precede stand
// pat, and in check all evasions (including quiet moves) must be searched.
func (s *search) quiesce(b chess.Board, a nnue.Acc, h []uint64, left, ply, alpha, beta int) int {
	var buf [256]chess.Move
	best := -Mate - 1
	var moves []chess.Move
	if left == 0 || ply == MaxDepth || !b.InCheck(b.Side) {
		// Usually stand pat cuts off. Prove this isn't stalemate without
		// constructing the full move list or evaluating a terminal board.
		if len(b.AppendFirstLegal(buf[:0])) == 0 {
			if b.InCheck(b.Side) {
				return -Mate + ply
			}
			return 0
		}
		if b.Draw(h) {
			return 0
		}
		best = s.evaluate(&b, a)
		if s.stopped || best >= beta || left == 0 || ply == MaxDepth {
			return best
		}
		alpha = max(alpha, best)
		moves = b.CapturesAndPromotions(buf[:0])
	} else {
		moves = b.Legal(buf[:0])
		if len(moves) == 0 {
			return -Mate + ply
		}
		if b.Draw(h) {
			return 0
		}
	}
	for _, m := range moves {
		if !s.enter() {
			return 0
		}
		child, d := b.Play(m)
		next := s.advance(a, b.Kings, &child, d, ply+1)
		v := -s.quiesce(child, next, append(h, child.Hash()), left-1, ply+1, -beta, -alpha)
		if s.stopped {
			return 0
		}
		best = max(best, v)
		if best >= beta {
			break
		}
		alpha = max(alpha, best)
	}
	return best
}

// Skip pawn-only endings, in which passing can be particularly misleading.
func canPass(b *chess.Board) bool {
	for _, piece := range b.Squares {
		if p := piece * b.Side; p > chess.Pawn && p < chess.King {
			return true
		}
	}
	return false
}

// A pass is synthetic. It cannot preserve EP, claim a real-game repetition,
// prove mate, or contribute bounds to the real tree. Pieces and king buckets
// do not change, so both perspectives are already available.
func (s *search) nullCut(b chess.Board, a nnue.Acc, h []uint64, depth, ply, beta int) bool {
	if s.inNull || b.Half+depth+qPlies >= 100 || beta <= -MateThreshold || beta >= MateThreshold ||
		!canPass(&b) || s.evaluate(&b, a) < beta || s.stopped {
		return false
	}
	b.Side = -b.Side
	b.EP = -1
	s.inNull = true
	v, _ := s.visit(b, a, append(h[len(h):], b.Hash()), depth-3-depth/6, ply+1, -beta, 1-beta)
	s.inNull = false
	return !s.stopped && -v >= beta
}
