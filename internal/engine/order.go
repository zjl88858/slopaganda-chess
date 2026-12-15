package engine

import "slopaganda-chess/internal/chess"

// Local to one search (one root branch for parallel search). Neither these
// priorities nor the result of an earlier iteration supply a position score.
type moveOrder struct {
	killers [MaxDepth][2]chess.Move
	history [12][64]int16
}

func (o *moveOrder) cutoff(b *chess.Board, ply, depth int, tried []chess.Move) {
	winner := tried[len(tried)-1]
	k := &o.killers[ply]
	if k[0] != winner {
		k[0], k[1] = winner, k[0]
	}
	// Reward a refutation, penalize earlier failed attempts. Decay old
	// evidence toward zero on each update so frequently tried moves saturate
	// smoothly instead of overflowing or dominating the rest of the search.
	bonus := min(2048, 32*depth*depth)
	for _, m := range tried {
		h := &o.history[chess.PieceIndex(b.Squares[m.From])][m.To]
		delta := -bonus
		if m == winner {
			delta = bonus
		}
		*h += int16(delta - int(*h)*bonus/16384)
	}
}

func (o *moveOrder) rank(b *chess.Board, ply int, moves []chess.Move, scores []int) {
	k := o.killers[ply]
	for i, m := range moves {
		p := b.Squares[m.From]
		score := int(o.history[chess.PieceIndex(p)][m.To])
		if m == k[0] {
			score += 1 << 17
		} else if m == k[1] {
			score += 1 << 16
		}
		if tactical(b, m) {
			score += 256
		}
		scores[i] = score
	}
}

// Only select moves that are actually visited before the cutoff.
func pickNext(moves []chess.Move, scores []int) {
	best := 0
	for i := 1; i < len(moves); i++ {
		if scores[i] > scores[best] {
			best = i
		}
	}
	moves[0], moves[best] = moves[best], moves[0]
	scores[0], scores[best] = scores[best], scores[0]
}
