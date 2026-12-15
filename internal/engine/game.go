package engine

import (
	"context"
	"math/rand"

	"slopaganda-chess/internal/chess"
)

type Opening struct {
	Board   chess.Board
	History []uint64
	Moves   []chess.Move // from startpos, for players that need the move history
}

// Generate starts via a uniformly random legal walk. Retry if the opening is
// already terminal; retain the walk's history for repetition adjudication.
func RandomOpening(r *rand.Rand, plies int) Opening {
	for {
		b := chess.Start()
		h := []uint64{b.Hash()}
		var played []chess.Move
		for i := 0; i < plies; i++ {
			m := b.Legal(nil)
			if len(m) == 0 || b.Draw(h) {
				break
			}
			move := m[r.Intn(len(m))]
			played = append(played, move)
			b, _ = b.Play(move)
			h = append(h, b.Hash())
		}
		if !b.Draw(h) && len(b.Legal(nil)) > 0 {
			return Opening{b, h, played}
		}
	}
}

type Outcome struct {
	White  int
	Capped bool
	Plies  int
} // White: -1/0/1

// Exploration counts both players' plies after the random opening.
// A zero window keeps exploration enabled throughout the game.
type Exploration struct {
	Probability float64
	Plies       int
}

func (x Exploration) At(ply int) float64 {
	if x.Plies > 0 && ply >= x.Plies {
		return 0
	}
	return x.Probability
}

// RecordMove observes the position before a move and the move actually played.
type RecordMove func(chess.Board, chess.Move)

// QuietSample skips forced evasions, captures (including en passant) and
// promotions. The move is a filter only, never a training target.
func QuietSample(b *chess.Board, m chess.Move) bool {
	return !tactical(b, m) && !b.InCheck(b.Side)
}

func Game(start Opening, white, black Engine, limits Limits, cap int, r *rand.Rand, explore Exploration, record RecordMove) Outcome {
	out, _ := PlayGame(start, cap, record, func(b chess.Board, h []uint64, moves []chess.Move) (chess.Move, error) {
		player := white
		if b.Side < 0 {
			player = black
		}
		return player.GameMove(b, h, moves, limits, r, explore.At(len(h)-len(start.History))), nil
	})
	return out
}

func (e Engine) GameMove(b chess.Board, h []uint64, moves []chess.Move, limits Limits, r *rand.Rand, explore float64) chess.Move {
	if explore > 0 && r.Float64() < explore {
		return moves[r.Intn(len(moves))]
	}
	return e.Search(context.Background(), b, h, limits, nil).Best
}

// PlayGame adjudicates locally. pick must return a legal move or an error;
// a player failure has no chess result.
func PlayGame(start Opening, cap int, record RecordMove, pick func(chess.Board, []uint64, []chess.Move) (chess.Move, error)) (Outcome, error) {
	b := start.Board
	h := append([]uint64(nil), start.History...)
	for ply := 0; ; ply++ {
		moves := b.Legal(nil)
		if len(moves) == 0 {
			v := 0
			if b.InCheck(b.Side) {
				v = -int(b.Side)
			}
			return Outcome{White: v, Plies: ply}, nil
		}
		if b.Draw(h) {
			return Outcome{Plies: ply}, nil
		}
		if ply >= cap {
			return Outcome{Capped: true, Plies: ply}, nil
		}
		m, err := pick(b, h, moves)
		if err != nil {
			return Outcome{}, err
		}
		if record != nil {
			record(b, m)
		}
		b, _ = b.Play(m)
		h = append(h, b.Hash())
	}
}
