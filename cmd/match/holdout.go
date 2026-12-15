package main

import (
	"math/rand"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
	"slopaganda-chess/internal/parallel"
)

type holdoutStats struct {
	samples, capped int
	loss            []float64
}

// The same frozen player generates both sides of every game. Candidates
// only read completed trajectories and cannot influence the test positions.
func evaluateHoldout(player engine.Engine, nets []*nnue.Net, limits engine.Limits, games, opening, cap, threads int, seed int64) holdoutStats {
	results := make([]holdoutStats, games)
	parallel.For(games, threads, func(i int) {
		r := rand.New(rand.NewSource(seed + int64(i)*-7046029254386353131))
		start := engine.RandomOpening(r, opening)
		var trajectory []chess.Board
		out := engine.Game(start, player, player, limits, cap, r, engine.Exploration{}, func(b chess.Board, _ chess.Move) {
			trajectory = append(trajectory, b)
		})
		s := &results[i]
		if out.Capped {
			s.capped = 1
			return
		}
		s.samples = len(trajectory)
		s.loss = make([]float64, len(nets))
		for _, b := range trajectory {
			target := float32(1+out.White*int(b.Side)) / 2
			for j, net := range nets {
				s.loss[j] += net.Loss(&b, target)
			}
		}
	})
	total := holdoutStats{loss: make([]float64, len(nets))}
	for _, s := range results {
		total.samples += s.samples
		total.capped += s.capped
		for j, loss := range s.loss {
			total.loss[j] += loss
		}
	}
	return total
}
