package main

import (
	"errors"
	"reflect"
	"testing"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
)

func TestFrozenHoldout(t *testing.T) {
	player := engine.Engine{Net: nnue.New(42).Quantize()}
	other := nnue.New(7).Quantize()
	limits := engine.Limits{Depth: 1}
	run := func(nets []*nnue.Net, cap, threads int) holdoutStats {
		return evaluateHoldout(player, nets, limits, 12, 16, cap, threads, 319)
	}
	nets := []*nnue.Net{player.Net, other}
	if short := run(nets, 1, 3); short.capped != 12 || short.samples != 0 || short.loss[0] != 0 {
		t.Fatalf("used an unfinished game as a draw: %+v", short)
	}
	a := run(nets, 400, 1)
	b := run([]*nnue.Net{other, player.Net}, 400, 4)
	b.loss[0], b.loss[1] = b.loss[1], b.loss[0]
	if a.samples == 0 || a.loss[0] == a.loss[1] || !reflect.DeepEqual(a, b) {
		t.Fatalf("holdout changed with worker count or candidate order: %+v vs %+v", a, b)
	}
}

func TestPairSwapsPlayersWithBlackToMove(t *testing.T) {
	b := chess.Start()
	m, _ := b.Find("e2e4")
	b, _ = b.Play(m)
	o := engine.Opening{Board: b, History: []uint64{b.Hash()}}
	// Stop each game after Black moves once, so B searches first in game 1.
	var calls []int
	var players [2]engine.Engine
	for i := range players {
		players[i].DeviceEval = func(*chess.Board) (int, error) {
			calls = append(calls, i)
			return 0, nil
		}
	}
	pair := playPair(o, players, engine.Limits{Depth: 2, Nodes: 23}, 0, 1)
	if pair.err != nil || len(calls) == 0 || calls[0] != 1 || calls[len(calls)-1] != 0 {
		t.Fatal("wrong player order", calls, pair.err)
	}
	for i, st := range pair.stats {
		if !pair.games[i].Capped || st.moves != 1 || st.nodes != 23 || st.depth != 1 {
			t.Fatalf("wrong game or node accounting: %+v", pair)
		}
	}
	failure := errors.New("failed evaluation")
	players[1].DeviceEval = func(*chess.Board) (int, error) { return 0, failure }
	if got := playPair(o, players, engine.Limits{Depth: 1}, 0, 1); got.err != failure || got.stats[0].moves != 0 {
		t.Fatalf("search failure scored as a game: %+v", got)
	}
}
