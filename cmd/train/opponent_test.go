package main

import (
	"bufio"
	"fmt"
	"math/rand"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
)

// The test executable also serves as a deterministic UCI process. Reject
// illegal histories; emit intentionally misleading scores before bestmove.
func TestMain(m *testing.M) {
	mode := os.Getenv("SLOP_TRAIN_UCI_FIXTURE")
	if mode == "" {
		os.Exit(m.Run())
	}
	var board chess.Board
	positive := false
	s := bufio.NewScanner(os.Stdin)
	for s.Scan() {
		f := strings.Fields(s.Text())
		switch f[0] {
		case "uci":
			fmt.Println("option name Fake Positive type check default false")
			fmt.Println("uciok")
		case "setoption":
			positive = s.Text() == "setoption name Fake Positive value true"
		case "isready":
			fmt.Println("readyok")
		case "position":
			board = chess.Start()
			if f[1] != "startpos" {
				os.Exit(2)
			}
			if len(f) > 2 {
				if f[2] != "moves" {
					os.Exit(2)
				}
				for _, text := range f[3:] {
					move, ok := board.Find(text)
					if !ok {
						os.Exit(2)
					}
					board, _ = board.Play(move)
				}
			}
		case "go":
			if s.Text() != "go depth 2" {
				os.Exit(2)
			}
			if positive {
				fmt.Println("info score mate 1 wdl 1000 0 0 pv a2a4")
			} else {
				fmt.Println("info score cp -30000 wdl 0 0 1000 pv a2a4")
			}
			switch mode {
			case "illegal":
				fmt.Println("bestmove 0000")
			case "hang":
				time.Sleep(time.Minute)
			case "mate":
				if _, ok := board.Find("d8h4"); !ok {
					os.Exit(2)
				}
				fmt.Println("bestmove d8h4")
			default:
				fmt.Println("bestmove", board.Legal(nil)[0], "ponder a2a4")
			}
		case "quit":
			return
		}
	}
}

func opponentSettings(t *testing.T, mode string) settings {
	t.Helper()
	t.Setenv("SLOP_TRAIN_UCI_FIXTURE", mode)
	path, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return settings{depth: 1, opening: 8, cap: 400, samples: 8, candidates: 1, explore: engine.Exploration{Probability: .2}, rate: .003,
		opponent: opponentConfig{path: path, depth: 2, every: 2, timeout: 10 * time.Second}}
}

func TestOpponentReceivesOpeningAndPlaysMate(t *testing.T) {
	cfg := opponentSettings(t, "mate")
	cfg.explore.Probability = 1
	b := chess.Start()
	start := engine.Opening{History: []uint64{b.Hash()}}
	for _, text := range []string{"f2f3", "e7e5", "g2g4"} {
		move, ok := b.Find(text)
		if !ok {
			t.Fatal(text)
		}
		b, _ = b.Play(move)
		start.Moves = append(start.Moves, move)
		start.History = append(start.History, b.Hash())
	}
	start.Board = b
	var recorded int
	out, err := playOpponent(start, engine.Engine{}, 1, rand.New(rand.NewSource(1)), cfg, func(before chess.Board, m chess.Move) {
		recorded++
		if before != b || m.String() != "d8h4" {
			t.Fatal("wrong board or played move for training")
		}
	})
	if recorded != 1 {
		t.Fatalf("expected one record, got %d", recorded)
	}
	if err != nil || out != (engine.Outcome{White: -1, Plies: 1}) {
		t.Fatalf("expected locally adjudicated Fool's Mate, got %+v: %v", out, err)
	}
}

func TestMixedTrainingIgnoresScoresAndResumes(t *testing.T) {
	cfg := opponentSettings(t, "first")
	run := func(m *nnue.Model, s *nnue.BatchState, games, workers int) {
		t.Helper()
		err := train(m, s, games, workers, cfg, func(res gameResult) {
			want := []int8{0, 1, 0, -1}[(m.Games-1)%4]
			if res.learnerSide != want {
				t.Fatalf("game %d: got learner color %d want %d", m.Games, res.learnerSide, want)
			}
			if res.learnerSide != 0 && !res.out.Capped && (res.count == 0 || res.local == nil) {
				t.Fatal("finished opponent game did not train")
			}
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	want := nnue.New(7)
	full := nnue.BatchState{Size: 4}
	run(want, &full, 6, 3)
	cfg.opponent.options = []string{"Fake Positive=true"}
	got := nnue.New(7)
	split := nnue.BatchState{Size: 4}
	run(got, &split, 3, 1)
	path := t.TempDir() + "/partial.nnue"
	if err := got.SaveTraining(path, split); err != nil {
		t.Fatal(err)
	}
	got, split, err := nnue.LoadTraining(path)
	if err != nil {
		t.Fatal(err)
	}
	run(got, &split, 3, 2)
	if got.Updates == 0 || !reflect.DeepEqual(got, want) || !reflect.DeepEqual(split, full) {
		t.Fatal("opponent scores, splitting or parallelism changed the checkpoint")
	}
}

func TestFailedOpponentIsNotATrainingResult(t *testing.T) {
	cfg := opponentSettings(t, "illegal")
	model := nnue.New(9)
	s := nnue.BatchState{Size: 4}
	count := 0
	err := train(model, &s, 4, 4, cfg, func(gameResult) { count++ })
	if err == nil || !strings.Contains(err.Error(), "illegal UCI bestmove") || model.Games != 1 || count != 1 {
		t.Fatalf("expected only the self-play prefix to be committed: %d %d %v", model.Games, count, err)
	}
	cfg = opponentSettings(t, "hang")
	p, err := startPeer(cfg.opponent)
	if err != nil {
		t.Fatal(err)
	}
	defer p.close()
	p.timeout = 100 * time.Millisecond
	if _, err := p.exchange("position startpos\ngo depth 2", "bestmove"); err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatal("missing move timeout", err)
	}
}
