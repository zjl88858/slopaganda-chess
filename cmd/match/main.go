package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
	"slopaganda-chess/internal/parallel"
)

func elo(p float64) float64 { return 400 * math.Log10(p/(1-p)) }

type stats struct {
	moves, depth int
	nodes        uint64
	elapsed      time.Duration
}

type pairResult struct {
	games [2]engine.Outcome
	stats [2]stats // by engine, independent of color and side to move after the opening
	err   error
}

func playPair(start engine.Opening, players [2]engine.Engine, limits engine.Limits, moveTime time.Duration, cap int) (pair pairResult) {
	for white := range players {
		pair.games[white], pair.err = engine.PlayGame(start, cap, nil, func(b chess.Board, h []uint64, _ []chess.Move) (chess.Move, error) {
			i := white ^ chess.Color(b.Side)
			ctx := context.Background()
			if moveTime > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, moveTime)
				defer cancel()
			}
			r := players[i].Search(ctx, b, h, limits, nil)
			st := &pair.stats[i]
			st.moves++
			st.depth += r.Depth
			st.nodes += r.Nodes
			st.elapsed += r.Elapsed
			return r.Best, r.Err
		})
		if pair.err != nil {
			break
		}
	}
	return pair
}

func main() {
	a := flag.String("a", "", "candidate checkpoint")
	b := flag.String("b", "", "reference checkpoint")
	holdout := flag.Int("holdout", 0, "play N independent self-play games with -a and measure frozen WDL loss for -a and all positional checkpoint paths")
	ablate := flag.Bool("ablate-residual", false, "disable only king-bucket corrections in the same K4Residual, K4ResDeep, S or L checkpoint as B (instead of -b)")
	pairs := flag.Int("pairs", 20, "number of color-reversed pairs")
	seed := flag.Int64("seed", 123, "opening seed")
	depth := flag.Int("depth", 2, "maximum depth (default with -nodes or -movetime: engine maximum)")
	nodes := flag.Uint64("nodes", 0, "node budget per move, including tactical extensions")
	moveTime := flag.Duration("movetime", 0, "time budget per move for both players, e.g. 10ms (not deterministic)")
	var A, B engine.Engine
	flag.Var(&A.Mode, "search-a", engine.ModeHelp)
	flag.Var(&B.Mode, "search-b", engine.ModeHelp)
	opening := flag.Int("opening", 16, "random opening plies per pair")
	cap := flag.Int("cap", 400, "maximum plies per game; capped games score 1/2")
	threads := flag.Int("threads", 1, "maximum concurrent opening pairs")
	flag.Parse()
	log.SetFlags(0)
	depthSet := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "depth" {
			depthSet = true
		}
	})
	if *moveTime < 0 || *moveTime != 0 && *nodes != 0 {
		log.Fatal("use one of -nodes or a positive -movetime")
	}
	if (*nodes > 0 || *moveTime > 0) && !depthSet {
		*depth = engine.MaxDepth
	}
	if *holdout != 0 {
		if *holdout < 1 || *a == "" || *b != "" || *ablate || *moveTime != 0 {
			log.Fatal("use -holdout N -a frozen.nnue with a fixed depth or node budget, followed by checkpoints to evaluate")
		}
	} else if *a == "" || (*b != "") == *ablate || flag.NArg() != 0 {
		log.Fatal("specify -a and exactly one of -b or -ablate-residual")
	}
	if *pairs < 1 || *depth < 1 || *depth > engine.MaxDepth || *opening < 0 || *opening > 512 || *cap < 1 || *threads < 1 || *threads > parallel.MaxThreads {
		log.Fatal("invalid match limits")
	}
	if err := nnue.Select(nnue.Kernel); err != nil {
		log.Fatal(err)
	}
	load := func(p string) *nnue.Model {
		m, err := nnue.Load(p)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("checkpoint %s network=%s games=%d\n", p, m.Architecture(), m.Games)
		return m
	}
	candidate := load(*a)
	A.Net = candidate.Quantize()
	limits := engine.Limits{Depth: *depth, Nodes: *nodes}
	if *holdout > 0 {
		paths := append([]string{*a}, flag.Args()...)
		nets := []*nnue.Net{A.Net}
		for _, path := range paths[1:] {
			nets = append(nets, load(path).Quantize())
		}
		// Hold the learned backbone fixed to distinguish the immediate effect
		// of the new readout from changes to the self-play trajectory.
		for i, net := range nets {
			if net.Deep != nil || net.Stack != nil {
				masked := *net
				masked.Deep, masked.Stack = nil, nil
				nets = append(nets, &masked)
				paths = append(paths, paths[i]+" (deep correction off)")
			}
		}
		s := evaluateHoldout(A, nets, limits, *holdout, *opening, *cap, *threads, *seed)
		fmt.Printf("holdout: games=%d capped=%d samples=%d seed=%d opening=%d search=%s depth=%d nodes=%d\n",
			*holdout, s.capped, s.samples, *seed, *opening, A.Mode, *depth, *nodes)
		if s.samples == 0 {
			log.Fatal("no finished holdout games")
		}
		for i, sum := range s.loss {
			fmt.Printf("holdout-loss=%.8f checkpoint=%s\n", sum/float64(s.samples), paths[i])
		}
		return
	}
	if *ablate {
		net, err := candidate.QuantizeWithoutResidual()
		if err != nil {
			log.Fatal(err)
		}
		B.Net = net
		fmt.Println("B: same checkpoint, king-bucket corrections disabled")
		var changed [nnue.KingBuckets]int
		for bank := range changed {
			full := A.Net.W[bank*len(net.W):]
			for i, shared := range net.W {
				if full[i] != shared {
					changed[bank]++
				}
			}
		}
		fmt.Printf("feature weights changed by corrections after quantization, by king bucket: %v\n", changed)
	} else if *a == *b {
		B.Net = A.Net
		fmt.Println("B: same checkpoint as A")
	} else {
		B.Net = load(*b).Quantize()
	}
	fmt.Printf("search A=%s B=%s depth=%d nodes/move=%d movetime=%s\n", A.Mode, B.Mode, *depth, *nodes, *moveTime)
	var total [2]stats
	r := rand.New(rand.NewSource(*seed))
	w, d, l, capped := 0, 0, 0, 0
	for done := 0; done < *pairs; {
		count := min(*threads, *pairs-done)
		openings := make([]engine.Opening, count)
		for i := range openings {
			openings[i] = engine.RandomOpening(r, *opening)
		}
		results := make([]pairResult, count)
		parallel.For(count, *threads, func(i int) {
			results[i] = playPair(openings[i], [2]engine.Engine{A, B}, limits, *moveTime, *cap)
		})
		for _, pair := range results {
			if pair.err != nil {
				log.Fatal(pair.err)
			}
			for i, st := range pair.stats {
				total[i].moves += st.moves
				total[i].depth += st.depth
				total[i].nodes += st.nodes
				total[i].elapsed += st.elapsed
			}
			for color, result := range pair.games {
				if result.Capped {
					capped++
				}
				score := result.White
				if color == 1 {
					score = -score
				}
				switch score {
				case 1:
					w++
				case -1:
					l++
				default:
					d++
				}
			}
			done++
			fmt.Printf("pair %d/%d A W/D/L=%d/%d/%d capped=%d\n", done, *pairs, w, d, l, capped)
		}
	}
	for i, st := range total {
		n := float64(max(1, st.moves))
		fmt.Printf("%c: moves=%d depth/move=%.2f nodes/move=%.1f ms/move=%.3f\n", 'A'+i, st.moves, float64(st.depth)/n, float64(st.nodes)/n, st.elapsed.Seconds()*1000/n)
	}
	p := (float64(w) + float64(d)/2) / float64(w+d+l)
	// Independent observations are opening pairs, not individual games.
	// Hoeffding's bound remains well-defined for zero variance and all wins.
	radius := math.Sqrt(math.Log(40) / (2 * float64(*pairs)))
	fmt.Printf("A vs B: score=%.3f deltaElo=%+.1f conservative 95%% CI=[%+.1f,%+.1f] pairs=%d seed=%d\n", p, elo(p), elo(max(0, p-radius)), elo(min(1, p+radius)), *pairs, *seed)
}
