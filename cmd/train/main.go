package main

import (
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
	"slopaganda-chess/internal/nnue"
	"slopaganda-chess/internal/parallel"
)

type settings struct {
	depth, opening, cap, samples, candidates int
	explore                                  engine.Exploration
	quietOnly                                bool
	rate                                     float32
	stackRates                               nnue.StackRates
	layerStats                               bool
	mode                                     engine.SearchMode
	nodes                                    uint64
	opponent                                 opponentConfig
}

func (c settings) limits() engine.Limits {
	return engine.Limits{Depth: c.depth, Nodes: c.nodes}
}

type gameResult struct {
	out                 engine.Outcome
	local               *nnue.Model
	count               int
	loss, policyLoss    float64
	firstGap, chosenGap float64
	openingPlies        int
	mateOpening         []chess.Move // retained only for a first-move checkmate
	mateMove            chess.Move
	bucketSamples       [nnue.KingBuckets]int
	stackStats          nnue.StackStats
	learnerSide         int8 // nonzero for games against a UCI opponent
	err                 error
}

// Aggregate by sample, not by game: short games and quiet filtering can
// leave very different numbers of usable positions in each trajectory.
type intervalStats struct {
	games, draws, capped int
	onePlyMates          int
	samples              uint64
	loss, policyLoss     float64
	stackStats           nnue.StackStats
}

func (s *intervalStats) add(res gameResult) {
	s.games++
	if res.out.Capped {
		s.capped++
		return
	}
	if res.out.White == 0 {
		s.draws++
	} else if res.out.Plies == 1 {
		s.onePlyMates++
	}
	s.samples += uint64(res.count)
	s.loss += res.loss
	s.policyLoss += res.policyLoss
	s.stackStats.Add(res.stackStats)
}

func (s intervalStats) reportLayers(before, after [4][]int16) {
	for i, weights := range after {
		changed, nonzero := 0, 0
		for j, w := range weights {
			if w != before[i][j] {
				changed++
			}
			if w != 0 {
				nonzero++
			}
		}
		name := []string{"H1", "H2", "H3", "V"}[i]
		fmt.Printf("layer=%s quantized-changed=%d/%d nonzero=%d", name, changed, len(weights), nonzero)
		if n := float64(s.stackStats.Units); i < 3 && n > 0 {
			fmt.Printf(" clipped=%.2f%% grad-rms=%.6g", 100*float64(s.stackStats.Clipped[i])/n, math.Sqrt(s.stackStats.GradSq[i]/n))
		}
		fmt.Println()
	}
}

func (s intervalStats) report() {
	fmt.Printf("interval: games=%d draws=%d capped=%d samples=%d", s.games, s.draws, s.capped, s.samples)
	if s.samples > 0 {
		n := float64(s.samples)
		fmt.Printf(" loss=%.5f policy-loss=%.5f", s.loss/n, s.policyLoss/n)
	}
	fmt.Printf(" one-ply-mates=%d\n", s.onePlyMates)
}

// All candidates have the same opening length and see the same four pairs
// of complementary subnetworks. The experiment has a separate RNG so it
// doesn't consume the exploration or SGD sample-order stream.
func chooseOpening(r *rand.Rand, seed int64, n *nnue.Net, cfg settings) (engine.Opening, float64, float64) {
	plies := r.Intn(cfg.opening + 1)
	best := engine.RandomOpening(r, plies)
	if cfg.candidates == 1 {
		return best, 0, 0
	}
	experiment := rand.New(rand.NewSource(seed ^ 0x49b012e1))
	var masks [4]uint64
	for i := range masks {
		for _, j := range experiment.Perm(nnue.Hidden)[:nnue.Hidden/2] {
			masks[i] |= 1 << j
		}
	}
	first := n.Disagreement(best.Board, masks)
	if plies == 0 {
		return best, first, first
	}
	gap := first
	for i := 1; i < cfg.candidates; i++ {
		next := engine.RandomOpening(experiment, plies)
		if d := n.Disagreement(next.Board, masks); d > gap {
			best, gap = next, d
		}
	}
	return best, first, gap
}

func play(base *nnue.Model, n *nnue.Net, number uint64, cfg settings) gameResult {
	seed := base.Seed + int64(number)*-7046029254386353131
	r := rand.New(rand.NewSource(seed))
	start, first, gap := chooseOpening(r, seed, n, cfg)
	player := engine.Engine{Net: n, Mode: cfg.mode}
	var trajectory []chess.Board
	var last chess.Move
	record := func(b chess.Board, move chess.Move) {
		last = move
		if !cfg.quietOnly || engine.QuietSample(&b, move) {
			trajectory = append(trajectory, b)
		}
	}
	res := gameResult{learnerSide: cfg.opponent.learnerSide(number), firstGap: first, chosenGap: gap, openingPlies: len(start.Moves)}
	if res.learnerSide != 0 {
		res.out, res.err = playOpponent(start, player, res.learnerSide, r, cfg, record)
	} else {
		res.out = engine.Game(start, player, player, cfg.limits(), cfg.cap, r, cfg.explore, record)
	}
	// PlayGame counts only moves after the opening. A decisive one-ply
	// result is checkmate, even when the move was filtered out of training.
	if res.out.Plies == 1 && res.out.White != 0 {
		res.mateOpening, res.mateMove = start.Moves, last
	}
	if res.err != nil || res.out.Capped || len(trajectory) == 0 {
		return res
	}
	r.Shuffle(len(trajectory), func(i, j int) { trajectory[i], trajectory[j] = trajectory[j], trajectory[i] })
	res.count = min(len(trajectory), cfg.samples)
	local := base.Clone()
	var stats *nnue.StackStats
	if cfg.layerStats {
		stats = &res.stackStats
	}
	for _, b := range trajectory[:res.count] {
		target := float32(1+res.out.White*int(b.Side)) / 2
		res.policyLoss += n.Loss(&b, target)
		res.loss += local.LearnWithRates(b, target, cfg.rate, cfg.stackRates, stats)
		if base.Architecture().UsesKingBuckets() {
			res.bucketSamples[nnue.KingBucket(b.Kings[chess.Color(b.Side)], b.Side)]++
		}
	}
	res.local = local
	return res
}

// Produce only the requested games. A partial batch's original weights go
// into the checkpoint, so neither save cadence nor stop/resume changes play.
func train(m *nnue.Model, state *nnue.BatchState, games, threads int, cfg settings, committed func(gameResult)) error {
	for games > 0 {
		base := state.Base
		if base == nil {
			base = m.Clone()
		}
		n := base.Quantize()
		remaining := state.Size - int(m.Games-base.Games)
		batchGames := min(games, remaining)
		// A large policy batch need not retain a Heavy model for every game.
		// Commit waves of at most one private model per worker, in game order.
		for offset := 0; offset < batchGames; {
			count := min(threads, batchGames-offset)
			results := make([]gameResult, count)
			first := m.Games + 1
			parallel.For(count, threads, func(i int) { results[i] = play(base, n, first+uint64(i), cfg) })
			for i, res := range results {
				if res.err != nil {
					return fmt.Errorf("game %d vs %s: %w", m.Games+1, cfg.opponent.path, res.err)
				}
				if res.local != nil {
					if state.Size == 1 {
						*m = *res.local
					} else {
						m.MergeLocal(base, res.local, state.Size)
					}
				}
				m.Games++
				state.Base = base
				if m.Games-base.Games == uint64(state.Size) {
					state.Base = nil
				}
				committed(res)
				results[i].local = nil
			}
			offset += count
		}
		games -= batchGames
	}
	return nil
}

func main() {
	resume := flag.String("resume", "", "continue from a checkpoint (keep its self-play seed unless -seed is given)")
	architecture := flag.String("arch", "", fmt.Sprintf("%v (default: Mini or resumed architecture; fork K4Residual into K4ResDeep or L1/L2/L3 at a batch boundary)", nnue.Architectures()))
	dir := flag.String("out", "checkpoints", "checkpoint directory")
	games := flag.Int("games", 100, "additional self-play games (0 writes the initial network)")
	every := flag.Int("every", 10, "save every N games, and after the last game (default 10000 except Mini)")
	seed := flag.Int64("seed", 1, "seed for initial weights and self-play; with -resume, change only future self-play and sampling")
	depth := flag.Int("depth", 1, "maximum search depth (default with -nodes: engine maximum)")
	nodes := flag.Uint64("nodes", 0, "node budget per searched move, excluding external UCI opponents (0: fixed depth)")
	var mode engine.SearchMode
	flag.Var(&mode, "search", engine.ModeHelp)
	opening := flag.Int("opening", 32, "maximum plies of random legal opening")
	cap := flag.Int("cap", 400, "maximum self-play plies; discard unfinished trajectories")
	var explore engine.Exploration
	flag.Float64Var(&explore.Probability, "explore", .2, "probability of playing a uniformly random legal move")
	flag.IntVar(&explore.Plies, "explore-plies", 0, "limit random exploration to the first N plies after the opening (0: all game)")
	rate := flag.Float64("lr", .003, "SGD learning rate")
	extraRate := flag.Float64("lr-extra", 0, "S/L: learning rate for new king lanes (default: -lr)")
	hiddenRate := flag.Float64("lr-hidden", 0, "S/L: learning rate for H1/H2/H3 (default: -lr)")
	readoutRate := flag.Float64("lr-readout", 0, "S/L: learning rate for correction output (default: -lr)")
	layerStats := flag.Bool("layer-stats", false, "S/L: log clipped activations, gradient RMS and quantized weight changes at each save")
	samples := flag.Int("samples", 64, "maximum unique training positions per finished game")
	quietOnly := flag.Bool("quiet-only", false, "skip training positions in check or followed by a capture or promotion")
	threads := flag.Int("threads", 1, "maximum parallel self-play and local-SGD workers")
	batch := flag.Int("batch-size", 0, "games per frozen policy (0: resume saved batch size, otherwise use threads)")
	candidates := flag.Int("opening-candidates", 1, "select among N random openings by subnetwork disagreement (1 disables)")
	var opponent opponentConfig
	flag.StringVar(&opponent.path, "opponent", "", "UCI opponent executable (default: only self-play)")
	flag.IntVar(&opponent.depth, "opponent-depth", 0, "UCI opponent depth (default: explicit -depth, otherwise 1)")
	flag.Uint64Var(&opponent.every, "opponent-every", 1, "play the opponent every Nth absolute game, alternating learner colors")
	flag.DurationVar(&opponent.timeout, "opponent-timeout", 30*time.Second, "deadline for each UCI handshake reply or bestmove")
	flag.Func("opponent-option", "opponent UCI setting Name=Value (repeatable)", func(s string) error {
		name, value, ok := strings.Cut(s, "=")
		if !ok || strings.TrimSpace(name) == "" || strings.TrimSpace(value) == "" || strings.ContainsAny(s, "\r\n") {
			return fmt.Errorf("expected Name=Value on a single line")
		}
		opponent.options = append(opponent.options, strings.TrimSpace(name)+"="+strings.TrimSpace(value))
		return nil
	})
	flag.Parse()
	explicit := make(map[string]bool)
	flag.Visit(func(f *flag.Flag) { explicit[f.Name] = true })
	log.SetFlags(0)
	if flag.NArg() != 0 {
		log.Fatalf("unexpected argument %q; use -quiet-only or -quiet-only=false for boolean flags", flag.Arg(0))
	}
	if *games < 0 || *every < 1 || *depth < 1 || *depth > engine.MaxDepth ||
		*opening < 0 || *opening > 512 || *cap < 1 || *samples < 1 || explore.Plies < 0 ||
		!(explore.Probability >= 0 && explore.Probability <= 1) || !(*rate > 0 && *rate <= 1) {
		log.Fatal("invalid training limits")
	}
	if *threads < 1 || *threads > parallel.MaxThreads || *batch < 0 || *batch > nnue.MaxBatchSize {
		log.Fatalf("threads must be in [1,%d], batch-size in [0,%d]", parallel.MaxThreads, nnue.MaxBatchSize)
	}
	if *candidates < 1 || *candidates > 256 {
		log.Fatal("opening-candidates must be in [1,256]")
	}
	if opponent.path == "" {
		for name := range explicit {
			if strings.HasPrefix(name, "opponent-") {
				log.Fatalf("-%s requires -opponent", name)
			}
		}
	} else {
		if !explicit["opponent-depth"] {
			opponent.depth = *depth
		}
		if opponent.depth < 1 || opponent.depth > engine.MaxDepth || opponent.every == 0 || opponent.timeout <= 0 {
			log.Fatal("invalid opponent depth, interval or timeout")
		}
		path, err := exec.LookPath(opponent.path)
		if err != nil {
			log.Fatal(err)
		}
		opponent.path, err = filepath.Abs(path)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("opponent=%q depth=%d every=%d timeout=%s options=%q\n", opponent.path, opponent.depth, opponent.every, opponent.timeout, opponent.options)
	}
	// A local node limit never changes the external engine's depth.
	if *nodes > 0 && !explicit["depth"] {
		*depth = engine.MaxDepth
	}
	if err := nnue.Select(nnue.Kernel); err != nil {
		log.Fatal(err)
	}
	var m *nnue.Model
	state := nnue.BatchState{Size: 1}
	var err error
	arch := nnue.Mini
	if *architecture != "" {
		arch, err = nnue.ParseArchitecture(*architecture)
		if err != nil {
			log.Fatal(err)
		}
	}
	if *resume != "" {
		m, state, err = nnue.LoadTraining(*resume)
		if err != nil {
			log.Fatal(err)
		}
		if *architecture != "" && arch != m.Architecture() {
			if state.Base != nil {
				log.Fatalf("finish the frozen %s batch through game %d before changing architecture", m.Architecture(), state.Base.Games+uint64(state.Size))
			}
			if err := m.AddDeep(arch); err != nil {
				log.Fatal(err)
			}
			fmt.Printf("fork: K4Residual -> %s at game %d, initial correction zero\n", arch, m.Games)
		}
		if explicit["seed"] && *seed != m.Seed {
			fmt.Printf("resume: self-play seed %d -> %d from game %d\n", m.Seed, *seed, m.Games+1)
			m.Seed = *seed
			// Remaining games of a partial batch are played from its frozen model.
			if state.Base != nil {
				state.Base.Seed = *seed
			}
		}
	} else {
		m = nnue.NewModel(arch, *seed)
	}
	for name, r := range map[string]*float64{"lr-extra": extraRate, "lr-hidden": hiddenRate, "lr-readout": readoutRate} {
		if !explicit[name] {
			*r = *rate
		} else if !(*r > 0 && *r <= 1) {
			log.Fatalf("-%s must be in (0,1]", name)
		}
	}
	if m.Architecture().StackWidth() != 0 {
		fmt.Printf("lr-extra=%g lr-hidden=%g lr-readout=%g layer-stats=%t\n", *extraRate, *hiddenRate, *readoutRate, *layerStats)
	} else if *layerStats || explicit["lr-extra"] || explicit["lr-hidden"] || explicit["lr-readout"] {
		log.Fatal("layer options require S1/S2/S3 or L1/L2/L3")
	}
	prefix := "net"
	if m.Architecture() != nnue.Mini {
		prefix = strings.ToLower(string(m.Architecture()))
		if !explicit["every"] {
			*every = 10000
		}
	}
	if *batch == 0 {
		*batch = state.Size
		if state.Size == 1 {
			*batch = *threads
		}
	}
	if state.Base != nil && *batch != state.Size {
		log.Fatalf("partial batch: keep -batch-size %d until game %d", state.Size, state.Base.Games+uint64(state.Size))
	}
	state.Size = *batch
	fmt.Printf("architecture=%s parameters=%d workers=%d batch-size=%d opening-candidates=%d every=%d seed=%d search=%s depth=%d nodes=%d lr=%g explore=%g explore-plies=%d quiet-only=%t samples=%d opening=%d\n",
		m.Architecture(), m.Parameters(), *threads, state.Size, *candidates, *every, m.Seed, mode, *depth, *nodes, *rate, explore.Probability, explore.Plies, *quietOnly, *samples, *opening)
	save := func() {
		p := filepath.Join(*dir, fmt.Sprintf("%s-%08d.nnue", prefix, m.Games))
		if err := m.SaveTraining(p, state); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("checkpoint %s games=%d updates=%d\n", p, m.Games, m.Updates)
	}
	if *games == 0 {
		save()
		return
	}
	initialGames := m.Games
	end := initialGames + uint64(*games)
	var bucketSamples [nnue.KingBuckets]uint64
	cfg := settings{
		mode: mode, depth: *depth, nodes: *nodes, cap: *cap, opponent: opponent,
		opening: *opening, candidates: *candidates, explore: explore,
		samples: *samples, rate: float32(*rate), quietOnly: *quietOnly,
		stackRates: nnue.StackRates{Extra: float32(*extraRate), Hidden: float32(*hiddenRate), Readout: float32(*readoutRate)},
		layerStats: *layerStats,
	}
	var previous [4][]int16
	if *layerStats {
		previous = m.StackWeights()
	}
	var wins, draws, losses, capped int
	var interval intervalStats
	err = train(m, &state, *games, *threads, cfg, func(res gameResult) {
		interval.add(res)
		for bucket, count := range res.bucketSamples {
			bucketSamples[bucket] += uint64(count)
		}
		detail := fmt.Sprintf(" opening-plies=%d", res.openingPlies)
		if *candidates > 1 {
			detail += fmt.Sprintf(" opening-gap=%.4f first-gap=%.4f", res.chosenGap, res.firstGap)
		}
		if res.mateMove != (chess.Move{}) {
			detail += fmt.Sprintf(" mate-in-one=%s opening-moves=%v", res.mateMove, res.mateOpening)
		}
		if res.learnerSide != 0 {
			color := "white"
			if res.learnerSide < 0 {
				color = "black"
			}
			detail += " opponent=uci learner=" + color
			if res.out.Capped {
				capped++
			} else {
				switch res.out.White * int(res.learnerSide) {
				case 1:
					wins++
				case 0:
					draws++
				case -1:
					losses++
				}
			}
		}
		switch {
		case res.out.Capped:
			fmt.Printf("game=%d plies=%d capped (no update)%s\n", m.Games, res.out.Plies, detail)
		case res.count == 0:
			fmt.Printf("game=%d plies=%d white=%+d samples=0 (no update)%s\n", m.Games, res.out.Plies, res.out.White, detail)
		default:
			n := float64(res.count)
			fmt.Printf("game=%d plies=%d white=%+d samples=%d loss=%.5f policy-loss=%.5f%s\n", m.Games, res.out.Plies, res.out.White, res.count, res.loss/n, res.policyLoss/n, detail)
		}
		if m.Games%uint64(*every) == 0 || m.Games == end {
			save()
			interval.report()
			if *layerStats {
				current := m.StackWeights()
				interval.reportLayers(previous, current)
				previous = current
			}
			interval = intervalStats{}
			if m.Architecture().UsesKingBuckets() {
				fmt.Printf("king-bucket samples this run (home a-d/e-h, advanced a-d/e-h): %v\n", bucketSamples)
			}
		}
	})
	if err != nil {
		if m.Games > initialGames {
			save() // save the committed prefix, never the failed game
		}
		log.Fatal(err)
	}
	if opponent.path != "" {
		fmt.Printf("learner vs UCI: wins=%d draws=%d losses=%d capped=%d\n", wins, draws, losses, capped)
	}
}
