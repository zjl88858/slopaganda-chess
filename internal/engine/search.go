package engine

import (
	"context"
	"sync/atomic"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/nnue"
	"slopaganda-chess/internal/parallel"
)

const Mate = 31000
const MaxDepth = 96

type Engine struct {
	Net        *nnue.Net
	DeviceEval func(*chess.Board) (int, error)
	Threads    int // CPU root workers; zero and one select serial search
	Mode       SearchMode
}
type Limits struct {
	Depth  int
	Nodes  uint64
	Moves  []chess.Move
	HashMB int // total transposition-table budget in MiB; zero uses DefaultHashMB
}
type Result struct {
	Best         chess.Move
	Score, Depth int
	Nodes        uint64
	Elapsed      time.Duration
	Err          error
}
type search struct {
	*Engine
	ctx          context.Context
	limit        Limits
	nodes        uint64
	stopped      bool
	err          error
	budget       *atomic.Uint64 // remaining nodes, only for node-limited parallel searches
	accumulators []nnue.Acc     // branch-private workspaces reused by siblings at each ply
	leafSide     int8
	inNull       bool
	table        transTable
	rootBest     chess.Move
	order        moveOrder
}

func (s *search) enter() bool {
	if s.ctx.Err() != nil || s.budget == nil && s.limit.Nodes != 0 && s.nodes >= s.limit.Nodes {
		s.stopped = true
		return false
	}
	if s.budget != nil {
		for {
			left := s.budget.Load()
			if left == 0 {
				s.stopped = true
				return false
			}
			if s.budget.CompareAndSwap(left, left-1) {
				break
			}
		}
	}
	s.nodes++
	return true
}

// A fixed-depth iteration only reads the NNUE at one ply parity. Earlier
// terminal nodes use the rules alone. Select that view from the two at the
// root and maintain only it below the root, including on a PVS re-search.
func (s *search) iteration(b chess.Board, a nnue.Acc, h []uint64, depth, ply, alpha, beta int) (int, chess.Move) {
	if s.DeviceEval == nil && s.Mode == Exact && !s.Net.Dual() {
		s.leafSide = b.Side
		if depth%2 != 0 {
			s.leafSide = -b.Side
		}
		a = s.Net.View(a, s.leafSide)
	}
	return s.visit(b, a, h, depth, ply, alpha, beta)
}

func (s *search) visit(b chess.Board, a nnue.Acc, h []uint64, depth, ply, alpha, beta int) (int, chess.Move) {
	if !s.enter() {
		return 0, chess.Move{}
	}
	if depth == 0 && s.Mode != Exact {
		return s.quiesce(b, a, h, qPlies, ply, alpha, beta), chess.Move{}
	}
	hash := h[len(h)-1]
	var slot *tableEntry
	var clock uint8
	var history uint64
	var hint chess.Move
	if ply == 0 {
		// A searchmoves-restricted root must never supply an interior bound.
		hint = s.rootBest
	} else if depth > 0 && s.table.slots > 0 && b.Half < 100 && !s.inNull {
		// The history key covers possible evasions beyond the nominal depth.
		// Don't mix entries with a shorter extension at the hard ply limit.
		horizon := depth + s.Mode.extension()
		if ply+horizon <= MaxDepth {
			slot = s.table.slot(hash)
			clock, history = drawKey(b.Half, horizon, h)
			if slot.depth != 0 && slot.position == hash {
				hint = slot.move
				if score, ok := slot.cutoff(depth, ply, alpha, beta, clock, history); ok {
					return score, hint
				}
			}
		}
	}
	var buf [256]chess.Move
	var moves []chess.Move
	if ply == 0 && s.limit.Moves != nil {
		// Already filtered at the root. Swap the previous winner into a copy
		// to preserve the original tie order across iterations.
		moves = append(buf[:0], s.limit.Moves...)
	} else if depth == 0 {
		moves = b.AppendFirstLegal(buf[:0])
	} else {
		moves = b.Legal(buf[:0])
	}
	if len(moves) == 0 {
		if b.InCheck(b.Side) {
			return -Mate + ply, chess.Move{}
		}
		return 0, chess.Move{}
	}
	if b.Draw(h) {
		return 0, moves[0]
	}
	if depth == 0 {
		return s.evaluate(&b, a), chess.Move{}
	}
	reduce := s.Mode >= LMR && depth >= 3 && ply > 0 && !b.InCheck(b.Side)
	if reduce && s.Mode == NMP && beta == alpha+1 {
		if s.nullCut(b, a, h, depth, ply, beta) {
			return beta, chess.Move{}
		}
		if s.stopped {
			return 0, chess.Move{}
		}
	}
	orderedFrom := 0
	if hint != (chess.Move{}) {
		for i, m := range moves {
			if m == hint {
				moves[0], moves[i] = moves[i], moves[0]
				orderedFrom = 1
				break
			}
		}
	}
	// Keep root ordering identical for ties, searchmoves and parallel search.
	// If the table move cuts off, no other moves need ranking.
	var ranks [256]int
	order := ply != 0 && len(moves) <= len(ranks)
	originalAlpha := alpha
	best, score := moves[0], -Mate-1
	for i := range moves {
		if order && i >= orderedFrom && i+1 < len(moves) {
			if i == orderedFrom {
				s.order.rank(&b, ply, moves[i:], ranks[i:])
			}
			pickNext(moves[i:], ranks[i:])
		}
		m := moves[i]
		child, d := b.Play(m)
		childAcc := s.advance(a, b.Kings, &child, d, ply+1)
		history := append(h, child.Hash())
		// Principal variation search: first prove whether a challenger can
		// beat alpha. An in-window improvement still needs a full search.
		hi := beta
		if i > 0 && depth > 1 {
			hi = alpha + 1
		}
		// Only reduce late quiet moves. A reduced fail-high must be verified
		// at the original depth, even when it appears to exceed beta.
		probe := depth - 1
		if reduce && i >= 3 && !tactical(&b, m) && !child.InCheck(child.Side) {
			probe--
			if depth >= 5 && i >= 8 {
				probe--
			}
		}
		v, _ := s.visit(child, childAcc, history, probe, ply+1, -hi, -alpha)
		if !s.stopped && probe < depth-1 && -v > alpha {
			v, _ = s.visit(child, childAcc, history, depth-1, ply+1, -hi, -alpha)
		}
		if !s.stopped && hi < beta && -v > alpha && -v < beta {
			v, _ = s.visit(child, childAcc, history, depth-1, ply+1, -beta, -alpha)
		}
		if s.stopped {
			return 0, chess.Move{}
		}
		v = -v
		if v > score {
			score, best = v, m
		}
		alpha = max(alpha, v)
		if alpha >= beta {
			if order {
				s.order.cutoff(&b, ply, depth, moves[:i+1])
			}
			break
		}
	}
	if slot != nil && int(slot.depth) <= depth {
		kind := exact
		if score <= originalAlpha {
			kind = upper
		} else if score >= beta {
			kind = lower
		}
		*slot = tableEntry{position: hash, history: history, clock: clock, depth: uint8(depth),
			score: int16(adjustMate(score, ply)), bound: kind, move: best}
	}
	return score, best
}

type branch struct {
	move    chess.Move
	board   chess.Board
	acc     nnue.Acc
	history []uint64
	search  search
	score   int
}

func (s *search) branches(b chess.Board, a nnue.Acc, h []uint64, moves []chess.Move) []*branch {
	branches := make([]*branch, len(moves))
	for i, m := range moves {
		child, d := b.Play(m)
		// visit appends to the history backing array. Each branch owns one.
		history := make([]uint64, len(h), len(h)+MaxDepth+1)
		copy(history, h)
		br := &branch{move: m, board: child, history: append(history, child.Hash())}
		s.Net.Next(&br.acc, a, b.Kings, &child, d)
		br.search = search{Engine: s.Engine, ctx: s.ctx, limit: s.limit, budget: s.budget,
			accumulators: make([]nnue.Acc, len(s.accumulators)),
			table:        newTable(s.limit.Depth, len(moves), s.limit.HashMB)}
		branches[i] = br
	}
	return branches
}

// Search the previous iteration's winner first. All challengers then search
// against that same bound: every challenger beating it has an exact score.
// Reduction in move order, not finish order, makes tied choices reproducible.
func (s *search) root(branches []*branch, previous chess.Move, depth int) (int, chess.Move) {
	if !s.enter() {
		return 0, chess.Move{}
	}
	for i, br := range branches {
		if br.move == previous {
			branches[0], branches[i] = branches[i], branches[0]
			defer func() { branches[0], branches[i] = branches[i], branches[0] }()
			break
		}
	}
	run := func(br *branch, alpha int) {
		br.search.nodes = 0
		v, _ := br.search.iteration(br.board, br.acc, br.history, depth-1, 1, -Mate-1, -alpha)
		br.score = -v
	}
	best := branches[0]
	run(best, -Mate-1)
	if best.search.stopped {
		s.stopped = true
		s.nodes += best.search.nodes
		return 0, chess.Move{}
	}
	bound := best.score
	parallel.For(len(branches)-1, s.Threads, func(i int) { run(branches[i+1], bound) })
	for _, br := range branches {
		s.nodes += br.search.nodes
		s.stopped = s.stopped || br.search.stopped
		if br.score > best.score {
			best = br
		}
	}
	return best.score, best.move
}

// Search returns the last fully completed iteration, or a legal fallback if
// even depth one was interrupted. History includes the root position.
func (e Engine) Search(ctx context.Context, b chess.Board, history []uint64, l Limits, info func(Result)) Result {
	start := time.Now()
	var result Result
	legal := b.Legal(nil)
	if len(legal) == 0 {
		return result
	}
	if l.Moves != nil {
		allowed := make([]chess.Move, 0, len(l.Moves))
		for _, m := range legal {
			for _, v := range l.Moves {
				if m == v {
					allowed = append(allowed, m)
					break
				}
			}
		}
		if len(allowed) == 0 {
			return result
		}
		legal = allowed
	}
	l.Moves = legal
	result.Best = legal[0]
	h := make([]uint64, len(history), len(history)+MaxDepth+1)
	copy(h, history)
	if len(h) == 0 {
		h = append(h, b.Hash())
	}
	s := search{Engine: &e, ctx: ctx, limit: l}
	limitDepth := max(0, min(l.Depth, MaxDepth))
	s.accumulators = make([]nnue.Acc, min(MaxDepth, limitDepth+e.Mode.extension())+1)
	var a nnue.Acc
	if e.DeviceEval == nil {
		a = e.Net.Start(b)
	}
	var branches []*branch
	if e.Threads > 1 && e.DeviceEval == nil && l.Depth >= 2 && len(legal) > 1 && !b.Draw(h) {
		if l.Nodes != 0 {
			s.budget = new(atomic.Uint64)
			s.budget.Store(l.Nodes)
		}
		branches = s.branches(b, a, h, legal)
	} else {
		s.table = newTable(l.Depth, 1, l.HashMB)
	}
	for depth := 1; depth <= limitDepth; depth++ {
		var score int
		var best chess.Move
		if depth >= 2 && branches != nil {
			score, best = s.root(branches, result.Best, depth)
		} else {
			score, best = s.iteration(b, a, h, depth, 0, -Mate-1, Mate+1)
		}
		result.Nodes = s.nodes
		result.Elapsed = time.Since(start)
		result.Err = s.err
		if s.stopped {
			break
		}
		result.Score, result.Best, result.Depth = score, best, depth
		s.rootBest = best
		if info != nil {
			info(result)
		}
		if score >= Mate-depth || score <= -Mate+depth || b.Draw(h) {
			break
		}
	}
	return result
}
