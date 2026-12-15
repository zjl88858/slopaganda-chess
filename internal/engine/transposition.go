package engine

import (
	"math/bits"
	"unsafe"

	"slopaganda-chess/internal/chess"
)

type bound uint8

const (
	exact bound = iota
	lower
	upper
)

type tableEntry struct {
	position uint64
	history  uint64
	score    int16 // mate distances are relative to this position
	move     chess.Move
	depth    uint8 // zero marks an empty slot
	clock    uint8
	bound    bound
}

const DefaultHashMB = 2 // preserves the original 64K-entry ceiling
const MaxHashMB = 1024

const pageSlots = 256

type tablePage [pageSlots]tableEntry

type transTable struct {
	slots int
	flat  []tableEntry
	pages []*tablePage
}

func newTable(depth, branches, hashMB int) transTable {
	if depth < 2 {
		return transTable{}
	}
	if hashMB <= 0 {
		hashMB = DefaultHashMB
	}
	budget := min(hashMB, MaxHashMB) << 20
	const entryBytes = int(unsafe.Sizeof(tableEntry{}))
	indexBits := min(3*min(depth, 10), bits.Len(uint(budget/entryBytes))-1)
	// Partition a single power-of-two table budget across all root branches.
	totalSlots := 1 << indexBits
	slots := totalSlots >> bits.Len(uint(branches-1))
	if totalSlots <= 65536 || slots <= pageSlots {
		return transTable{slots: slots, flat: make([]tableEntry, slots)}
	}
	// A short timed search may touch only a fraction of a large table. Allocate
	// pages on first access and include the page directory in the budget.
	const pageBytes = int(unsafe.Sizeof(tablePage{}) + unsafe.Sizeof((*tablePage)(nil)))
	if slots/pageSlots*branches > budget/pageBytes {
		slots /= 2
	}
	return transTable{slots: slots, pages: make([]*tablePage, slots/pageSlots)}
}

func (t *transTable) slot(hash uint64) *tableEntry {
	i := int(hash & uint64(t.slots-1))
	if t.pages == nil {
		return &t.flat[i]
	}
	p := &t.pages[i/pageSlots]
	if *p == nil {
		*p = new(tablePage)
	}
	return &(*p)[i%pageSlots]
}

// drawKey describes the history relevant to future draw claims. A return to
// the same position needs at least four plies, so a third occurrence cannot
// fall within the horizon if fewer than eight reversible plies are possible.
// Otherwise fingerprint the known reversible prefix (excluding the current
// position, which is already the table key). Caller excludes clocks >= 100.
func drawKey(half, depth int, h []uint64) (uint8, uint64) {
	if half+depth < 8 {
		return 0, 0
	}
	fingerprint := uint64(14695981039346656037)
	for _, hash := range h[max(0, len(h)-1-half) : len(h)-1] {
		fingerprint = (fingerprint ^ hash) * 1099511628211
	}
	return uint8(half + 1), fingerprint
}

// Use +ply when storing a root-relative score and -ply when retrieving it.
func adjustMate(score, ply int) int {
	if score >= MateThreshold {
		return score + ply
	}
	if score <= -MateThreshold {
		return score - ply
	}
	return score
}

func (e tableEntry) cutoff(depth, ply, alpha, beta int, clock uint8, history uint64) (int, bool) {
	// Different horizons may have different static evaluations. Their moves
	// still help ordering, but their scores cannot prove a fixed-depth bound.
	if int(e.depth) != depth || e.clock != clock || e.history != history {
		return 0, false
	}
	score := adjustMate(int(e.score), -ply)
	return score, e.bound == exact || e.bound == lower && score >= beta || e.bound == upper && score <= alpha
}
