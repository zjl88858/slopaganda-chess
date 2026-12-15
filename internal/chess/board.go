// Package chess implements orthodox chess. Squares are numbered a1..h8.
package chess

import (
	"fmt"
	"math/bits"
	"strconv"
	"strings"
)

const StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
const (
	Pawn = 1 + iota
	Knight
	Bishop
	Rook
	Queen
	King
)
const symbols = " PNBRQK"

type Board struct {
	Squares    [64]int8 // positive: white
	Occ        uint64
	Side       int8  // 1 or -1
	Rights     uint8 // K Q k q
	EP         int8  // -1 when absent
	Half, Full int
	Kings      [2]int
	Key        uint64 // pieces only; see Hash for complete repetition key
}

func Color(side int8) int {
	if side < 0 {
		return 1
	}
	return 0
}
func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
func Square(s string) int {
	if len(s) != 2 || s[0] < 'a' || s[0] > 'h' || s[1] < '1' || s[1] > '8' {
		return -1
	}
	return int(s[0]-'a') + 8*int(s[1]-'1')
}
func name(s int) string { return string([]byte{byte('a' + s%8), byte('1' + s/8)}) }

var zob [12][64]uint64
var state [32 + 8]uint64

func init() {
	var x uint64 = 412907
	next := func() uint64 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x }
	for i := range zob {
		for j := range zob[i] {
			zob[i][j] = next()
		}
	}
	for i := range state {
		state[i] = next()
	}
	for s := range rays {
		for _, v := range jumps {
			if t := step(s, v); t >= 0 {
				knightAttacks[s] |= 1 << t
			}
		}
		for i, v := range steps {
			for t := step(s, v); t >= 0; t = step(t, v) {
				rays[s][i] |= 1 << t
			}
			if t := step(s, v); t >= 0 {
				adjacent[s] |= 1 << t
			}
		}
	}
}
func PieceIndex(p int8) int {
	if p < 0 {
		return 6 + int(-p) - 1
	}
	return int(p) - 1
}
func (b *Board) put(s int, p int8) {
	if old := b.Squares[s]; old != 0 {
		b.Key ^= zob[PieceIndex(old)][s]
	}
	b.Squares[s] = p
	if p == 0 {
		b.Occ &^= 1 << s
		return
	}
	b.Occ |= 1 << s
	b.Key ^= zob[PieceIndex(p)][s]
	if p == King || p == -King {
		b.Kings[Color(p)] = s
	}
}
func Parse(fen string) (Board, error) {
	b := Board{EP: -1, Side: 1, Full: 1}
	bad := fmt.Errorf("invalid FEN: %q", fen)
	f := strings.Fields(fen)
	if len(f) != 6 {
		return b, bad
	}
	rows := strings.Split(f[0], "/")
	if len(rows) != 8 {
		return b, bad
	}
	var kings [2]int
	for i, row := range rows {
		file := 0
		for _, c := range row {
			if c >= '1' && c <= '8' {
				file += int(c - '0')
				continue
			}
			sign := int8(1)
			if c >= 'a' && c <= 'z' {
				sign = -1
				c -= 32
			}
			p := strings.IndexRune(symbols, c)
			if p < 1 || file >= 8 || p == Pawn && (i == 0 || i == 7) {
				return b, bad
			}
			if p == King {
				kings[Color(sign)]++
			}
			b.put((7-i)*8+file, int8(p)*sign)
			file++
		}
		if file != 8 {
			return b, bad
		}
	}
	if kings != [2]int{1, 1} {
		return b, bad
	}
	if f[1] == "b" {
		b.Side = -1
	} else if f[1] != "w" {
		return b, bad
	}
	if f[2] != "-" {
		for _, r := range f[2] {
			i := strings.IndexRune("KQkq", r)
			if i < 0 || b.Rights&(1<<i) != 0 {
				return b, bad
			}
			b.Rights |= 1 << i
		}
	}
	if f[3] != "-" {
		s := Square(f[3])
		if s < 0 || s/8 != 5-3*Color(b.Side) || b.Squares[s] != 0 || b.Squares[s-8*int(b.Side)] != -b.Side*Pawn {
			return b, bad
		}
		b.EP = int8(s)
	}
	var err error
	b.Half, err = strconv.Atoi(f[4])
	if err != nil || b.Half < 0 {
		return b, bad
	}
	b.Full, err = strconv.Atoi(f[5])
	if err != nil || b.Full < 1 {
		return b, bad
	}
	if b.InCheck(-b.Side) {
		return b, bad
	}
	return b, nil
}
func Start() Board { b, _ := Parse(StartFEN); return b }

// Hash ignores an en-passant square unless a legal en-passant capture exists.
func (b Board) Hash() uint64 {
	h := b.Key ^ state[int(b.Rights)+16*Color(b.Side)]
	if b.EP >= 0 {
		to := int(b.EP)
		for _, d := range []int{-1, 1} {
			from := to - 8*int(b.Side) + d
			if abs(from%8-to%8) != 1 || b.Squares[from] != b.Side*Pawn {
				continue
			}
			next, _ := b.Play(Move{From: uint8(from), To: uint8(to)})
			if !next.InCheck(b.Side) {
				return h ^ state[32+to%8]
			}
		}
	}
	return h
}

type Move struct{ From, To, Promo uint8 }

func (m Move) String() string {
	if m == (Move{}) {
		return "0000"
	}
	s := name(int(m.From)) + name(int(m.To))
	if m.Promo != 0 {
		s += strings.ToLower(string(symbols[m.Promo]))
	}
	return s
}

// Delta records at most four changed squares, including the rook in castling.
type Change struct {
	Sq            uint8
	Before, After int8
}
type Delta struct {
	Changes [4]Change
	N       int
}

func (b Board) Play(m Move) (Board, Delta) {
	var d Delta
	put := func(s int, p int8) { d.Changes[d.N] = Change{uint8(s), b.Squares[s], p}; d.N++; b.put(s, p) }
	from, to := int(m.From), int(m.To)
	p := b.Squares[from]
	kind := p * b.Side
	b.Half++
	if kind == Pawn || b.Squares[to] != 0 {
		b.Half = 0
	}
	if kind == Pawn && to == int(b.EP) {
		put(to-8*int(b.Side), 0)
	}
	b.EP = -1
	if kind == Pawn && abs(from-to) == 16 {
		b.EP = int8((from + to) / 2)
	}
	put(from, 0)
	if m.Promo != 0 {
		p = int8(m.Promo) * b.Side
	}
	put(to, p)
	if kind == King {
		b.Rights &^= 3 << (2 * Color(b.Side))
		if to-from == 2 {
			put(from+3, 0)
			put(from+1, Rook*b.Side)
		}
		if from-to == 2 {
			put(from-4, 0)
			put(from-1, Rook*b.Side)
		}
	}
	for _, s := range [2]int{from, to} {
		switch s {
		case 0:
			b.Rights &^= 2
		case 7:
			b.Rights &^= 1
		case 56:
			b.Rights &^= 8
		case 63:
			b.Rights &^= 4
		}
	}
	if b.Side < 0 {
		b.Full++
	}
	b.Side = -b.Side
	return b, d
}

var steps = [8][2]int{{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}}
var jumps = [8][2]int{{1, 2}, {1, -2}, {-1, 2}, {-1, -2}, {2, 1}, {2, -1}, {-2, 1}, {-2, -1}}
var knightAttacks, adjacent [64]uint64
var rays [64][8]uint64

func step(s int, v [2]int) int {
	x, y := s%8+v[0], s/8+v[1]
	if uint(x) >= 8 || uint(y) >= 8 {
		return -1
	}
	return y*8 + x
}

// Even directions in steps increase the square number, odd ones decrease it.
func nearest(occ uint64, direction int) int {
	if direction&1 == 0 {
		return bits.TrailingZeros64(occ)
	}
	return 63 - bits.LeadingZeros64(occ)
}

func slider(p int8, direction int) bool {
	return p == Queen || direction < 4 && p == Rook || direction >= 4 && p == Bishop
}

const inCheck = ^uint64(0)

// If s is attacked, every evasion needs a legality check. Otherwise only a
// king move, a move of an absolute blocker, or en passant can expose the king.
// For a simple attack query there is no need to look past the first blocker.
func (b *Board) threats(s int, by int8, findPins bool) uint64 {
	for occ := knightAttacks[s] & b.Occ; occ != 0; occ &= occ - 1 {
		if b.Squares[bits.TrailingZeros64(occ)] == Knight*by {
			return inCheck
		}
	}
	mask := uint64(1) << s
	for i := range steps {
		occ := rays[s][i] & b.Occ
		if occ == 0 {
			continue
		}
		t := nearest(occ, i)
		p := b.Squares[t] * by
		if p > 0 {
			if slider(p, i) || adjacent[s]&(1<<t) != 0 && (p == King || p == Pawn && i >= 4 && steps[i][1] == -int(by)) {
				return inCheck
			}
		} else if findPins {
			occ &^= 1 << t
			if occ != 0 && slider(b.Squares[nearest(occ, i)]*by, i) {
				mask |= 1 << t
			}
		}
	}
	return mask
}
func (b *Board) attacked(s int, by int8) bool {
	return b.threats(s, by, false) == inCheck
}
func (b *Board) InCheck(side int8) bool { return b.attacked(b.Kings[Color(side)], -side) }
func (b Board) Legal(dst []Move) []Move {
	return b.generateLegal(dst, allMoves)
}

// AppendFirstLegal appends at most one move, in the same order as Legal.
func (b Board) AppendFirstLegal(dst []Move) []Move {
	return b.generateLegal(dst, firstMove)
}

// CapturesAndPromotions includes en passant and all underpromotions. A side
// in check must use Legal instead to consider quiet evasions as well.
func (b Board) CapturesAndPromotions(dst []Move) []Move {
	return b.generateLegal(dst, tacticalMoves)
}

type moveFilter uint8

const (
	allMoves moveFilter = iota
	firstMove
	tacticalMoves
)

func (b Board) generateLegal(dst []Move, filter moveFilter) []Move {
	// For a single legal move it is cheaper to test candidates directly.
	firstOnly := filter == firstMove
	tactical := filter == tacticalMoves
	verify := inCheck
	if !firstOnly {
		verify = b.threats(b.Kings[Color(b.Side)], -b.Side, true)
	}
	add := func(s, t int, pr uint8) bool {
		m := Move{uint8(s), uint8(t), pr}
		if verify&(1<<s) != 0 || t == int(b.EP) {
			n, _ := b.Play(m)
			if n.InCheck(b.Side) {
				return false
			}
		}
		dst = append(dst, m)
		return firstOnly
	}
	for occ := b.Occ; occ != 0; occ &= occ - 1 {
		s := bits.TrailingZeros64(occ)
		p := b.Squares[s] * b.Side
		if p <= 0 {
			continue
		}
		switch p {
		case Pawn:
			dir := int(b.Side)
			for _, dx := range []int{0, -1, 1} {
				t := step(s, [2]int{dx, dir})
				if t < 0 {
					continue
				}
				promoting := t/8 == 0 || t/8 == 7
				if dx == 0 {
					if b.Squares[t] != 0 || tactical && !promoting {
						continue
					}
				} else if b.Squares[t]*b.Side >= 0 && t != int(b.EP) {
					continue
				}
				if promoting {
					for _, pr := range []uint8{Queen, Rook, Bishop, Knight} {
						if add(s, t, pr) {
							return dst
						}
					}
				} else if add(s, t, 0) {
					return dst
				}
				if dx == 0 && s/8 == 1+5*Color(b.Side) && b.Squares[t+8*dir] == 0 {
					if add(s, t+8*dir, 0) {
						return dst
					}
				}
			}
		case Knight:
			for _, v := range jumps {
				if t := step(s, v); t >= 0 && b.Squares[t]*b.Side <= 0 && (!tactical || b.Squares[t] != 0) {
					if add(s, t, 0) {
						return dst
					}
				}
			}
		default:
			for i, v := range steps {
				if p == Bishop && i < 4 || p == Rook && i >= 4 {
					continue
				}
				if tactical {
					// Sliding captures can only land on the nearest blocker.
					line := rays[s][i] & b.Occ
					if line != 0 {
						t := nearest(line, i)
						if b.Squares[t]*b.Side < 0 && (p != King || adjacent[s]&(1<<t) != 0) {
							add(s, t, 0)
						}
					}
					continue
				}
				for t := step(s, v); t >= 0; t = step(t, v) {
					if b.Squares[t]*b.Side > 0 {
						break
					}
					if add(s, t, 0) {
						return dst
					}
					if p == King || b.Squares[t] != 0 {
						break
					}
				}
			}
			if !tactical && p == King && s == 4+56*Color(b.Side) && b.Rights != 0 && (verify != inCheck || firstOnly && !b.InCheck(b.Side)) {
				rights := b.Rights >> (2 * Color(b.Side))
				if rights&1 != 0 && b.Squares[s+3] == b.Side*Rook && b.Squares[s+1] == 0 && b.Squares[s+2] == 0 && !b.attacked(s+1, -b.Side) {
					if add(s, s+2, 0) {
						return dst
					}
				}
				if rights&2 != 0 && b.Squares[s-4] == b.Side*Rook && b.Squares[s-1] == 0 && b.Squares[s-2] == 0 && b.Squares[s-3] == 0 && !b.attacked(s-1, -b.Side) {
					if add(s, s-2, 0) {
						return dst
					}
				}
			}
		}
	}
	return dst
}
func (b Board) Find(s string) (Move, bool) {
	var buf [256]Move
	for _, m := range b.Legal(buf[:0]) {
		if m.String() == s {
			return m, true
		}
	}
	return Move{}, false
}
func (b Board) Dead() bool {
	if bits.OnesCount64(b.Occ) == 2 {
		return true
	}
	count, complex := 0, -1
	for occ := b.Occ; occ != 0; occ &= occ - 1 {
		s := bits.TrailingZeros64(occ)
		switch abs(int(b.Squares[s])) {
		case King:
			continue
		case Knight:
			if bits.OnesCount64(b.Occ) != 3 {
				return false
			}
		case Bishop:
			c := (s%8 + s/8) % 2
			if complex >= 0 && complex != c {
				return false
			}
			complex = c
		default:
			return false
		}
		count++
	}
	return count <= 1 || complex >= 0
}

// Draw treats claimable threefold/50-move draws as claimed. History includes b.
func (b Board) Draw(history []uint64) bool {
	if b.Half >= 100 || b.Dead() {
		return true
	}
	n := 0
	for i := len(history) - 1; i >= 0 && len(history)-1-i <= b.Half; i -= 2 {
		if history[i] == history[len(history)-1] {
			n++
			if n == 3 {
				return true
			}
		}
	}
	return false
}
