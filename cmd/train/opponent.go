package main

import (
	"bufio"
	"fmt"
	"io"
	"math/rand"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"slopaganda-chess/internal/chess"
	"slopaganda-chess/internal/engine"
)

type opponentConfig struct {
	path    string
	depth   int
	every   uint64
	timeout time.Duration
	options []string // Name=Value pairs in user-specified order
}

// Use absolute game numbers so splitting a run or changing the worker count
// doesn't change the schedule. Zero means ordinary self-play.
func (o opponentConfig) learnerSide(game uint64) int8 {
	if o.path == "" || game%o.every != 0 {
		return 0
	}
	if (game/o.every)%2 == 1 {
		return 1
	}
	return -1
}

type uciPeer struct {
	cmd     *exec.Cmd
	input   io.WriteCloser
	output  io.ReadCloser
	scanner *bufio.Scanner
	timeout time.Duration
	options map[string]bool
}

func startPeer(cfg opponentConfig) (*uciPeer, error) {
	cmd := exec.Command(cfg.path)
	cmd.Dir = filepath.Dir(cfg.path) // engines may load weights/config relative to their executable
	// Only stdout carries UCI replies. Leave Stderr nil so os/exec sends
	// banners and diagnostics to the null device, not the training console.
	isolateOpponentConsole(cmd)
	input, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	output, err := cmd.StdoutPipe()
	if err != nil {
		input.Close()
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		input.Close()
		output.Close()
		return nil, err
	}
	p := &uciPeer{cmd: cmd, input: input, output: output, scanner: bufio.NewScanner(output),
		timeout: cfg.timeout, options: make(map[string]bool)}
	p.scanner.Buffer(make([]byte, 4096), 1<<20)
	if err := p.initialize(cfg.options); err != nil {
		p.close()
		return nil, err
	}
	return p, nil
}

func (p *uciPeer) initialize(options []string) error {
	if _, err := p.exchange("uci", "uciok"); err != nil {
		return err
	}
	var commands strings.Builder
	for _, option := range options {
		name, value, _ := strings.Cut(option, "=")
		if !p.options[strings.ToLower(name)] {
			return fmt.Errorf("opponent does not advertise UCI option %q", name)
		}
		fmt.Fprintf(&commands, "setoption name %s value %s\n", name, value)
	}
	if _, err := p.exchange(commands.String()+"isready", "readyok"); err != nil {
		return err
	}
	_, err := p.exchange("ucinewgame\nisready", "readyok")
	return err
}

func (p *uciPeer) abort() {
	p.cmd.Process.Kill()
	p.input.Close()
	p.output.Close()
}

// One deadline covers both sending the command and receiving its reply,
// including engines that keep printing info but never return a bestmove.
func (p *uciPeer) exchange(commands, want string) (reply []string, err error) {
	expired := make(chan struct{})
	timer := time.AfterFunc(p.timeout, func() { p.abort(); close(expired) })
	defer func() {
		if !timer.Stop() {
			<-expired
			err = fmt.Errorf("timed out after %s waiting for %s", p.timeout, want)
		}
	}()
	if _, err := fmt.Fprintln(p.input, commands); err != nil {
		return nil, err
	}
	for p.scanner.Scan() {
		fields := strings.Fields(p.scanner.Text())
		if len(fields) == 0 {
			continue
		}
		if fields[0] == want {
			return fields, nil
		}
		if want == "uciok" && len(fields) > 3 && fields[0] == "option" && fields[1] == "name" {
			if i := slices.Index(fields[2:], "type"); i > 0 {
				p.options[strings.ToLower(strings.Join(fields[2:2+i], " "))] = true
			}
		}
	}
	if err := p.scanner.Err(); err != nil {
		return nil, err
	}
	return nil, fmt.Errorf("opponent exited before %s", want)
}

func (p *uciPeer) close() {
	done := make(chan struct{})
	timer := time.AfterFunc(time.Second, func() { p.abort(); close(done) })
	fmt.Fprintln(p.input, "quit")
	p.input.Close()
	p.cmd.Wait()
	if !timer.Stop() {
		<-done
	}
}

func playOpponent(start engine.Opening, learner engine.Engine, side int8, r *rand.Rand, cfg settings, record engine.RecordMove) (engine.Outcome, error) {
	peer, err := startPeer(cfg.opponent)
	if err != nil {
		return engine.Outcome{}, err
	}
	defer peer.close()
	// Send the actual opening AND subsequent moves, including exploration,
	// so the opponent sees the same castling, en passant and repetition state.
	position := []string{"position", "startpos", "moves"}
	for _, m := range start.Moves {
		position = append(position, m.String())
	}
	goCommand := fmt.Sprintf("\ngo depth %d", cfg.opponent.depth)
	return engine.PlayGame(start, cfg.cap, record, func(b chess.Board, h []uint64, legal []chess.Move) (chess.Move, error) {
		var move chess.Move
		if b.Side == side {
			move = learner.GameMove(b, h, legal, cfg.limits(), r, cfg.explore.At(len(h)-len(start.History)))
		} else {
			cmd := "position startpos"
			if len(position) > 3 {
				cmd = strings.Join(position, " ")
			}
			reply, err := peer.exchange(cmd+goCommand, "bestmove")
			if err != nil {
				return move, err
			}
			if len(reply) < 2 {
				return move, fmt.Errorf("missing UCI bestmove")
			}
			for _, m := range legal {
				if m.String() == reply[1] {
					move = m
					break
				}
			}
			if move == (chess.Move{}) {
				return move, fmt.Errorf("illegal UCI bestmove %q", reply[1])
			}
		}
		position = append(position, move.String())
		return move, nil
	})
}
