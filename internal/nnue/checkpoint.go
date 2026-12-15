package nnue

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

const magic = "SLOPNN01"
const batchMagic = "SLOPNN02"
const MaxBatchSize = 256

// All non-Mini checkpoints include a batch size. The tag alone fixes the
// full layout, including both perspectives' shared weights and branch width.
var checkpointTags = map[Architecture]string{
	Heavy: "SLOPHV01", HeavyK4: "SLOPK401", K4Compact: "SLOPK4C1", K4Residual: "SLOPK4R1",
	K4ResDeep16: "SLOPD161", K4ResDeep32: "SLOPD321", K4ResDeep64: "SLOPD641",
	S1: "SLOPS101", S2: "SLOPS201", S3: "SLOPS301",
	L1: "SLOPL101", L2: "SLOPL201", L3: "SLOPL301",
}

// Base is present only when part of a frozen self-play batch was committed.
// Inference always uses the current master model.
type BatchState struct {
	Size int
	Base *Model
}

func (s BatchState) valid(m *Model) bool {
	if s.Size < 1 || s.Size > MaxBatchSize {
		return false
	}
	return s.Base == nil || s.Base.Architecture() == m.Architecture() && s.Base.Seed == m.Seed && s.Base.Updates <= m.Updates &&
		s.Base.Games < m.Games && m.Games-s.Base.Games < uint64(s.Size)
}

func (m *Model) Save(path string) error { return m.SaveTraining(path, BatchState{Size: 1}) }

// Explicitly encode coefficients rather than Go slice descriptors. The first
// seven fields are exactly the original Mini V1/V2 on-disk layout.
func (m *Model) fields() []any {
	fields := []any{&m.Seed, &m.Games, &m.Updates, m.W, m.B, &m.V, &m.Out}
	if m.Mix != nil {
		fields = append(fields, m.Mix)
	}
	if m.residual != nil {
		fields = append(fields, m.residual)
	}
	if m.deep != nil {
		fields = append(fields, m.deep)
	}
	if m.stack != nil {
		for _, layer := range m.stack.Layers {
			fields = append(fields, layer.W, layer.B)
		}
		fields = append(fields, m.stack.V)
	}
	return fields
}

func (m *Model) SaveTraining(path string, state BatchState) error {
	if !state.valid(m) {
		return errors.New("invalid training batch state")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".nnue-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	buf := bufio.NewWriter(f)
	digest := sha256.New()
	w := io.MultiWriter(buf, digest)
	tag := checkpointTags[m.arch]
	if m.arch == Mini {
		tag = magic
		if state.Size != 1 {
			tag = batchMagic
		}
	}
	if len(tag) != 8 {
		return errors.New("unknown checkpoint architecture")
	}
	if _, err = io.WriteString(w, tag); err != nil {
		return err
	}
	if tag != magic {
		if err = binary.Write(w, binary.LittleEndian, uint32(state.Size)); err != nil {
			return err
		}
	}
	for _, model := range []*Model{m, state.Base} {
		if model == nil {
			continue
		}
		for _, field := range model.fields() {
			if err = binary.Write(w, binary.LittleEndian, field); err != nil {
				return err
			}
		}
	}
	if _, err = buf.Write(digest.Sum(nil)); err != nil {
		return err
	}
	if err = buf.Flush(); err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func Load(path string) (*Model, error) {
	m, _, err := LoadTraining(path)
	return m, err
}

func LoadTraining(path string) (*Model, BatchState, error) {
	state := BatchState{Size: 1}
	f, err := os.Open(path)
	if err != nil {
		return nil, state, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, state, err
	}
	digest := sha256.New()
	r := io.TeeReader(f, digest)
	var tag [8]byte
	if _, err = io.ReadFull(r, tag[:]); err != nil {
		return nil, state, err
	}
	arch := Mini
	payloadSize := st.Size() - int64(len(tag)+sha256.Size)
	if version := string(tag[:]); version != magic {
		if version != batchMagic {
			for a, id := range checkpointTags {
				if id == version {
					arch = a
					break
				}
			}
			if arch == Mini {
				return nil, state, errors.New("unknown checkpoint version")
			}
		}
		var size uint32
		if err = binary.Read(r, binary.LittleEndian, &size); err != nil {
			return nil, state, err
		}
		state.Size = int(size)
		payloadSize -= 4
	}
	m := empty(arch)
	size := int64(24 + 4*m.Parameters())
	if payloadSize == 2*size && state.Size > 1 {
		state.Base = empty(arch)
	} else if payloadSize != size {
		return nil, state, errors.New("wrong checkpoint size")
	}
	for _, model := range []*Model{m, state.Base} {
		if model == nil {
			continue
		}
		for _, field := range model.fields() {
			if err = binary.Read(r, binary.LittleEndian, field); err != nil {
				return nil, state, err
			}
		}
	}
	var checksum [sha256.Size]byte
	if _, err = io.ReadFull(f, checksum[:]); err != nil {
		return nil, state, err
	}
	if !bytes.Equal(checksum[:], digest.Sum(nil)) {
		return nil, state, fmt.Errorf("corrupt checkpoint %s", path)
	}
	if !state.valid(m) {
		return nil, state, errors.New("invalid checkpoint batch state")
	}
	return m, state, nil
}
