package main

import (
	"os"
	"path/filepath"
	"testing"

	"slopaganda-chess/internal/nnue"
)

func TestFindEvalFile(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "b release.NNUE")
	if err := nnue.New(17).Save(first); err != nil {
		t.Fatal(err)
	}
	if err := nnue.New(23).Save(filepath.Join(dir, "c.nnue")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(first)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-1] ^= 1 // valid header and length, invalid checksum
	corrupt := filepath.Join(dir, "a.nnue")
	if err := os.WriteFile(corrupt, data, 0600); err != nil {
		t.Fatal(err)
	}
	m, path := findEvalFile(dir, "")
	if path != first || m == nil || m.Seed != 17 {
		t.Fatalf("expected first valid checkpoint %s, got %s", first, path)
	}
	if m, _ := findEvalFile(dir, nnue.Heavy); m != nil {
		t.Fatal("auto-selection ignored the requested architecture")
	}
	if _, _, err := loadEvalFile(corrupt, ""); err == nil {
		t.Fatal("explicitly selected corrupt checkpoint did not return an error")
	}
}
