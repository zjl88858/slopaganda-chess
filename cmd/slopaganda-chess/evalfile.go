package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"slopaganda-chess/internal/nnue"
)

const autoEvalFile = "<auto>"

// ReadDir orders entries by name. Ignore unreadable, corrupt or incompatible
// files and return the validated model so the caller needn't load it twice.
func findEvalFile(dir string, arch nnue.Architecture) (*nnue.Model, string) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, ""
	}
	for _, entry := range entries {
		if !strings.EqualFold(filepath.Ext(entry.Name()), ".nnue") {
			continue
		}
		path := filepath.Join(dir, entry.Name())
		stat, err := os.Stat(path)
		if err != nil || !stat.Mode().IsRegular() {
			continue
		}
		m, err := nnue.Load(path)
		if err == nil && (arch == "" || m.Architecture() == arch) {
			return m, path
		}
	}
	return nil, ""
}

func loadEvalFile(file string, arch nnue.Architecture) (*nnue.Model, string, error) {
	switch file {
	case autoEvalFile:
		if m, path := findEvalFile(".", arch); m != nil {
			return m, path, nil
		}
		// A GUI can launch the engine with a different working directory.
		if exe, err := os.Executable(); err == nil {
			dir := filepath.Dir(exe)
			if cwd, _ := os.Getwd(); cwd != dir {
				if m, path := findEvalFile(dir, arch); m != nil {
					return m, path, nil
				}
			}
		}
	case "<random>":
		// Explicit opt-out, even when there are weights next to the engine.
	default:
		m, err := nnue.Load(file)
		if err != nil {
			return nil, file, err
		}
		if arch != "" && m.Architecture() != arch {
			return nil, file, fmt.Errorf("EvalFile contains %s; Network is set to %s", m.Architecture(), arch)
		}
		return m, file, nil
	}
	if arch == "" {
		arch = nnue.Mini
	}
	return nnue.NewModel(arch, 1), "<random>", nil
}
