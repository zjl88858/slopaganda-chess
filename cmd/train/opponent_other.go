//go:build !windows

package main

import "os/exec"

func isolateOpponentConsole(*exec.Cmd) {}
