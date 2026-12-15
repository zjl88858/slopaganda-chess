package main

import (
	"os/exec"
	"syscall"
)

func isolateOpponentConsole(cmd *exec.Cmd) {
	// Some engines write directly to CONOUT$, bypassing redirected streams.
	// Start without an attached console, keeping the UCI pipes intact.
	const createNoWindow = 0x08000000
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: createNoWindow}
}
