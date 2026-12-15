# slopaganda-chess

An AI Slop written in Go, exploring how far a state-of-the-art LLM can push a chess engine it leads entirely on its own, without outside help or human knowledge.

Supports CPU (Popcnt / AVX2 / AVX-VNNI / AVX512F / VNNI512), GPU (ONNX), and NPU (OpenVINO / VitisAI).

The NNUE is trained through self-play from completely random weights. The engine has no traditional evaluation, no external code references, no external games, and no teacher model.

Except for its required dependencies (such as ONNX, OpenVINO, VitisAI, EIGEN, and WixToolset), this project's code is open-sourced under the MIT-0 license.

### Current Version

V1.0.1 — Lead LLM: GPT-6.3 Astra

### Current Weights

Other than Mini, which serves as a proof of concept, the Preview weights are internal rolling weights. They are not published in the repository; contact the author to request them.

| Weight | Parameters | Total Training Games (All Passes) | CCRL Elo | Internal Elo |
|---|---:|---:|---:|---:|
| Capybara-Preview | 3.0M | 5,000 | N/A | -916.2 |
| Degu-Preview | 1.8M | 403,400 | N/A | +5.2 |
| Chinchilla-Preview | 1.8M | 400,600 | N/A | +43.7 |
| Hamster-Preview | 49.2K | 180,000 | N/A | 0 |
| Mini-Preview | 49.2K | 180,000 | N/A | 0 (Base) |

### Project Constraints

1. This project is led by an LLM, so breaking changes may occur whenever the lead LLM changes.
2. Pull requests are not accepted, but issues are welcome — I will forward them to the current lead LLM.
3. The network architecture and training hyperparameters are controlled by the lead LLM, so training contributions are not accepted. However, the training code is open source, and you are free to train your own weights however you like.

### Using the Engine

Download the engine archive from Releases and choose the CPU instruction set matching the latest one supported by your hardware. AVX2 works for most mainstream CPUs, while AMD Zen 4/5 can use VNNI512.

If your GPU supports DirectML, you can download the GPU build (in our current tests, it is no faster than CPU on Mini–Degu).

If your device has an NPU, you can download the OpenVINO / VitisAI build (in our current tests, it is very slow, so it is only recommended when you want to keep CPU usage as low as possible).

The engine uses the standard UCI protocol and works in mainstream UCI-capable GUIs.

For GPU/NPU, you need to set the `Backend` option after startup to switch away from the default CPU backend:

Switch to DirectML (GPU):

```uci
setoption name Backend value gpu
```

Switch to VitisAI (AMD NPU):

```uci
setoption name Backend value npu-amd
```

Switch to OpenVINO (Intel NPU):

```uci
setoption name Backend value npu-intel
```

On startup, the engine loads the `.nnue` weights in the current directory by default. To use specific weights, point the `EvalFile` option at the file:

```uci
setoption name EvalFile value /checkpoints/releaseweight-chinchilla-preview.nnue
```

Ponder and MultiPV are not supported yet (the current lead LLM hasn't thought of them, and I won't remind it). Only standard chess rules are supported; variants such as Chess960 are not.

### Training Weights

Run `train.exe`, for example:

```powershell
./bin/train.exe -arch Mini -seed 123 -depth 2 -threads 8 -batch-size 8 -games 128 -every 128 -explore 0.2 -lr 0.003 -out runs/demo
```

To continue training from existing weights:

```powershell
./bin/train.exe -resume runs/demo/net-00000128.nnue -depth 2 -threads 8 -batch-size 8 -games 128 -every 128 -explore 0.05 -lr 0.0006 -out runs/demo
```

Training against external engines is also supported:

```powershell
./bin/train.exe -resume runs/demo/net-00000128.nnue `
  -depth 2 -threads 8 -batch-size 8 -games 128 -every 128 `
  -opponent 'C:\BanksiaGUI\bsg-engines\stockfish_15.1_x64_bmi2.exe' -opponent-depth 2 -opponent-every 4 -out runs/mixed
```

For the full list of training options and supported `-arch` network architectures, see `-help`:

```powershell
./bin/train.exe -help
```

### Internal Matches

Run `match.exe`, for example:

```powershell
$a = 'runs/demo/net-00000256.nnue'
$b = 'runs/demo/net-00000128.nnue'

# Same search, different weights
.\bin\match.exe -a $a -b $b -search-a nmp -search-b nmp -nodes 3000 -pairs 64 -threads 8 -seed 12011

# Same weights, different search
.\bin\match.exe -a $a -b $a -search-a nmp -search-b exact -movetime 8ms -pairs 64 -threads 8 -seed 12011
```

### Network Architectures

The following architecture names are accepted by `train -arch` and the UCI `Network` option:

| Architecture | Trainable Parameters | Input & Readout |
|---|---:|---|
| `Mini` | 49,281 | `768 → 64 → 1` |
| `Heavy` | 1,579,137 | `768 → 2048 → 64 (grouped) → 1` |
| `HeavyK4` | 6,297,729 | Four independent `768 × 2048` tables with a shared grouped layer |
| `K4Compact` | 1,577,601 | Four independent `768 × 512` tables with a shared grouped layer |
| `K4Residual` | 1,775,745 | Heavy shared table + four `768 × 64` king-zone correction tables |
| `K4ResDeep16` | 1,776,801 | K4Residual + `64 → 16 → 1` |
| `K4ResDeep32` | 1,777,857 | K4Residual + `64 → 32 → 1` |
| `K4ResDeep64` | 1,779,969 | K4Residual + `64 → 64 → 1` |
| `S1` / `S2` / `S3` | 500,481 / 502,529 / 504,577 | 512-dim shared table + four `768 × 32` correction tables + three-layer residual |
| `L1` / `L2` / `L3` | 2,996,865 / 3,005,057 / 3,013,249 | 2,048-dim shared table + four `768 × 448` correction tables + three-layer residual |
