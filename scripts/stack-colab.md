# 三层残差网络：Colab / Linux x86-64

`stack-linux-amd64.zip` 包含 CPU 版 `train`、`match`、单组训练脚本和 400,000 局的 K4Residual 起点。解压后可直接运行。S、L 是架构编号；权重改名后仍可用 `Network=auto` 加载。

| 输入 | 约 50 万参数，从零起训 | 约 300 万参数，从 40 万局分叉 |
|---|---|---|
| 行棋方 | S1 | L1 |
| 行棋方 + 对手 | S2 | L2 |
| 双方 + 对应通道的乘积 | S3 | L3 |

## 在 Colab 上跑一组

将 ZIP 上传至 Google Drive 的“我的云端硬盘”根目录，选 CPU 运行时。第一个单元挂载云盘：

```python
from google.colab import drive
drive.mount('/content/drive')
```

第二个单元解压到本地，检查点和日志存到云盘。要试其他组，只改最后一行的 `L2`。

```bash
%%bash
set -e
drive=/content/drive/MyDrive
unzip -oq "$drive/stack-linux-amd64.zip" -d /content/stack
cd /content/stack
chmod +x bin/train bin/match
bash scripts/train-stack.sh L2 2000 "$drive/stack-runs"
```

**第二个参数是自起点累计要训练的局数。** `2000` 对应 S 系列的第 2,000 局、L 系列的第 402,000 局。重连后重新运行两个单元，脚本会从该组最新存档补到目标，已完成则跳过。想再加 2,000 局，改成 `4000`。不要同时写同一组目录。

## 普通 Linux 和分组对照

在解压目录执行。以下命令各自独立，`K4Residual` 是 L 组的同局数续训对照。

```bash
chmod +x bin/train bin/match
THREADS=4 bash scripts/train-stack.sh S2 2000 runs/stack
THREADS=4 bash scripts/train-stack.sh L2 2000 runs/stack
THREADS=4 bash scripts/train-stack.sh K4Residual 2000 runs/stack
```

- **公用设置**：seed 5668，批量 20，`nmp`，深度上限 3，每步最多 1,000 节点；每 1,000 局及到达目标时存档。线程数默认取可用 CPU 数，最多 20。只学习完赛的胜、和、负。
- **S**：随机初始化，全网学习率 0.003，全局探索率 0.2。**L 和对照**：从整 40 万局续训，基础学习率 0.0003，8 个候选开局，前 16 个半回合探索率 0.05。L 额外王区通道、三层隐藏层、修正输出学习率分别为 0.0006、0.0015、0.0006。这些是试验起点。
- 每组各存一份 `train.log`，例如 `runs/stack/l2/train.log`。`grad-rms` 是隐藏层激活前梯度的均方根，`clipped` 是激活落在 0 或 1 的比例，`quantized-changed` 统计自上次存档或启动以来量化值变化的权重数。修改训练方案时请用新目录。

上面 L2 和对照都完成后，先做等节点换色赛，再用同一批独立对局比较预测损失。Colab 需在 `%%bash` 单元中先 `cd /content/stack`，把 `root` 换成 `/content/drive/MyDrive/stack-runs`。

```bash
root=runs/stack
a="$root/l2/l2-00402000.nnue"
b="$root/k4residual/k4residual-00402000.nnue"
bin/match -a "$a" -b "$b" -pairs 64 -seed 23001 -search-a nmp -search-b nmp -nodes 3000 -threads 4
bin/match -a checkpoints/chinchilla-gen1/k4residual-00400000.nnue \
  -holdout 64 -seed 23002 -search-a nmp -nodes 3000 -threads 4 "$a" "$b"
```

把 `-nodes 3000` 换成 `-movetime 3ms` 可做等时间换色赛。独立损失越低，代表对这批比赛结果的预测越好；`deep correction off` 表示在同一检查点上关闭三层修正分支。
