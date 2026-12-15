# K4ResDeep 续训：Colab / Linux x86-64

这里的 `train` 和 `match` 是 Linux x86-64 CPU 程序，启动时自动选用支持的 SIMD 指令。无需安装 Go、GPU 驱动或 Python 依赖。权重可在新版 Windows 引擎中直接使用。

## 在 Colab 上运行

把 `k4resdeep-linux-amd64.zip` 上传到 Google Drive 的“我的云端硬盘”根目录，选择 CPU 运行时。第一个代码单元挂载云盘：

```python
from google.colab import drive
drive.mount('/content/drive')
```

第二个代码单元解压到本地，检查点和日志写到云盘。恢复时运行同样两个单元，使用相同的输出目录。

```bash
%%bash
set -e
drive=/content/drive/MyDrive
unzip -oq "$drive/k4resdeep-linux-amd64.zip" -d /content/resdeep
cd /content/resdeep
chmod +x bin/train bin/match
bash scripts/compare-resdeep.sh full "$drive/k4resdeep-full"
```

在普通 Linux 上，解压后进入包含 `bin/` 的目录，执行 `chmod +x bin/train bin/match` 和 `bash scripts/compare-resdeep.sh full runs/k4resdeep-full`。输出目录要放在持久存储上。`THREADS=4 bash ...` 可指定并行度；默认取可用 CPU 数，上限 20。批量固定为 20，改变 worker 数不会改变确定性自对弈。

## 分开跑四组

第三个参数可以是 `k4residual`、`k4resdeep16`、`k4resdeep32`、`k4resdeep64` 中的一个，只训练该组；也可以用 `train` 只训练全部四组。每个分支使用独立子目录。若使用不同平台，请将四个子目录汇集到同一个输出目录，再在同一台空闲机器上运行 `compare`。不要让两个进程同时写同一个分支。

```bash
bash scripts/compare-resdeep.sh full runs/k4resdeep-full k4resdeep32
# 四组都完成后：
bash scripts/compare-resdeep.sh full runs/k4resdeep-full compare
```

## 方案与结果

- `full`：从整 40 万局开始，每组加训 10 万局，`nmp` 深度上限 6、每步最多 10,000 节点。每 2,000 局存档（四组合计约 1.33 GiB），每 1 万局评测。默认顺序为每个阶段训完四组再评测。
- `pilot`：同一起点，每组加训 2,000 局，深度上限 3、每步最多 1,000 节点，1,000 局存档一次。请使用独立目录 `runs/k4resdeep-pilot`。
- 两个方案共用原检查点的 seed 5668，学习率 0.0003、8 个候选开局，探索率 0.05、限开局后前 16 个半回合。训练标签仅为真实对局胜、和、负。重跑自动跳过已存档的训练段及已完成的比赛；使用新目录可从头再跑。
- `eval-局数/` 内 `*-nodes.log` 和 `*-time.log` 是每步 3,000 节点和 3 ms 的换色赛。原架构续训组对 40 万局起点，三种深层网各对同局数的原架构续训组。各阶段使用相同的组间开局，封顶按和计。短测 256 对，长测中间阶段 128 对、最终 512 对。`A vs B` 是文件名左侧相对右侧的 Elo 估计及保守区间。等时间结果依赖机器和负载。
- `holdout.log` 是起点网络用独立 seed 23002 自弈 384 局的冻结交叉熵。所有模型评估相同局面；封顶局剔除，按局面加权，越低越好。`deep correction off` 仅屏蔽该检查点的新增分支，保留共同训练过的其他权重。它衡量对这批对局赛果的预测能力，不等同于棋力。
