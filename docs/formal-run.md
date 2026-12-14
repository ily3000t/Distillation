# 4.3.4 · 正式 PPO 协议与复现

从本阶段起，正式实验的 45 秒任务超时按 `terminated` 处理。超时仍计失败，原始惩罚仍为 −8，末端不延续价值估计。新实验使用 [formal_ppo](../scripts/formal_ppo.py) 和 [formal.json](../configs/weaving/formal.json)。旧的环境默认行为和训练入口保持原样，供历史复现。正式运行请勿直接调用旧版训练脚本。

## 数据来源与隔离

| 来源 | 超时语义 | 网络宽度 | 训练条数 | 用途 |
| --- | --- | --- | ---: | --- |
| budget-v1 | truncated | 16、32、64、112、256 | 15 | 历史协议对照 |
| budget-v1 | terminated | 16、112 | 6 | 复用已有正式组 |
| formal-v1 | terminated | 32、64、256 | 9 | 本阶段补充 |

每条 PPO 训练从零开始，actor 和 critic 各有两层同宽 Tanh 网络。沿用 44 维观测、9 个动作、原奖励和安全约束。每个训练块含 A、B 各 6 个回合，Easy、Medium、L500 各占六分之一，Hard 占二分之一。Extreme 仅在开发评估中出现。完整任务要求在 45 秒内进入正确目标道路并继续行驶至少 50 米。

每条连续训练共 262,144 个决策步。每 1,024 步完成一轮 PPO 更新，每 8,192 步保存完整状态和推理权重。密集面板 dense 使用 20400–20415 共 16 个交通种子。另在 65,536、131,072、262,144 步使用 confirm 的 20500–20599 共 100 个交通种子。两个面板均覆盖 Hard、Extreme 和 A、B 四种组合。预设主结果为末次 confirm。两个面板均为开发数据，测试范围 40000–49999 保持封存。

## 启动

在仓库根目录使用 Python 3.10.16、SUMO 1.22.0，配置 SUMO_HOME 和 netconvert。下列 PowerShell 命令假定项目环境已激活。仅在新环境安装依赖。每个终端都使用下列线程配置，启动时需要干净的 Git 工作区。若无历史目录，先按[上阶段指南](budget-run.md)的正式命令生成并验证 budget-v1，无需重建更早的非连续加倍训练。

```powershell
python -m pip install -r requirements-budget.txt
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
python -m unittest discover -s tests
python -u -m scripts.formal_ppo train --supplement --run formal-v1 --workers 9
```

训练写出 `runs/weaving/formal-v1/train-*.json` 后，在第二个终端启动验证。也可在训练完成后验证。训练和验证各有一个独占锁，机器资源不足时可降低并行数。

```powershell
python -u -m scripts.formal_ppo validate --run formal-v1 --workers 9 --watch
```

用 `Get-Content -Raw runs/weaving/formal-v1/status.json` 查看各模型进度。`paired_through` 是所有新增模型均已完成的共同验证步数。TensorBoard 事件目录分别为 `runs/weaving/formal-v1/tb` 和 `runs/weaving/budget-v1/tb`。查看新组可在独立终端运行下列命令。

```powershell
python -m tensorboard.main --host 127.0.0.1 --port 6007 --logdir runs/weaving/formal-v1/tb
```

若沿用本机 verify-env 且网页入口缺少 pkg_resources，按上阶段指南为显示进程单独设置 tb-compat。中断时，在原训练进程结束后使用同一训练命令加 `--resume`。验证中断后按原验证命令重启。省略训练的 `--supplement` 会在新运行目录创建正式五种宽度的全新训练。本阶段只执行补充模式，下列合并分析命令也专用于补充模式。

## 核查与报告

```powershell
python -m scripts.formal_ppo verify --run formal-v1
python -u -m scripts.report_formal --run formal-v1 --out formal-report-v1 --through 262144
python -m scripts.benchmark_formal --run formal-v1 --out formal-latency-v1
python -m scripts.plot_formal runs/weaving/formal-report-v1 runs/weaving/formal-figure-v3
```

汇总和测速使用新目录名。中期报告可指定 `--through 65536` 或 `--through 131072`。正式报告核验新旧实验的训练源码、环境版本、路网结构、模型和推理权重摘要、训练流、初始观测和交通状态、逐回合指标及两种协议首次超时之前和当次的配对记录。验证进程退出后再测单线程 CPU 推理时间。权重、事件、计时明细和原始回合数据均留在本地忽略目录。

模型路径为 `runs/weaving/formal-v1/models/terminated-<宽度>-<种子>/<九位步数>/ppo.zip`，独立推理权重为同目录的 `actor.pt`。16 和 112 的相应目录在 `budget-v1`。仅用仓库内小型汇总即可重绘，绘图环境为 Matplotlib 3.10.9。

```powershell
python -m scripts.plot_formal docs/formal runs/weaving/formal-redraw
```

短程自检使用独立种子，不纳入结果。

```powershell
python -u -m scripts.formal_ppo train --run formal-smoke-v1 --smoke --supplement --until 256
python -u -m scripts.formal_ppo train --run formal-smoke-v1 --smoke --supplement --resume
python -u -m scripts.formal_ppo validate --run formal-smoke-v1 --watch
python -u -m scripts.formal_ppo verify --run formal-smoke-v1
```

## 后续扩展约束

[learner_plan](../weaving/formal.py) 为每个训练种子生成独立的交通分区，11 对应 [100000, 200000)、22 对应 [200000, 300000)、33 对应 [300000, 400000)。扩种子时建立新版本配置，显式登记不与已有训练和保留范围重叠的区间，沿用相同的单种子映射。不能用扩大后的种子列表重新等分历史区间。4.3.4 的统计面板固定为原三种子，扩展时统计代码也应按单种子映射核对训练流。
