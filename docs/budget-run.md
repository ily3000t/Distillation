# 阶段 4.3.2–4.3.3 · 连续 PPO 训练、断点与配对验证

[预算协议](../configs/weaving/budget.json) · [原始 PPO 参数](../configs/weaving/ppo.json) · [历史曲线](ppo-history.md) · [超时对照](timeout.md)

## 固定设计

每条训练从零开始，先后经过 65,536、131,072 和 262,144 个决策步。三个预算共享同一条轨迹，不能把它们当作三次独立重复。原始组使用 16、32、64、112、256 的两层同宽网络，有限时域对照只使用 16 和 112。训练种子固定为 11、22、33。保存的是更新后的完整策略、价值网络与优化器，同时导出确定性驾驶用的 actor。

沿用 4.3 的任务、车流生成、观测、安全设置、45 秒和 50 米成功条件、奖励与恒定学习率。只在有限时域组将超时改成 `terminated`。每个完整回合计入结束所在的训练窗口，原始回报不含 SB3 的超时价值修正。每 1,024 步完成一轮 PPO 更新，每 8,192 步发布一个检查点。每个检查点的验证使用独立进程和贪心动作。

| 验证集 | 交通种子（含端点） | 每个检查点的回合数 | 用途 |
| --- | --- | ---: | --- |
| dense | 20400–20415 | 64 | 每 8,192 步观察趋势，共 32 点 |
| confirm | 20500–20599 | 400 | 三个固定预算点的独立复核 |

每个交通种子都跑 Hard 和 Extreme 的入口 A、出口 B 四个条件。验证集全部属于开发数据，正式测试集 40000–49999 仍封存。Extreme 的反馈已用于研究分析，不能再将其宣称为从未查看的测试分布。密集曲线反复使用同一批种子，每组每个任务只有 16 个交通种子，不按曲线峰值选教师。两套验证数据分别汇总，不相加成一个更大的估计量。

## 复现

在仓库根目录使用 Python 3.10 和 SUMO 1.22.0，配置好 `SUMO_HOME` 与 `netconvert`。下列 PowerShell 命令假定当前环境的 `python` 已激活。安装依赖后先完成测试，训练与验证启动时都需要干净的 Git 工作区。

```powershell
python -m pip install -r requirements-budget.txt
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
python -m unittest discover -s tests
python -m scripts.train_budget --run budget-v1 --workers 21
```

正式训练写出 `runs/weaving/budget-v1/manifest.json` 和 `training-*.json` 后，在第二个终端使用同样的环境变量启动验证。它也能在训练结束后单独执行。第三个终端只负责本机可视化。机器资源有限时可降低两个进程池的并行数，配对样本和训练预算不变。

```powershell
python -m scripts.validate_budget --run budget-v1 --workers 6 --watch
python -m tensorboard.main --host 127.0.0.1 --port 6006 --logdir runs/weaving/budget-v1/tb --reload_interval 15
```

这台机器已在项目的 `artifacts/verify-env` 运行训练。若沿用该环境且仍是 setuptools 84，可在显示曲线的终端先执行 `$env:PYTHONPATH=(Resolve-Path .\artifacts\tb-compat).Path`，再运行上面的 TensorBoard 命令。本次用该独立目录提供 setuptools 80.9.0。全新环境按依赖清单安装即可。

打开 [TensorBoard](http://127.0.0.1:6006/)，把平滑系数设为 0 可读原始点。每条运行名为“超时语义-宽度-训练种子”。`models/all/total_reward` 与 `models/all/success` 展示训练窗口，`models/A` 和 `models/B` 分任务，`ppo/approx_kl`、`ppo/value_loss`、`ppo/entropy_loss` 等展示优化过程。`validation/dense/extreme/B/success` 和 `validation/confirm/extreme/B/success` 分别展示出口趋势和固定预算复核，成功率是 0–1 的比例。训练开头的首个检查点需完成 8 次更新后才会出现。

```powershell
Get-Content -Raw runs/weaving/budget-v1/status.json
```

`trained` 和 `validated` 按模型记录进度，`paired_through` 是全部模型完成配对的最大共同步数。`attempts` 是验证回合总数。`complete` 对本次指定的目标预算生效。训练和验证各有一个独占锁，同一运行请勿重复启动同一服务。已存在的运行目录不会被新实验覆盖。

## 断点、续训和加长预算

训练中断后使用原运行名加 `--resume`。验证中断后按原命令重启，已发布验证会先校验文件摘要并重建 TensorBoard 事件。省略 `--watch` 可只补齐当前已有模型。举例将全部训练从 262,144 步延长到 524,288 步时，两个进程都要指定同一目标。

```powershell
python -m scripts.train_budget --run budget-v1 --workers 21 --resume --until 524288
python -m scripts.validate_budget --run budget-v1 --workers 6 --watch --until 524288
```

续训会核对训练配置、源码、依赖版本、SUMO 路网、检查点连续性与文件摘要。换行符仅在文本源码的校验中归一化。每个检查点先写入临时目录，全部写完后再重命名发布。中断时最多重算未发布的窗口。`--until` 必须对齐检查点，不能回退到更小预算。加长后每 65,536 步增加一次 confirm 复核，原三预算报告不自动纳入这些新点。

加载时恢复策略和优化器，按照已使用的训练车流数量定位当前回合，在 SUMO 中重放未结束的动作前缀，校验轨迹、最后观测和回合边界，再恢复 Python、NumPy、PyTorch、Gymnasium 与动作空间随机状态。重放不会产生新的训练样本。仅适用于本协议、相同环境和受信任的本地检查点。旧版 256 加倍训练重置过随机数和回合，保留在历史报告中。

短程自检使用独立的训练和验证交通种子，缩小了 rollout 和更新次数，不能拿来评价驾驶能力。

```powershell
python -m scripts.train_budget --run budget-smoke-v3 --smoke --workers 7 --until 256
python -m scripts.train_budget --run budget-smoke-v3 --smoke --workers 7 --resume
python -m scripts.validate_budget --run budget-smoke-v3 --workers 6 --watch
python -m scripts.train_budget --run budget-smoke-v3 --smoke --workers 2 --resume --until 1024
python -m scripts.validate_budget --run budget-smoke-v3 --workers 2 --until 1024
```

## 汇总和核对

```powershell
python -m scripts.audit_budget_prefix --run budget-v1 --out budget-prefix-v1
python -m scripts.verify_budget --run budget-v1 --step 262144 --out budget-readback-v1
python -m scripts.report_budget --run budget-v1 --through 262144 --out budget-report-v1
python -m scripts.plot_budget runs/weaving/budget-report-v1 runs/weaving/budget-figure-v1
```

第一条需要同机保留 `ppo-pilot-v1`、`capacity-3seed-v1` 和 `finite-v1` 的旧日志与权重。第二条逐一加载 21 个模型、重建回合、验证随机状态和推理权重，不进行更新。除第一条以外，其他命令都不依赖旧实验。中途可将 `--through` 换成已完整验证的 65536 或 131072，使用新的输出目录。绘制整组曲线要求 32 个点齐全。直接重绘可使用仓库中的小型汇总，绘图环境使用 Matplotlib 3.10.9。

```powershell
python -m scripts.plot_budget docs/budget runs/weaving/budget-redraw
```

初次训练、每次续训和验证调用分别记录 Git SHA、命令、环境以及配置或原清单哈希。逐回合日志、原始模型、轨迹和事件文件仅放在忽略目录。每个模型的完整存档位于 `models/<运行名>/<九位步数>/ppo.zip`，推理权重为同目录的 `actor.pt`，例如 `models/truncated-16-11/000262144/actor.pt`。
