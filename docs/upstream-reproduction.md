# 阶段 1 · 上游复现

两个实验分别核对策略蒸馏算法与 SUMO 闭环评估。Hopper 的分数是累计环境奖励，DAROM 的主要指标是自车成功到达率。二者使用各自的原始任务和评价标准。

## 安装与运行

在仓库根目录使用 Python 3.10 和 SUMO 1.22.0。让 `SUMO_HOME` 指向包含 `bin` 和 `tools` 的 SUMO 目录。以下为 PowerShell 命令。首次运行需要访问 GitHub 的 codeload 服务，脚本按配置中的提交号下载源码并核验归档。后续运行可以使用本地缓存。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-upstream.txt
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe scripts/repro_hopper.py --smoke --run smoke
.\.venv\Scripts\python.exe scripts/repro_darom.py --smoke --run smoke
```

正式运行时使用干净的 Git 工作区，每次分配一个新的运行名。`--workers` 可以降低 Hopper 同时运行的训练种子数。机器的内存有限时可设为 1。

```powershell
.\.venv\Scripts\python.exe scripts/repro_hopper.py --run hopper-full
.\.venv\Scripts\python.exe scripts/repro_darom.py --run hard-uniform
.\.venv\Scripts\python.exe scripts/summarize_upstream.py --hopper hopper-full --darom hard-uniform
```

`runs/<任务>/<运行名>/manifest.json` 保存代码 SHA、上游 SHA、解析配置、随机种子、命令和环境版本。Hopper 的每个种子目录包含参数权重、归一化统计、训练进度与独立评估成绩。DAROM 的每组 JSONL 包含每个回合的种子、终止原因和指标。汇总脚本检查预算、回合数、种子和结果的一致性，在各运行目录写入 `validated.json`。运行目录及 `artifacts/upstream/` 内的代码、权重和原始文件均由 Git 忽略。

## Hopper-v4 小学生实验

以论文附录 A.2、A.3 和表 5 为对照。使用上游 `sb3_distill` 的 TeacherDistill、StudentDistill 和 ProximalPolicyDistillation。在每个种子上独立训练一个 PPO 教师，三个学生共用该教师的冻结权重与归一化统计。教师驱动方法从教师的访问状态学习，学生驱动方法在学生访问的状态上学习，两者都蒸馏策略和价值函数。PPD 使用前向 KL 和 PPO 更新。 [论文](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) · [锁定源码](https://github.com/spiglerg/sb3_distill/tree/e82ff6b10259aad6ccc12eba83bbbdba62fb31aa) · [配置](../configs/upstream/hopper.json)

| 设置 | 复现取值 |
| --- | --- |
| 训练种子 | 100、200、300、400、500 |
| 教师 | 两层各 256 个单元，ReLU，1,000 万步，每个环境每轮采样 256 步 |
| 学生 | 两层分别为 128 和 64 个单元，ReLU，各 200 万步。TD 和 SD 每轮 5 步，PPD 每轮 64 步 |
| 优化 | 18 个环境，折扣 0.995，GAE 系数 0.9，学习率 0.0003。PPO 和 PPD 各轮更新 4 遍，批量 512。PPD 最后一批 128 条 |
| 评估 | 独立环境、确定性动作、原始回报。训练约每 20% 进度评估 5 回合，每个最终模型评估 50 回合。起始评估种子为训练种子加 10,000 |

作者未提供完整的 Hopper 训练入口。复现使用 SB3 的同步向量环境、各自独立的策略与价值网络、统一学习率，PPD 蒸馏系数取官方代码默认值 1。每次完成整个采样批次后停止。部署参数量按确定性动作均值所需的网络统计，排除价值网络和训练时的对数标准差。

### 最终回报与压缩效果

主实验完成 80,025,660 个训练环境步和 1,000 个最终评估回合。每个教师训练 10,003,968 步，TD 和 SD 各 2,000,070 步，PPD 为 2,001,024 步。先对每个种子的 50 个独立回合求均值，再计算 5 个训练种子的均值和样本标准差。保留率先用每个学生除以同种子教师的均值，再对 5 个比值取平均。

| 策略 | 本次平均回报 ± 种子间标准差 | 论文表 5 | 配对保留率 | 部署参数量 |
| --- | ---: | ---: | ---: | ---: |
| PPO 教师 | 3,463.91 ± 199.42 | 2,510 | 100% | 69,635 |
| Teacher-distill（TD） | 3,430.79 ± 138.15 | 2,451 | 99.13% | 9,987 |
| Student-distill（SD） | 3,484.25 ± 136.27 | 2,521 | 100.70% | 9,987 |
| PPD | 3,445.76 ± 88.34 | 2,501 | 99.65% | 9,987 |

三个小模型均减少了 85.66% 的确定性动作网络参数。论文附录把 MuJoCo 小网络概括为约四分之一。本次按附录指定层宽构建，Hopper 的输入维度为 11，动作维度为 3，实测部署参数比为 14.34%。 [论文附录 A.3 和表 5](https://spigler.net/giacomo/files/spigler_tmlr25.pdf)

| 训练种子 | 教师 | TD | SD | PPD |
| --- | ---: | ---: | ---: | ---: |
| 100 | 3,428.16 | 3,347.97 | 3,433.81 | 3,403.61 |
| 200 | 3,390.29 | 3,363.52 | 3,364.45 | 3,351.72 |
| 300 | 3,192.02 | 3,292.29 | 3,385.95 | 3,394.55 |
| 400 | 3,708.28 | 3,620.50 | 3,694.89 | 3,525.06 |
| 500 | 3,600.77 | 3,529.70 | 3,542.16 | 3,553.86 |

三个学生的平均回报排序与原论文 Hopper 小学生列一致。SD 在 5 个种子上都超过了 TD。SD 相比 PPD 平均高 38.49 分，在 3 个种子上领先，其中种子 400 单独贡献了 169.84 分的配对差值。PPD 在种子 300 和 500 上领先，最终回报的种子间标准差最小。样本只覆盖一个连续控制任务，方法在 SUMO 上的排序需要重新测量。

本次教师均值比表 5 高 953.91 分，三个学生的绝对回报也整体偏高。复现支持学生相对教师保留大部分回报、以及本任务的平均排序。绝对分值有明显偏差，现有材料无法把差异归因于单个配置。可核查的实现选择包括 MuJoCo 3.3.7、Gymnasium 1.2.2、SB3 2.7.1、VecNormalize 的折扣及冻结方式和独立评估种子。 [原论文表 5](https://spigler.net/giacomo/files/spigler_tmlr25.pdf)

### 学习曲线检查

每列取该训练进度附近的检查点，先按每个模型 5 回合取均值，再对 5 个种子平均。末列使用上述 50 回合的最终评估。教师和学生的训练预算不同。

| 策略 | 20% | 40% | 60% | 80% | 最终 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 教师 | 2,710.99 | 3,471.06 | 3,328.47 | 3,523.53 | 3,463.91 |
| TD | 1,855.12 | 3,262.62 | 3,129.29 | 3,213.10 | 3,430.79 |
| SD | 3,086.94 | 3,448.64 | 3,406.41 | 3,407.32 | 3,484.25 |
| PPD | 2,501.21 | 3,367.87 | 3,081.64 | 3,490.96 | 3,445.76 |

约 40 万步时 SD 已达到 3,086.94，TD 为 1,855.12。约 80 万步时三者都超过 3,200。PPD 在约 160 万步时高于另外两组。论文图 6 汇总多个任务，图 10 展示大网络学生的逐环境曲线，本表单独检查小网络 Hopper 的学习过程。 [论文附录 B](https://spigler.net/giacomo/files/spigler_tmlr25.pdf)

主运行命令为 `python scripts/repro_hopper.py --run paper-01`，提交为 `6d893e35ed9bc9eec3098d110257af5a98d90159`。上游 TeacherDistill 在采样时临时将策略换成教师，首轮 TD 中途评估误用了教师。已经修正采样回调，并在提交 `94e030c604d43737634e98745182168fb09a1f58` 用相同教师、相同参数及随机种子重跑 TD。以下命令用于复核首轮数据，首轮所有 250 个 TD 最终回合得分与重跑逐一相同。上表的 TD 中途分数来自修正后的重跑。当前版本直接运行即可得到学生曲线。

```powershell
.\.venv\Scripts\python.exe scripts/repro_hopper.py --teacher-run paper-01 --students td --run td-curves
.\.venv\Scripts\python.exe scripts/summarize_upstream.py --hopper paper-01 --td-replay td-curves --darom hard-uniform-01
```

## DAROM-GRU 高密度匝道评估

本次使用公开的 `GRU-uniform-delay_best.zip`。权重元数据记载 9,100,000 步，项目页描述的训练预算为 7,000,000 步。评估复用作者的环境、延迟包装器、GRU 编码器、SAC 决策和安全控制器。默认路由与 `mergingP_hard.rou.xml` 的 SHA-256 相同。延迟在 0 至 20 个仿真步间均匀采样，步长 0.1 秒。 [论文表 III、V](https://arxiv.org/html/2403.11852v5) · [项目页](https://amin-tabrizian.github.io/DAROM/) · [锁定源码](https://github.com/amin-tabrizian/DAROM/tree/6dadb355a8a5dd3fc4ee092454a7b425d90afee4) · [配置和权重校验值](../configs/upstream/darom.json)

上游脚本将作者的 Linux 目录写入启动参数，使用 SUMO 的 `--random`，默认延迟为 bursty，循环 501 次。本项目按论文选择 uniform 和每组 500 回合，将路径改为本地缓存路径，Python、NumPy、PyTorch 和 SUMO 的回合种子均取组种子 × 10,000 加从零开始的回合序号。三组评估使用同一份公开权重，反映场景抽样的差异。默认采用 libsumo 1.22.0，原始 TraCI 入口可通过 `--backend traci` 运行。种子 420000 和 420001 的两种接口返回了字节一致的逐回合指标。

| 评估组 | 到达 / 回合数 | 自车碰撞 | 紧急停车 | 超时 | 平均回报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 499 / 500 | 0 | 1 | 0 | 179.63 |
| 43 | 500 / 500 | 0 | 0 | 0 | 180.12 |
| 44 | 500 / 500 | 0 | 0 | 0 | 180.07 |
| 合计 | 1,499 / 1,500 | 0 | 1 | 0 | 179.94 |

成功率为 99.93%，对照论文的 99.80%，差 0.13 个百分点。平均回报比论文的 179.68 高 0.26。平均速度为 29.30 m/s，论文为 29.53 m/s。有符号平均 jerk 为 −0.147 m/s³，论文为 −0.02 m/s³，舒适性统计存在差异。上游终止标签为 `Arrived` 时计入成功。唯一失败的回合种子为 420286，标签为 `Emergency Stopping`。 [论文表 III](https://arxiv.org/html/2403.11852v5)

运行使用提交 `d17eaa95dbff007ae07da775bd6a17fc6c604cd0`，命令为 `python scripts/repro_darom.py --run hard-uniform-01`。实验环境为 Windows x64、Python 3.10.16、PyTorch 2.5.1、SB3 2.7.1、Gymnasium 1.2.2、NumPy 2.2.6、Cloudpickle 3.1.2、SUMO 与 libsumo 1.22.0。

## 独立环境核对

在提交 `2376bb1aa543b88f22bce25265ff93e5ff96f2c4` 上，使用全新 Python 3.10 虚拟环境安装 [固定依赖](../requirements-upstream.txt)。`python scripts/repro_darom.py --run isolated-hard` 复跑了相同的 1,500 个场景，三份逐回合 JSONL 与首轮逐字节一致。两次运行共用场景，汇总只计一次。`python scripts/repro_hopper.py --smoke --run isolated` 的 20 个最终回合得分也与原环境短程验证逐一一致。

本机的 Windows 版 `eclipse-sumo==1.22.0` 安装包内部 WHEEL 标签为 `cp38-cp38-win_amd64`，因此 `pip check` 在 Python 3.10 下报告平台兼容性警告。实际加载的仿真器报告 SUMO 1.22.0，以上独立验证均通过。
