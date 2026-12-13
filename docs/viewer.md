# 单车闭环回放

在仓库根目录进入装有 [项目依赖](../requirements-upstream.txt) 的 Python 3.10 环境，检查 `sumo-gui --version` 和 `netconvert --version` 都是 1.22.0，并允许 TraCI 连接本机端口。此电脑可先执行 ` .\artifacts\verify-env\Scripts\Activate.ps1`，也可直接用该目录下的 python.exe。不要设置 LIBSUMO_AS_TRACI 或 LIBTRACI_AS_TRACI。

```powershell
python -m scripts.visualize_weaving `
  --model ppd `
  --train-seed 11 `
  --traffic-seed 30304 `
  --profile extreme `
  --task B
```

红色为自车。跳过预热后默认跟踪，目标为 1 倍速。窗口上方显示模型、车流、已用秒数、道路和连续车道号、速度及距分流点的距离。下方 a 为请求加速度（m/s²），lane 的 −1、0、+1 分别为向右、保持、向左。prev 是上一次请求的执行情况，invalid 为动作不允许，unfulfilled 为允许请求但未到达请求车道，changed 表示实际换道。return 为此前累计奖励。每 0.5 秒决策一次，实际执行仍受 SUMO 约束。终局和总奖励见控制台。

## 建议对照

```powershell
python -m scripts.visualize_weaving --model ppd_accel --train-seed 11 --traffic-seed 30304 --profile extreme --task B --speed 0.5 --no-track --hold
python -m scripts.visualize_weaving --model ppd --train-seed 33 --traffic-seed 30347 --speed 0.5
python -m scripts.visualize_weaving --model gap --profile hard --task A --speed 2
python -m scripts.visualize_weaving --headless
```

- 第一条可与默认命令对照。相同交通下原始 PPD 超时，纵向辅助 PPD 在 32.3 秒成功。第二条可观察原始 PPD 错过出口前的 1→2→1。A 从入口的 0 号车道汇入主线，B 从主线 1 号车道进入 0 号出口车道。
- `--model` 可用 small、w16、sd10、ppd，以及 sd10、ppd 的 _accel、_lane、_shuffle 变体。学习模型选择 11、22、33。规则 gap、eager、late、hold 无需权重。极端、困难、中等、简单分别为 extreme、hard、medium、easy，也可用 L200、L250、L300、L400、L500、L600。
- `--speed` 需为正数，实际速度受 TraCI 和绘制性能限制。`--no-track` 查看全段，`--snapshot` 保存首帧，`--hold` 在终局等待控制台回车。中途可在控制台按 Ctrl+C。
- 默认从 `runs/weaving/aux-eval-v1` 的 manifest.json、selection.json 和对应子目录 actor.pt 加载，核对环境和权重摘要。不同的本地评估目录名可用 `--evaluated` 指定。权重未进 Git，换机器需先按[阶段 4.2](auxiliary.md)复现或复制对应文件。没有权重可先用 gap。
- 每次需要干净的 Git 工作区。运行记录位于 `runs/weaving/view-*`，可用 `--run` 指定新目录名。manifest.json 记录版本、命令、种子、选择、终局和轨迹 SHA-256，decisions.jsonl 保留每步分项。以相同参数加 `--headless` 可核对 libsumo 的轨迹摘要，含初始观测、逐步动作、后续观测和奖励。训练仍默认用 libsumo。
