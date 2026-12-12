# SUMO 自动驾驶策略蒸馏研究路线图

调研日期为 2026 年 12 月 12 日。已核对下列论文、仓库和公开训练或评估入口。运行验证安排在复现阶段。

## 统一闭环任务

在 SUMO 的连续辅助车道式出入口匝道上控制一辆自车，任务 A 从入口并入主线，任务 B 从主线驶入出口。教师和学生共用 44 维局部观测及 9 个离散动作。训练较宽的 PPO MLP 教师，并在同一任务上对比参数更少的 MLP 学生。学生推理只需 actor，初始压缩目标为教师 actor 参数量的约四分之一，最终以实测参数量为准。

[阶段 1 的 DAROM 上游评估](upstream-reproduction.md)在原场景达到 1,499 / 1,500，保留为独立复现记录。[阶段 2 的双任务校准](weaving.md)使用 libsumo 与 Gymnasium，在同一路网中改变交织长度、车流需求和驾驶风格。后续在此协议下重新训练教师和学生，优先验证 Hard 的区分度，同时监测 Extreme 的超时率。 [DAROM 项目页](https://amin-tabrizian.github.io/DAROM/) · [SUMO TraCI 车辆控制](https://sumo.dlr.de/docs/TraCI/Change_Vehicle_State.html)

## 论文与代码

| 论文 | 实验环境与用途 | 来源 |
| --- | --- | --- |
| Spigler，Proximal Policy Distillation，TMLR 2025 | Atari、MuJoCo、Procgen。官方 SB3 扩展包含 Teacher-distill、Student-distill 和 PPD。以 MuJoCo Hopper 做一项原任务复现。仓库附带的现成示例使用 Atari 和更大的学生，Hopper 压缩实验需按论文附录配置。 | [论文](https://spigler.net/giacomo/files/spigler_tmlr25.pdf) · [官方代码](https://github.com/spiglerg/sb3_distill) |
| Tabrizian 等，DAROM，IEEE Internet of Things Journal 2026 | SUMO 单车匝道。仓库列出路网、三档车流、Gymnasium 环境以及训练、评估脚本和预训练权重。适合先做上游闭环评估。论文还使用随机 V2I 延迟、混合动作与安全控制器。 | [论文](https://arxiv.org/abs/2403.11852) · [官方代码](https://github.com/amin-tabrizian/DAROM) |
| Fang 等，Research on robust decision making for intelligent connected vehicle at highway on-ramp，2024 年在线发表 | SUMO 匝道及鲁棒 SAC。代码有环境、SUMO 配置、训练和测试目录，适合交叉核对路网与测试设置。 | [论文](https://doi.org/10.1177/09544070241281396) · [官方代码](https://github.com/ColinFanghz/sac-on-ramp) |
| Lubars 等，Combining Reinforcement Learning with Model Predictive Control for On-Ramp Merging，ITSC 2021 | SUMO 匝道。含 RL、MPC 以及两者结合的对照，适合参考变动车流下的碰撞、舒适性和效率指标。 | [论文](https://arxiv.org/abs/2011.08484) · [官方代码](https://github.com/jlubars/RL-MPC-LaneMerging) |
| Nguyen 等，LEAD，CVPR 2026 | CARLA。论文表 1 与表 5 支持检验教师示范是否便于学生模仿。迁移其观测对齐实验思路，首版让师生共用局部观测。 | [论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Nguyen_LEAD_Minimizing_Learner-Expert_Asymmetry_in_End-to-End_Driving_CVPR_2026_paper.pdf) · [论文代码分支](https://github.com/kesai-labs/lead/tree/cvpr2026) |
| Yu 等，DistillDrive，ICCV 2025 | nuScenes、NAVSIM。用结构化场景教师监督视觉规划学生，适合参考轨迹级蒸馏和多模态示范。 | [论文](https://arxiv.org/abs/2508.05402) · [官方代码](https://github.com/YuruiAI/DistillDrive) |

近期还有两篇与问题直接相关。Liu 等的 KD-MAPPO（Physica A 2026）在 SUMO 匝道中把特权交互表征蒸馏到局部执行的多车策略。Dauner 等的 Pisco Sour（2026 年预印本）在传感器仿真中结合学生滚动采样、特权教师标签与人类示范。本次检索未核实这两项工作有公开的训练仓库。 [KD-MAPPO 论文](https://doi.org/10.1016/j.physa.2026.132226) · [Pisco Sour 论文](https://arxiv.org/abs/2611.37909)

需要纳入项目的上游代码或数据应先核对许可。DAROM 可以独立运行以核验作者评估协议，项目环境可以参照论文自建路网和包装层。 [DAROM 仓库](https://github.com/amin-tabrizian/DAROM)

## 公平的基线组合

| 配置 | 采样与更新 | 回答的问题 |
| --- | --- | --- |
| 大 PPO 教师 | 教师自己训练，选择验证集上的 checkpoint 后冻结 | 小模型能保留多少原始驾驶表现 |
| 小 PPO | 学生采样，只用环境奖励 | 同一小网络从头强化学习能达到什么水平 |
| Teacher-distill | 教师驾驶，学生拟合教师在这些状态上的动作分布 | 仅用教师访问到的状态能学到什么 |
| Student-distill | 学生驾驶，在自己的状态上查询冻结教师，只用蒸馏损失更新 | 学生遇到偏离教师轨迹的状态时，向教师查询能带来多少改善 |
| PPD | 学生驾驶，以 PPO 更新和带近端约束的蒸馏项联合训练 | 原始 PPD 在同等资源下的闭环表现 |

大教师提供压缩参照，小 PPO、Teacher-distill、Student-distill 和 PPD 使用同一个小 actor 架构。主实验固定环境版本、观测、动作、奖励、训练交互预算、测试场景和调参预算。蒸馏组复用同一冻结教师并匹配教师查询预算，分别记录教师预训练、学生训练交互量和优化更新次数。所有学生成绩均由学生独立驾驶取得。 [PPD 论文与附录](https://arxiv.org/html/2407.15134) · [策略蒸馏对照的前置研究](https://proceedings.mlr.press/v89/czarnecki19a.html) · [SB3 PPO 实现](https://github.com/DLR-RM/stable-baselines3)

## 实验阶段

| 阶段 | 工作 | 完成标准 |
| --- | --- | --- |
| 0. 项目初始化 | 确定首版任务、基线、指标和 Git 规约 | 研究路线图可审阅，运行产物有统一忽略规则 |
| 1. 上游复现 | 根据 PPD 论文附录，在 Hopper 上复现小学生的 TD、SD、PPD。单独执行 DAROM 的 checkpoint 评估，先覆盖一档车流 | 记录上游 SHA、配置和实际评估结果，核对学习曲线与差异。DAROM 按作者协议报告 |
| 2. SUMO 闭环环境 | 自建连续辅助车道和双任务接口，固定安全保护，校准四档交通和固定流量下的长度变化 | 同种子可复现。45 秒内无碰撞、无传送地驶入正确下游边并继续 50 米。分开统计未执行请求、无效动作和各类失败 |
| 3. 复现统一基线 | 训练并冻结大 PPO 教师，然后用统一训练与评估脚本跑四个小学生 | 在三个试验种子上检查指标与方差，形成首版闭环表并审阅失败轨迹 |
| 4. 方法与消融 | 若失败集中在短并线窗口、且教师在这些状态能给出稳定决策，尝试按并线风险对 PPD 的蒸馏项加权 | 在同一教师、网络、奖励和交互预算下比较原始 PPD、风险加权及打乱权重的对照 |
| 5. 正式评估 | 冻结配置和模型选择规则，在固定的常规车流与独立的高密度车流上比较。训练种子由试跑的 3 个扩至至少 5 个，评估回合数根据试跑误差确定 | 汇总完整测试条件的平均值、成对差值和区间，给出轻量化、成功率、碰撞与效率之间的取舍 |

阶段 4 可用目标车道前、后车的可用间隙和预计碰撞时间，加上距交织段末端的距离，为学生实际访问到的状态赋予固定规则权重。只改蒸馏项的逐样本权重，限制权重范围并归一化到均值约为 1。权重置为 1 时应复现原始 PPD。用车流分组和失败轨迹判断提升来自更早选择间隙、恢复能力，还是更保守的驾驶。 [PPD 的目标函数](https://arxiv.org/html/2407.15134#S2) · [相关的数据加权研究](https://www.mdpi.com/2079-9292/15/16/3517)

## 指标与部分领先的判据

- 闭环主指标为预先指定的高密度车流中的无碰撞任务成功率，分别报告 A、B 及等权平均。一起报告自车碰撞率、超时率、有效换道请求未执行比例、用时与纵向 jerk。未执行的原因需要单独核实。碰撞以固定 SUMO 碰撞配置和自车事件查询统计，单独记录 teleport。 [SUMO TraCI 仿真事件](https://sumo.dlr.de/docs/TraCI/Simulation_Value_Retrieval.html)
- 轻量化报告部署 actor 参数量、权重文件大小，以及同一 CPU 上预热后的 batch 1 推理延迟 p50 和 p95。把策略推理计时与 SUMO 整步耗时分别测量，参数统计与计时都使用同一部署边界。
- 在验证阶段锁定高密度场景、最小有意义的成功率提升和可接受的碰撞差值上限。正式比较中，同等参数和交互预算下，新方法在高密度条件优于原始 PPD，且碰撞率满足预先定义的界限，即可报告该条件下的领先。同步报告正常条件与其余指标的变化。按训练种子和相同测试场景进行成对比较，区间估计保留训练种子层级。

## Git 与可复现记录

- 每个功能使用独立分支，例如 `repro/ppd`、`feat/sumo-merge`、`feat/student-baselines` 和 `feat/risk-weighted-ppd`。原子提交采用 Conventional Commits，分支通过测试后合并到 `main`。大规模重构前先留可恢复提交。共享历史采用正常追加式更新。
- 每次运行生成清单，包含项目 SHA、工作区是否有未提交修改、上游 SHA、完整解析后的配置、训练与 SUMO 随机种子、启动命令、依赖与仿真器版本。正式实验从已提交配置启动。
- 配置、脚本和小型汇总可进入 Git。checkpoint、原始结果、日志与大轨迹集中放在本地运行目录。实验 tag 在独立环境按说明完整复跑后创建。
