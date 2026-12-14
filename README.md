# Distillation

本项目研究如何用策略蒸馏压缩 SUMO 中的自动驾驶决策模型。实验通过同一套闭环任务比较小模型的驾驶表现、推理参数量和 CPU 推理延迟。

实验的配置、运行脚本和小型汇总进入版本控制。权重、原始结果、日志和轨迹保存在本地运行目录。

正式 PPO 实验采用 `terminated` 处理 45 秒超时。请使用 [4.3.4 正式运行入口](docs/formal-run.md)。保留旧版 `truncated` 入口用于历史复现。

- [研究路线图与基线选择](docs/research-roadmap.md)
- [阶段 1 · Hopper 与 DAROM 上游复现](docs/upstream-reproduction.md)
- [阶段 2 · SUMO 连续辅助车道、双任务环境与难度校准](docs/weaving.md)
- [阶段 3.1–3.3 · 大、小 PPO 训练、配对试评与 CPU 推理开销](docs/ppo-pilot.md)
- [阶段 3.4 · 教师预算、模型容量与师生组合选择](docs/capacity.md)
- [阶段 3.5 · SUMO 蒸馏基线、配对试评与失败分析](docs/distillation.md)
- [阶段 4.1 · Extreme 出口失败诊断与同状态动作重放](docs/exit-diagnosis.md)
- [阶段 4.2 · 换道前的纵向辅助蒸馏与独立驾驶评估](docs/auxiliary.md)
- [单车 SUMO-GUI 回放与诊断操作](docs/viewer.md)
- [阶段 4.2 诊断审计 · 分阶段成功率、超时、间隙与交通需求](docs/audit.md)
- [阶段 4.3 · PPO 超时语义、独立试评和早期换道行为](docs/timeout.md)
- [阶段 4.3.1 · 历史 PPO 学习曲线、任务差异与种子稳定性](docs/ppo-history.md)
- [阶段 4.3.2–4.3.3 · 连续训练、密集验证与教师优势](docs/budget.md) · [运行与续训指南](docs/budget-run.md)
- [阶段 4.3.4 · 五种网络宽度的正式协议对照与专项候选分析](docs/formal.md) · [运行与复现](docs/formal-run.md)
