# Relay

**换了一个 AI 接手任务，前任留下的哪些经验还值得信任？**

[English](README.md) · [项目关系](docs/PROJECTS.zh-CN.md) · [研究与证据](research/README.zh-CN.md) · [Python 框架](FIDES.md) · [Rust 内核](https://github.com/sunnyang1/agentrsi-core) · [版本记录](VERSIONS.md)

想象一家服务台更换了工单分流模型。上个月人工核实的案例仍有价值，但原来那套“什么时候听模型的”分工，可能把工单分错。Relay 研究接手者怎样发现变化、选择值得花成本再查一次的问题，并在修订规则后保留当初决策的依据。

在[一项包含 2,400 条请求的实验](https://github.com/sunnyang1/Relay/blob/ef31f79966a1088c0c85647ace0a621e08bcf1bc/experiments/continuity/README.md)中，较弱的模型照搬前任分工，正确率为 **76.17%**。仅使用已核实案例的分类器达到 **91.54%**。这个差距提示我们要把两件事分开检验。哪些事实还有效？新的执行者能否沿用原来的决策规则？

## 第一次运行

准备 Git 和 Python 3.10 或以上版本。下面的命令只使用标准库，读取仓库自带的结果表，无需模型密钥。

```bash
git clone https://github.com/sunnyang1/Relay.git
cd Relay
python -I -B research/check_summaries.py
```

脚本复算五组对照，包括认错参照对象的代价和共享预测的效果。如果希望从随机种子重新生成观测，可以运行[状态发现实验](research/state-discovery/README.zh-CN.md)。运行框架的步骤见 [FIDES 安装与示例](FIDES.md#quick-start)。

## 一个可以重跑的实验

设备有两个按钮，读数带噪声。接手者手里有一张原本正确的四态图。设备在某个未知时刻发生变化，接手者需要发现旧图已经失效，再用新读数验证替代图。

| 下一步怎么问 | 1,000 次读数内修复 | 试验结束时修复 |
| --- | ---: | ---: |
| 每测一对就换题 | 0/256 | 255/256 |
| 每题连续测 32 对 | 70/256 | 253/256 |
| 分歧持续就追问，证据消退就换题 | **244/256** | **255/256** |

**收益主要体现在更早修复。** 给足时间后，轮询也修复了 255 台。实验允许复位，且预先知道新图最多五个状态。[试验方案与失败案例](research/state-discovery/SCHEDULE.zh-CN.md) · [汇总数据](research/state-discovery/evidence/monitoring.json)

## 项目之间的关系

| 想了解什么 | 阅读入口 |
| --- | --- |
| 22 个研究方向各自解决了什么问题 | [研究索引与局限](research/README.zh-CN.md) |
| 怎样重放一次纠错、切换模型、比较递归选择方法 | [三条交接研究的代码与记录](https://github.com/sunnyang1/Relay/tree/ef31f79966a1088c0c85647ace0a621e08bcf1bc) |
| 提议的修改怎样接受独立评估 | [FIDES](FIDES.md) 是 Python 框架，代码包名为 `adl_lite`。 |
| 怎样衡量修复效果、查资料的成本和跨任务迁移 | [项目关系](docs/PROJECTS.zh-CN.md) 串联 RealFix、FAE-01 至 FAE-06、并行试验和 Olympiad。 |
| 哪些命令已被接受，如何从历史重建状态 | [agentrsi-core](https://github.com/sunnyang1/agentrsi-core) 提供可选的 Rust 内核。组合使用前请核对[接口版本](VERSIONS.md)。 |

离线研究可以独立运行。进入受控任务流程后，FIDES 负责用历史案例评估候选方案，执行需要单独审批。启用 Rust 内核时，内核会记录通过检查的任务命令，供后续复核。

## 接下来要验证什么

在 64 条独立交接链中，现有数据还不能确认跨 16 个环境的交接优于在同一个环境里独立重测。另一项实验里，学到的短输入规则没有识别 CSV 字段长度上限。研究者随后提供了计数机制。下一步要问的是，**接手者能否自己发现需要计数，并把这个发现用到陌生任务上？** 这项研究还在设计阶段。

欢迎提交复现实验和反例。请附上版本、可见信息、对照方法，以及把失败尝试计入后的总成本。[参与方式](CONTRIBUTING.md) · [版本变更](CHANGELOG.md) · [MIT 许可证](LICENSE)
