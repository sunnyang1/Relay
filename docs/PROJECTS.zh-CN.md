# Relay 各项目如何协作

[Relay 首页](../README.zh-CN.md) · [English](PROJECTS.md) · [研究索引](../research/README.zh-CN.md) · 2026-12-31

**接手的智能体应该继承什么？** 同一次修复可以留下有用的案例，也可能留下已经失效的规则。Relay 研究如何区分两者。工程项目保存证据、管理变更。实验用新任务检验旧方法是否值得沿用。

```mermaid
flowchart TD
    relay["Relay"] --> hand["经验交接"]
    relay --> studies["学习与测量研究"]
    relay --> py["FIDES · adl_lite"]
    hand --> ksi["KSI 交接与模型切换"]
    hand --> rsi["递归选择"]
    studies --> discovery["状态发现"]
    py --> evals["RealFix 与 FAE 实验"]
    py --> gov["受控任务命令"]
    gov -->|PyO3 v8| rust["agentrsi-core"]
    rust --> db["SQLite 或 PostgreSQL"]
```

## 两个代码仓库

| 项目 | 职责 | 入口 |
| --- | --- | --- |
| **Relay** | 研究项目和 Python 框架所在的仓库。早期资料沿用 **AgentRSI** 这个项目名。 | [研究问题与结果](../research/README.zh-CN.md) |
| Relay 内的 FIDES 和 ADL Lite | FIDES 提出并评估改动。Python 包 `adl_lite` 实现该框架，管理事件历史、证据和交接检查。 | [候选变更](../adl_lite/evolution/) · [证据](../adl_lite/evidence/) · [治理](../adl_lite/maat/) |
| **[agentrsi-core](https://github.com/sunnyang1/agentrsi-core)** | Rust 内核验证命令、写入任务事件并重建状态。两个仓库通过 Python 绑定连接。 | [Python 适配器](../adl_lite/kernel_authority.py) · [Rust 绑定](https://github.com/sunnyang1/agentrsi-core/blob/main/crates/agentrsi-py/src/lib.rs) |

启用内核权威写入时，适配器要求接口版本为 `adr-011-p2.0-migration-v8`。Rust 将事件提交到 SQLite 或 PostgreSQL。Python 根据返回的事件生成视图。绑定不可用或命令遭拒时，写入停止。复现实验时应同时记录两个仓库的提交和接口版本。软件包版本另行管理。

[管理面板](../dashboard/)、[FDE 扩展](../adl_lite/fde/)、[API](../adl_lite/api.py)、[命令行](../adl_lite/cli.py)和 [MCP 服务](../adl_lite/mcp_server.py)均在 Relay 仓库内。[案例研究](../case_study/)、[形式模型](../formal/)和 [TLA+ 规范](../specs/)分别覆盖实现中的不同环节。

[最初的评估快照](../PROVENANCE.md)来自[早期 FIDES 仓库](https://github.com/sunnyang1/FIDES/tree/9d5aa61e0da67a9241b3f7b9c89da39524ff6f80)。解压后的源码形成了独立的 Git 历史。当前研究请从 Relay 进入，追溯早期 RealFix 输入时再参考上游版本。

## 从代码改动到独立验收

[FIDES 评测指南](fides_eval_v0_1.md)串联三项检查。**ProxyGauntlet** 检验表面指标改善能否误过治理检查。**ValleyPath** 检验保留多个候选能否让搜索跨过暂时没有改善的步骤。**[RealFix](../experiments/realfix/)** 在隔离的真实仓库中检查补丁是否可应用、行为是否符合要求。

下表记录开发试验，各行的任务、对照和计分规则不同。正式评测的推进条件见 [RealFix 状态表](../experiments/status.json)。

| 试验 | 哪项发现影响了判断 |
| --- | --- |
| RealFix P0-10、复核与 Calibration 01 | 四种策略在普通题上各通过 0/8。新增查找在 18 个候选中一次也没触发，触发后的效果仍未知。 |
| AgentRSI Parallel 01 | **RC02** 没找到可比较额外证据价值的合格真实样本对。**FLOW01** 用固定案例试验更短的编辑和验收流程，独立检查拦下了 26 个通过公开检查的伪修复。**EVAL01** 跨试验复核请求数、费用和计分分母。 |
| FAE-01 至 03 | 比较仓库布局、文件名里的约束和虚拟别名。小规模试验中，虚拟别名与物理改名逐题同成同败。双方共用首次选文件的结果，选错入口可能一起失败。参见[路径与依赖评估](path_contracts_evaluation_zh.md)。 |
| FAE-04 | 自适应读取让 DeepSeek 每次成功编辑的估算成本下降 17.2%，Kimi 上升 18.2%。两者多通过的题目净增量均来自同一任务族。 |
| FAE-05 | 完成离线校准后，在 24 个模型与任务配对中，按原文精确替换比严格 diff 多完成 8 份。另一次试验支持在权限和预算允许时读完全部八份短文件。 |
| FAE-06 | 六个模型切换方向都遇到得分上限。每款模型用每种固定流程都能完成八道新题，无法测出自适应流程的额外收益。 |

## 更换执行者之后

[交接研究分支](https://github.com/sunnyang1/Relay/tree/ef31f79966a1088c0c85647ace0a621e08bcf1bc) 合并了三个工作树中已提交的研究内容。独立示例只用本地记录。完整复验还需要各自方案中列出的输入材料。

| 方向 | 问题与发现 |
| --- | --- |
| FIDES · 经验交接 | 接手者能否重放纠错过程、检查过去的判断？候选方法附带支持它的案例，部署仍需另行审批。 |
| FIDES-ksi · 跨模型延续 | 模型变更后，已经核实的案例是否仍有用？在 2,400 条服务请求上，仅使用过去标注案例的分类器准确率为 91.54%，让较弱模型沿用旧分工为 76.17%。[上游 KSI 项目](https://github.com/recursive-knowledge/KSI)提供研究接口，桥接试验尚未证明接入 KSI 有额外收益。 |
| FIDES-rsi · 递归自改进 | 改良后的选择器能否选出更好的接班者？在预测主试验中，递归选择、初代选择器与合并排名挑出了同一条规则。 |
| Olympiad 点阵试验 · 独立迁移检验 | 在六张对照资料完整的盘上，更新继承的方法比从头学习平均多得 3.00 分，缺测足以改变正负方向。后续离线压力测试用 64 张新盘检查人工编写的备用方法。 |

[后续研究](../research/README.zh-CN.md)继续追问，旧规则开始失效时，哪一次观测最有助于接手者判断该保留、修订还是停用它？
