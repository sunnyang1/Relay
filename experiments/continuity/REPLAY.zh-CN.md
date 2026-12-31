# 如何复验这次交接

[研究问题和主判据](PROTOCOL.zh-CN.md) · [旧案例重做方案](PANEL.zh-CN.md) · [校准](CALIBRATION.zh-CN.md)

研究代码在仓库根目录按模块运行。没有接入产品服务，也不在默认实验清单中。下面用 POSIX 命令示意，Windows 可直接将路径替换成相应目录，使用仓库现有虚拟环境中的 Python。

## 原料与边界

公开数据来自 Stefan Larson 等人的 [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/) 和 [CLINC / oos-eval](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)，按 [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) 署名。这里重新分组、去重、分阶段、编码特征，并生成派生统计和模型预测。未把请求原文纳入分支。

将原始 [data_full.json](https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json) 与 [domains.json](https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/domains.json) 放在同一目录，保留原始字节。文件在 [cases.py](cases.py) 校验。可复核的首答在 [replay](replay/) 中，含请求标识、提示摘要、类别下标、五个相对分数、缺失数、输入、缓存量和耗时。它们按内容绑定到固定的源文件，首答不包含请求原文和标准答案。正确标签由原始数据重建。原始公开请求仍可能被按编号或特征反查，不能把这个方案视作敏感业务记录的匿名化方法。

## 一条命令重算

```sh
python -m experiments.continuity.reproduce /path/to/clinc/data
```

脚本仅从本地文件重建。它重新检查所有请求与模型版本、去重划分、分轮验收、两次交接、旧案复核和全部考核。所有新文件放到独立临时目录。自动对照已提交的冻结清单、ADL 证据链、交付表、配对差、区间、逐台结果和交接包。比较压缩文件时取解压后内容。没有请求模型或下载资源。

已有匹配的 AgentRSI Rust 内核以及 Node.js 时，可增加下面两项。Node.js 只使用标准库。它在单独目录接收交接包和单条请求，按需读取当次模型首答，不读取事件档案、历史答卷和评分文件。交叉验证覆盖两批历史、16 种流程和共同考核。每份模型首答在多个对照组共用，这些交付不能当作独立的模型调用。

```sh
python -m experiments.continuity.reproduce /path/to/clinc/data --rust --node /absolute/path/to/node
python -m pytest tests/test_continuity.py
```

## 交接包可以单独带走

复制 [receiver.cjs](receiver.cjs)、[method.json.gz](results/portable/method.json.gz) 和 [摘要](results/portable/method.sha256) 到空目录。摘要针对解压后的内容。以下为自拟英文演示，使用只看核实记录的方案。

```sh
echo '{"plan":"0/B/4/T","desk":0,"text":"Please help me change my PIN"}' | node receiver.cjs method.json.gz "$(cat method.sha256)"
```

```powershell
'{"plan":"0/B/4/T","desk":0,"text":"Please help me change my PIN"}' | node receiver.cjs method.json.gz (Get-Content -Raw method.sha256).Trim()
```

plan 四段依次为历史批号 0 或 1、接手阶段、每意图当期反馈数、方法。可选项见 [transfer.py](transfer.py) 的 VERSIONS。desk 为原领域顺序从零起连续切分的服务台 0 到 29。0/B/4/T 用 B 四轮后的事实统计，不需要模型。需要参考当前模型的流程还要提供 choice 和 scores。它们在原服务台类别顺序下对齐，choice 为 0 到 4，scores 为五个相对对数分数，首选项取 0。没有模型输入就不能假装已获得判断。返回值含类别下标、公开意图名和候选下标 option。这种演示只有分类功能，不会执行任何客户操作。

## 可选的 KSI 交接

沿用[上轮固定的官方源码及本机依赖](../ksi_bridge/INTEGRATION.zh-CN.md)，只用 KnowledgeStore 保存和读取方法。由本地更新器从事件产生候选，KSI 保存方法适用的任务、轮次、计数表摘要和选择权重。体积较大的计数表在独立文件中。这个适配器没有调用 KSI 的模型蒸馏、社区讨论或自动发布流程。

```sh
HERE=experiments/continuity/results/portable
HASH=$(cat "$HERE/method.sha256")
python -m experiments.continuity.ksi_relay store "$KSI" "$HERE" "$OUT/library" --digest "$HASH"
python -m experiments.continuity.ksi_relay receive "$KSI" "$OUT/library" "$OUT/recovered" --digest "$HASH"
```

KSI 是 ac709263 版本的干净源码目录。两条命令可在独立进程运行。接收端只能只读查询 KSI，独立文件不含选择权重。取用的方法用批号、执行阶段、对照名区分，generation 采用当期反馈轮次加 1。作用域、轮次、来源、证据或整个包的指纹不符即拒收。核对的是精确交接能力，不能据此给 KSI 归因任何正确率变化。

## 重采首答

[local.py](local.py) 固定文件摘要、请求参数和本机回环服务。使用已有 llama.cpp b12633 的 llama-server 和 [主实验三份权重](CALIBRATION.zh-CN.md)、[补充模型](PANEL.zh-CN.md)。CPU 零显卡层、单槽位、温度 0、固定种子 17、关闭思考、仅限一个 A 到 E 字母。提示前缀可以复用缓存，历史消息不会拼入新请求。输出目录必须是新位置，已存在的首答文件不会被覆盖。以下顺序保留先校准和冻结、后考核的边界。

```sh
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$B" q3 calibration
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$C" smol calibration
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$A" coder calibration
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$A" coder source feedback
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$B" q3 feedback
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$C" smol next
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$J" general calibration middle next
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$B" q3 old
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$C" smol middle
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$A" coder next
python -m experiments.continuity.freeze "$DATA" "$RAW" "$OUT/main"
# SEAL 使用上一条命令的 manifest 值
python -m experiments.continuity.panel freeze "$DATA" "$RAW" "$OUT/main" "$OUT/panel" --seal "$SEAL"
# OTHER 使用上一条命令打印的补充实验摘要
python -m experiments.continuity.transfer export "$DATA" "$OUT/main" "$OUT/panel" "$OUT/portable" --seal "$SEAL" --other "$OTHER"
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$A" coder exam
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$B" q3 exam
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$C" smol exam
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$J" general exam
python -m experiments.continuity.score "$DATA" "$RAW" "$OUT/main" "$OUT/primary-results" --seal "$SEAL"
python -m experiments.continuity.panel score "$DATA" "$RAW" "$OUT/panel" "$OUT/panel-results" --seal "$OTHER"
python -m experiments.continuity.audit "$DATA" "$RAW" "$OUT/main" "$OUT/panel" "$OUT/primary-results" "$OUT/panel-results" "$OUT/audit" --seal "$SEAL" --other "$OTHER"
python -m experiments.continuity.transfer check "$DATA" "$RAW" "$OUT/portable" "$OUT/primary-results" "$OUT/panel-results" "$NODE"
```

DATA 是两份数据所在目录，RAW 和 OUT 是分开的输出目录，A、B、C、J、SERVER、NODE 均为文件路径。请先用校准结果检查原角色划分。硬件、模板和数值实现可能改变首答，重采的耗时必然不同。重新实测时比较效应方向和不确定性。字节复验使用已保存的首答。

## 单独的留出复验

在主实验判分之后，按[新设计](SWITCH.zh-CN.md)先读取旧案的成败记录、选出分工并另行封存。主考核和留出请求没有重复。取得留出首答时仍要收齐所有模型意见，用于评估固定方法和原分工。交付时能否免去调用属于独立的推算。

```sh
python -m experiments.continuity.switch "$OUT/panel" "$OUT/switch.json" --seal "$OTHER"
# LOCK 使用上面打印的摘要
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$B" q3 reserve
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$C" smol reserve
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$J" general reserve
python -m experiments.continuity.local "$DATA" "$RAW" "$SERVER" "$A" coder reserve
python -m experiments.continuity.check_switch "$DATA" "$RAW" "$OUT/panel" "$OUT/switch.json" "$OUT/switch-results" --seal "$LOCK"
```

已发布的 [switch.json](results/switch.json) 在留出首答之前封存。跨语言复验包含这一层选用规则，执行完整 reproduce 命令时加 --node 即可。便携程序也可以把该文件和它的摘要作为追加参数。以下示例在上述空目录中执行。编号 0 的 B 在该批验证后只按事实交付，因此不需要输入模型分数。

```sh
echo '{"plan":"0/B/gate","desk":0,"text":"Please help me change my PIN"}' | node receiver.cjs method.json.gz "$(cat method.sha256)" switch.json 7237c7814f4486ce2f3ec580ca37cc91d07b7392612590ef692122467db11215
```

数据中的 w0 为单用事实，w1 至 w6 分别给当前模型的归一化概率乘以 0.1、0.25、0.5、1、2、4，w7 是完全采用当前首答。frozen 延续上一任分工，previous 汇总上一任的表现，by_desk 按台重做旧案，gate 按执行者整体重做旧案。成本列为部署假设，含历史面板复核和交付，不含用于研究的平行对照。

## 文件含义

- manifest.json 把每个实验条件绑定到具体的事实计数摘要与服务台权重。校准和采集开销见 stats。events.jsonl.gz 保存由 ADL 生成的记录及候选成败。每个 trials 条目依次是请求 ID、服务台、轮次和八位成败掩码，最低位为纯原型，最高位为模型。不同快照可能重复引用同一事件，不可把引用次数当作独立证据。时间戳表示合成先后顺序。
- predictions.csv.gz 是冻结后的逐题交付，无标准答案。delivery.json 绑定训练期封存摘要、交付摘要和考核调用量。rates.csv 记录绝对成绩。主实验的 retained、lost、gained 统一相对切换前使用初版的 A。comparisons.csv 的 wins、losses 表示左项相对右项修复和失守的数量，delta、low、high、first、second、drop_min、drop_max 都以百分点为单位。
- [changes.csv](results/audit/changes.csv) 进一步分开两种方法都答错、但选择不同的情况。[opportunity.csv](results/audit/opportunity.csv) 事后计算同一候选库的上限。逐台最优和逐题最优使用了考核标签，仅用于诊断。没有回写方法。

## 本次运行检查

代码与数据归档于 `2ee6224`，后续提交仅补充说明和入口。

| 检查 | 本次结果 |
| --- | --- |
| Windows Python 3.12，离线重算 | 三段研究复验一致。Rust 逐项核对 ADL 事件。Node.js v22.23.2 在单独目录复核 38,400 + 4,800 项交付，没有差异 |
| Ubuntu Python 3.14.4，隔离的归档副本 | 无模型、无外网依赖，重新生成方法、逐题判断、逐台统计及配对区间，与提交内容一致 |
| 官方 KSI 固定版本 | 两个平台均验证读取 32 份选择权重后重组交接包。Linux 补入独立的 KSI 源码路径后，上游相关测试 125 项通过，上轮 KSI 实验回放一致 |
| 项目测试 | 2,283 通过、11 跳过、6 警告，另有 5 个子测试通过。新增的连续交接与档案测试共 26 项 |
| 路径契约、Ruff、格式和 mypy | 均通过，mypy 覆盖 153 个源文件 |
| 全部 33 个原有实验 | 26 通过、5 失败、2 部分通过，逐项状态与原分支基线相同。整套运行命令返回 1 |

原有实验中 E6、E7、E10、E12 缺 IBM AML 数据，E19 的 PROV 数据类型转换失败。E27 的完整性检查通过但未达性能目标。E28 完整率为 1，吞吐约每秒 8,934 个事件，判定部分通过。未为本次研究调整这些数据、阈值或判分。
