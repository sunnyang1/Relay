# 组合实现、证据和复现

[返回研究结论](README.md)

## 源码边界

[Knowledge-Centric Self-Improvement](https://arxiv.org/abs/2607.19592) 的持久对象是经过整理、能提供给后续执行者的知识。本实验固定 [recursive-knowledge/KSI 的 ac709263](https://github.com/recursive-knowledge/KSI/tree/ac709263bc3d316fdf9682fcf7b5475a9f86c16f)，[Apache 2.0](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/LICENSE)。按需加载外部源码。FIDES 的生产包、默认实验注册表、依赖和 Rust 内核都保持原样。

| 上游具体实现 | 分支如何使用 | 仍需本地负责 |
|---|---|---|
| [KnowledgeStore.record_post](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/memory/knowledge_store.py#L1867) | 每份提案使用独立 SQLite 库，按编号写入并读回已经完成的观测 | 本地 [calendar.py](calendar.py) 和 [backoff.py](backoff.py) 计算观测。这里没有运行自由讨论或构造虚拟专家投票 |
| [distill_cross_task](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/distillation/cross_task.py#L268) | 官方跨任务提示、目标任务条件化及结构解析。领域适配器限定可以解码的操作、证据编号和原句 | [upstream.py](upstream.py) 把共享前缀与目标后缀合并给本机模型。短提示对照只替换系统指令。受限格式会影响提案分布 |
| [引用解析](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/distillation/per_task.py#L499) | 上游会排除不在本轮帖子中的编号，检查操作是否足够具体 | [提示要求逐字引用](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/distillation/prompts.py#L136)。此解析路径不替调用方证明引用的比较成立。[offers.py](offers.py) 核对编号、原句与方法。[compose.py](compose.py) 核对新规则引用的编号和原句，独立验证才决定效果 |
| [存储提炼结果](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/memory/knowledge_store.py#L2035) → [注入种子](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/orchestrator/engine.py#L714) → [渲染](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/runtime/seeding.py#L463) | 提案先存入来源库，读回写成外部知识包。官方 `ksi.run` 在空白接收库内运行一次，检查传来的操作同时在结构字段和渲染文本中出现 | 自定义接收器只映射白名单。KSI 返回的接收分数只表示传递成功。实际任务得分由外部验证器计算 |
| [FIDES EventChain](../../adl_lite/events/chain.py) 和 [Rust 适配器](../../adl_lite/kernel_authority.py) | [history.py](history.py) 重建每个决策前可见的证据，允许用 REVOKE 撤回错误测量。研究链支持跨语言核对。审计时钟只表示顺序 | [selection.py](selection.py) 将可见候选限制在提交的规则，重算是否达标。没有改变生产权限，没有提升全局状态。完整性检查依赖已知可信基准，事件哈希不证明观测为真 |

使用 KSI 时有两处容易得到看似成功的空结果。[程序入口](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/api.py#L110)在未配置知识库时会警告，知识循环被关闭。另外，[调度器](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/src/ksi/orchestrator/engine.py#L1390)会在没有剩余训练任务时提前返回。本地探针把唯一接收任务标作 holdout 时得到 0 条轨迹。正式运行明确传入库路径，使用无目标数据的独立接收任务，要求正好一条成功轨迹。实际外部测试资料只在接收后用于评分。

完整运行的边界是提炼和单次交接。未启用 Docker、向量检索、真实多方讨论、通用容器执行或后续再学习。默认的接收后反思回调固定返回空对象。每次生成仅提交汇总数据给本机回环地址，首答截断或不合法时按无提案处理。不调用云端服务。不能把本研究的分数当作 KSI 官方基准成绩。

## 最短复现路径

在 FIDES 根目录使用已有开发环境。正常回放不需要模型、外部源码、数据库服务、网络或密钥。数据记录只含汇总；损失用万亿分之一为整数单位，避免事件浮点舍入改变并列。

```sh
python -m experiments.ksi_bridge
python -m experiments.ksi_bridge.transfer
python -m experiments.ksi_bridge.diagnostic
python -m pytest tests/test_ksi_bridge.py tests/test_ksi_transfer.py -q
```

前两条命令重建分数和事件，并逐文件检查发布结果。第三条核对事后分析。命令正常退出表示回放一致。报告中的 `passed=false` 表示原定研究假设没有达标。默认命令不会重跑语言模型或调用 KSI。

如已有四个原始压缩包，放在同一资料目录，按下表命名。运行以下命令会从原始逐小时记录重新评分。带 `--rust` 要求已安装相符的 `agentrsi_py` v8 绑定。没有绑定时可省略这个选项，此时仍进行 Python 事件完整性检查。

```sh
python -m experiments.ksi_bridge --archives ../.tools/ksi-lab --rust
python -m experiments.ksi_bridge.transfer --archives ../.tools/ksi-lab --rust
```

### 真正重放 KSI 调用路径

使用 Python 3.12 或以上及固定源码，外部依赖遵循[上游说明](https://github.com/recursive-knowledge/KSI/blob/ac709263bc3d316fdf9682fcf7b5475a9f86c16f/docs/programmatic_api.md)。本机已有相邻的固定版本源码目录。其他工作区需另备该提交的干净检出。程序会核对 Git 版本、源码状态及导入路径。以下命令使用原始首答，检查每个提示和结构的指纹，重新走存取、提炼、交接和渲染。

```sh
python -m experiments.ksi_bridge.upstream --ksi-dir ../.tools/KSI-source
python -m experiments.ksi_bridge.order --ksi-dir ../.tools/KSI-source
python -m experiments.ksi_bridge.compose --ksi-dir ../.tools/KSI-source
```

### 单独重做本机提案

仅在显式传入 `--local-port` 时调用 127.0.0.1。程序只接受单一指定名称的本机模型。实测使用 llama.cpp build 12633、CPU、上下文 6144、单槽、5 个生成线程、6 个预填充线程、批大小 256、微批 128、温度 0、种子 17、最多 480 个输出 token。文件为 `qwen2.5-coder-3b-instruct-q4_k_m.gguf`，实测 SHA-256 为 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`。新推理不保证字节一致。以下使用假定已启动的本机服务和全新的输出目录，保留原记录。顺序对照的两个零位移位置始终复用存档的主项首答。

```sh
python -m experiments.ksi_bridge.upstream --ksi-dir ../.tools/KSI-source --local-port 18641 --records ../new-proposals
python -m experiments.ksi_bridge --captures ../new-proposals --output ../new-study
python -m experiments.ksi_bridge.order --ksi-dir ../.tools/KSI-source --local-port 18641 --records ../new-controls
python -m experiments.ksi_bridge.compose --ksi-dir ../.tools/KSI-source --archives ../.tools/ksi-lab --local-port 18641 --records ../new-transfer
python -m experiments.ksi_bridge.transfer freeze --captures ../new-transfer --archives ../.tools/ksi-lab --output ../new-frozen
python -m experiments.ksi_bridge.transfer score --captures ../new-transfer --archives ../.tools/ksi-lab --frozen ../new-frozen --output ../new-score
```

### 脱离原系统的接手者

[独立接收器](receiver.cjs)只读五个字段和一个从已知冻结提交取得的校验值，按有限规则执行。它不导入 Python、KSI、ADL 或研究评分代码。第三个参数是交通 ZIP 中原始的 `.csv.gz` 文件。文件名可以改，内容需保持原样。

```sh
node experiments/ksi_bridge/receiver.cjs experiments/ksi_bridge/results/freeze/handoff.json 9259f1fbfe7e85b05fa5b84fb8bf75613f5601fb8ebf2eacb6f2b9149bbe91db ../.tools/ksi-lab/traffic.csv.gz
python -m experiments.ksi_bridge.diagnostic --node-source ../.tools/ksi-lab/traffic.csv.gz
```

第一条命令只用 Node 给出逐月结果。第二条自动比对两种实现。校验值针对排序、去空白后的 JSON。接收器仍需要预先理解时间分组、平滑和观测切分的含义。交接的是已有解释器能执行的参数。没有证明一个陌生模型只看自然语言就能复刻这些细节。

## 数据、致谢与时间线

| 本地文件 | 来源与用途 |
|---|---|
| `bike-sharing.zip` | Hadi Fanaee-T，2013，[Bike Sharing](https://doi.org/10.24432/C5W894)，[原始包](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip)。华盛顿 2011–2012，读取 hour.csv，形成来源经验 |
| `seoul.zip` | Easwaramoorthy，2020，[Seoul Bike Sharing Demand](https://doi.org/10.24432/C5F62R)，[原始包](https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip)。2017 年 12 月至 2018 年 11 月，独立验证 |
| `london.zip` | Hristo Mavrodiev，[London bike sharing dataset](https://www.kaggle.com/datasets/hmavrodiev/london-bike-sharing-dataset)，[原始资料说明](https://github.com/hristo-mavrodiev/London_bicycle_predictions)。仅 2015 年 2–12 月。第一轮作回溯测试，第二轮列入验证数据 |
| `traffic.zip` | John Hogue，2019，[Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B)，[原始包](https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip)。48,204 行去除同一小时多条天气记录后有 40,575 个不同小时，无车流量冲突。第二轮独立测试 |

三个 UCI 数据集遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目按日历分组并转成预测损失、覆盖计数和验证事件。没有把原始逐小时数据加入版本库。伦敦数据沿用下列致谢。

Powered by TfL Open Data. Contains OS data © Crown copyright and database rights 2016. Geomni UK Map data © and database rights [2019].

城市顺序表示本研究获取数据的次序。它不描述真实日历上的先后。此前研究看过华盛顿、首尔和伦敦 2016 的一些结果，不能把第一轮说成盲测。第二轮使用另一个领域，阈值从每小时 300 次租车改为 3,000 辆汽车。没有按目标成绩重新调参。数据只覆盖一条路，按覆盖率排除 32 个月可能产生选择偏差。周期性相邻月份不视为独立随机样本。

首答、事件、汇总和程序均在本地研究分支。`9d7a83d` 锁定第一轮方案，`06ade40` 保存首答并约定顺序诊断，`e1c9118` 写入第一轮结果并锁定第二轮设计，`cae0721` 在公路计分前冻结交接单，`ff77233` 写入外部结果。`1ffd249` 增加事后分析和独立读取器。两次研究采用不同的事前假设，不能将结果合并为一个胜率。

## 运行检查

| 检查 | 结果 | 解释 |
|---|---|---|
| Linux Python 3.14.4 全量 `pytest tests/ -v` | 基线 `99437b2` 通过 2,237 项，研究分支 `1ffd249` 通过 2,257 项，各跳过 11 项 | 相同的独立环境和测试方式。此环境未加载 PyO3 绑定 |
| Linux 下原有 `python -m experiments.runner all` | 33 项逐一与基线同状态。26 项通过，5 项失败，2 项部分通过 | E6、E7、E10、E12 缺 IBM AML 数据，E19 遇到 PROV 数据类型错误。E27 增量验证耗时、E28 吞吐未达性能目标。两轮新研究独立运行，没有纳入这 33 项 |
| Windows Python 3.12.16 专项 | 研究测试 20 项及 Rust 绑定测试 10 项均通过 | 对四个原始 ZIP 重算、重放 96 个事件并核对 Rust 哈希。Node 22.23.2 另算全部合格月 |
| KSI 固定版本上游测试 | Linux 上选定的 125 项通过 | 覆盖跨任务提炼、相关性、分范围存储、种子注入、匿名化、迁移与保留集。Windows 上 109 项通过，16 项在清理仍被占用的临时 SQLite 文件时出错。28 份本研究答卷在两个系统上均重放一致 |
| 代码质量 | 路径检查、Ruff 检查和格式检查通过，CI 类型检查加研究代码共 138 个文件通过 | Windows 额外加载 MCP 1.30 时，基线和分支在原有 mcp_server.py 都出现两项类型错误 |

原版 Windows 全套测试在此机器上遇到只读计量库、Linux 专有模块和额外依赖等问题，因此全量比较使用 Linux。研究代码在 Windows 的专项结果不能代替整个项目在 Windows 上通过。上游测试没有使用云端密钥。
