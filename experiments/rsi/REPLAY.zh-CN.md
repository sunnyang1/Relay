# RSI 分支复验

[评估与项目建议](../../docs/RELAY-KSI-RSI.zh-CN.md) · [逐项结果](README.zh-CN.md) · [数据和输出摘要](review/validation.json)

## 先核对资料

原始数据、预测与分类来自 Makridakis、Spiliotis 与 Assimakopoulos 的 [M4 竞赛](https://doi.org/10.1016/j.ijforecast.2019.04.014)及[固定公开存档](https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca)。程序只请求已列明的文件，按字节数和 Git 对象标识核对输入。原始数值未纳入本分支。各个实验复用既有预测，不需要模型密钥。KSI 接收仅使用本地 SQLite。

本地验证采用 Python 3.12.16 和 NumPy 2.5.5。需要项目开发依赖，以及能把 RAR 中的 CSV 输出到标准输出的 bsdtar 或 7-Zip。本次用 Windows 自带的 tar.exe。以下命令在本分支根目录、已激活的开发环境运行。数据下载和 KSI 导出是可选步骤，已有资料可以离线复用。输入包和脚本以各自内容摘要绑定。若修改已冻结的评分或选择代码，应当作为另一次研究记录。输出文件采用新目录，防止覆盖原始证据。

| 里程碑 | 本地 Git 提交 | 当时已知的内容 |
| --- | --- | --- |
| [主约定](PROTOCOL.zh-CN.md) | `06f5071` | 文章、评分公式、M4 官方清单和类别数量 |
| 评分和选择程序 | `e5ff817` | 月度开发输入已取得，已核对格式 |
| [冻结改进者](results/freeze.json) | `4107e45` | 已知 A 和 B 的开发表现 |
| [补充约定](../rsi_context/PROTOCOL.zh-CN.md)、[分组规则](../rsi_context/results/config.json) | `b49c9eb`、`e362ab7` | 已知全局选择相同，尚未取得 C 和新频率 |
| 主项及补充选择 | `1ddc9bc` | 规则提交到各考核组，选择时只解析前 8 个案例的数据 |
| 两项得分 | `bb0d0e1` | 已知月、季、年结果 |
| [新执行者约定](../rsi_transfer/PROTOCOL.zh-CN.md)、[KSI 版本](../rsi_transfer/results/profiles.json) | `c689710`、`b745495` | 已知月、季、年结果，D、E 和其余频率尚未取得 |
| 新执行者选择、得分 | `9d0c51b`、`b44e055` | 先记录选择，再计算后 16 件结果 |

Git 记录顺序只支持事后检查。这些输入是公开文件，各子进程在同一可信工作区运行，无法证明对实验者保密。压缩文件的承诺按解压后 JSON 的规范表示计算。不同工具版本可能改变原始文件摘要，复核时应先核对规范内容。

## 从已保存的交接包复核

先运行单元测试。仅下面三个下载命令访问公开资料，已有输入时检查内容后跳过。所有命令使用 PowerShell。

```powershell
python -m pytest -q tests/test_rsi_editors.py tests/test_experience.py tests/test_experience_integrity.py
$run = Join-Path ([IO.Path]::GetTempPath()) ("relay-rsi-" + [guid]::NewGuid())
$data = Join-Path $run data
New-Item -ItemType Directory -Path $data | Out-Null
python -m experiments.rsi.source development $data
python -m experiments.rsi.source reserved $data
python -m experiments.rsi_transfer.inputs $data
python -m experiments.recheck_rsi $data "$run/check.json"
```

[复算器](../recheck_rsi.py)独立分组和计算各方法的误差，复用输入校验与压缩读取。输出应与[已保存汇总](review/recomputed.json)一致，允许末位浮点偏差。该步骤复核已做选择的分数。若要检验各代是怎么选的，继续下一步。

## 重建选择和评分

下面用已经登记的摘要进行核对，代码或输入变动会使步骤停止。继续使用上面的 `$run` 和 `$data`。

```powershell
$main = Join-Path $run main
$alt = Join-Path $run category
$next = Join-Path $run next
New-Item -ItemType Directory -Path $alt,$next | Out-Null
$freeze = 'cbbded6062994254d66ce937c4cc59262d31e02cbedc9bd82cc85ee4f1634c1d'
$config = 'd58b714f316873fea4e1317915414c6e513a5367c9d311d51c5161a8a3882df9'
$plans = 'db2e963eeec8bf4e5b27a87c0e3a2bb520bbbda7f5a79e8762a6fb7505cba1d2'
$local = '9e710f075c02f7e38a0653ba111020b7ea6225ea6b1e1d00ca6c7560008d2ffb'
$profile = '2e9e16862dbf813aa813b6125a1c691d9854e19b313e19398d939d39da1643a4'
$choices = 'f0ba92476e16203af6c8c02c838e2ff25e544b9050c32a597e6312403e9f1f6e'

python -m experiments.rsi.train $data $main
python -m experiments.rsi_context.configure $data $main "$alt/config.json" --expect $freeze
python -m experiments.rsi.audit $data $main "$main/actions.json.gz" --expect $freeze
python -m experiments.rsi_context.paired $data $main "$alt/config.json" "$main/actions.json.gz" "$alt/actions.json.gz" --expect $config --actions $plans
python -m experiments.rsi.judge $data $main "$main/actions.json.gz" "$main/scores.json" --expect $freeze --choices $plans
python -m experiments.rsi_context.paired $data $main "$alt/config.json" "$main/actions.json.gz" "$alt/scores.json" --expect $config --actions $plans --sealed "$alt/actions.json.gz" --digest $local
```

`journal.json` 保存 30 个按批次实际执行的候选评估和相应 30 个模拟结果。时间戳只编码先后顺序。每个候选提交按固定次序排列的操作，随后才产生评价。操作码 0–6 的意义见[输入与操作定义](m4.py)。每三位依次对应本任、Com、各半三个起点。证据摘要指向 `development.json.gz` 内的提案与逐组误差。各组内的系统时间、执行者和经济成本没有实测意义。

使用[已交接文件](../rsi_transfer/results/profiles.json)无需安装 KSI。若希望检验本地 KSI 生成步骤，使用[固定的仓库版本](https://github.com/recursive-knowledge/KSI/tree/ac709263bc3d316fdf9682fcf7b5475a9f86c16f)及相应本地依赖，执行第二段命令中的可选两行。

```powershell
$packet = 'experiments/rsi_transfer/results/profiles.json'
# 需要复验 KSI 时取消下两行的注释
# python -m experiments.rsi_transfer.issue $main ../.tools/KSI-source "$next/profiles.json" --expect $freeze
# $packet = "$next/profiles.json"

python -m experiments.rsi_transfer.transfer $data $packet "$next/plans.json.gz" --expect $profile
python -m experiments.rsi_transfer.transfer $data $packet "$next/scores.json" --expect $profile --plans "$next/plans.json.gz" --digest $choices
```

KSI 传输的是两份本地任务范围内的低置信度候选，禁止自动发布。第一份含 A 的两阶段分组统计，第二份含 B 的增量。接手方按登记摘要读取两份，能拼出 A 和 A+B 的候选历史。成绩复核仍使用独立的真实标签和外部判据。

## 工程状态

在 `b44e055` 的干净快照重建全部 11 个结果文件，逐字节一致。[核验记录](review/validation.json)包括每项内容摘要。默认测试与实验另在 Ubuntu / WSL、Python 3.14.4 的干净归档上完成。

- `python -m pytest tests/ -v` 通过 2,294 项，跳过 11 项。
- `python -m experiments.runner all` 的 33 项中通过 27 项，部分通过 2 项，失败 4 项。E6、E7、E10、E12 缺少 IBM AML 数据。E27 增量校验 207.841 毫秒，超过 200 毫秒的目标。E28 每秒写入 8,142 条，低于 10,000 的目标，100,000 条均写入，完整率 100%。本组预测研究独立于默认实验清单。
- [早期 KSI 对照摘录](review/prior_ksi.json)取自原研究工作树 `07c0a6e95ba91a166509717b043e1268540e5180` 的两份 JSON。查看同一提交的 `experiments/ksi_bridge/README.md` 可核对组别、触发条件和归因限制。
