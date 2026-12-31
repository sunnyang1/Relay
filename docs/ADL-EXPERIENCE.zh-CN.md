# ADL Lite 经验交接与纠错

## 使用结论

换模型时，**交接已核实的事实、旧方法、失败案例和检验方法，把执行者的适用性留给独立复核**。同一份方法包可以供多人读取。新执行者尚无匹配成绩时，系统可以给出既有事实所支持的简单备选，同时保留“尚未验证”这一结论。

当前代码适合做离线重放、对照和旁路建议。实际审批、执行、发布和回滚仍归既有治理内核。任何一个 `candidate` 都只表示可拿来比较。完整账本、汇总包和 KSI 记录都不授予业务权限。

[代码入口](../adl_lite/experience/__init__.py) · [实验、数据和结论](../experiments/experience/README.zh-CN.md) · [基础设施测试](../tests/test_experience_integrity.py) · [交接测试](../tests/test_experience.py)

## 先走一次交接

从项目根目录、已有 ADL Lite 开发环境中运行以下 PowerShell 命令。示例在新目录生成文件，不请求模型服务。

```powershell
$demo = Join-Path ([IO.Path]::GetTempPath()) ("adl-handoff-" + [guid]::NewGuid())
python -m examples.experience_handover $demo
$meta = Get-Content -Raw -LiteralPath "$demo/report.json" | ConvertFrom-Json
python -m adl_lite.experience replay "$demo/history.json" --through $meta.history[1].head --policy "$demo/policy.json"
python -m adl_lite.experience advise "$demo/knowledge.json" "$demo/query.json" --digest $meta.digest
```

示例实际运行了两个小型容量判断程序。为了检查纠错路径，最后一条测试标签故意录反，随后撤回并依据固定答案表更正。有效反馈从 8 条变成 7 条，再恢复到 8 条。旧时点仍保留那次错误记录。对当前这组特定输入，正常版进入候选，判断方向颠倒的版本暂停，未出现过的版本待复核。样例只检验机制，无法代表业务效果。

| 文件 | 能做什么 | 交给谁 |
| --- | --- | --- |
| `batch.json` | 查看输入格式，包含流定义和记录 | 录入方 |
| `history.json` | 从头重放、定位更正、追溯原始选择 | 获准查看案例的复核者 |
| `knowledge.json` | 在没有原账本时读取分组规则和各版成绩 | 获准查看汇总的接手者 |
| `report.json` | 查看各时点的版本标识、样本量和预期状态 | 复核者 |
| `policy.json`、`query.json` | 查看当前窗口、最低样本量和查询条件 | 使用方 |

安装包也提供 `adl-lite experience`。下面的命令演示从输入批次重新构建、核对案例影响范围并导出。命令行要求输出使用新路径，避免覆盖之前的交接材料。

```powershell
adl-lite experience ingest "$demo/batch.json" "$demo/rebuilt.json"
adl-lite experience replay "$demo/rebuilt.json" --expect-head $meta.head --policy "$demo/policy.json" --case 7 --export "$demo/rebuilt-knowledge.json"
adl-lite experience advise "$demo/rebuilt-knowledge.json" "$demo/query.json" --digest $meta.digest
```

后续批次沿用同一份 `spec`，只需提供新记录。用 `ingest 新批次.json 新账本.json --base 原账本.json --expect-head 原账本头` 从已知版本继续。用 `replay 账本.json --as-of 2025-01-01T00:00:16Z` 查询当时知道的内容。同一时刻有多条事件时，用 `--through` 选定精确版本。时间和版本查询均包含边界。

## 一次实践如何留下经验

[记录定义](../adl_lite/experience/records.py)和[账本](../adl_lite/experience/ledger.py)规定了可接受的输入。一个流固定任务、任务版本、范围、计费单位、用途和审核者。范围例如 `private/workshop`。模型版本应是可辨识的具体版本或本地权重摘要。提示、工具或程序发生有意义的变化时，方法也要换版本。

| 记录 | 保留的信息 | 对判断的影响 |
| --- | --- | --- |
| `Decision` | 案例、来源、发生和获知时间、当时可见特征、情境、执行者、方法、选择、成本 | 建议与尝试只留痕，执行后才进入反馈分母。每个案例同时只有一个有效选择 |
| `Assessment` | 对某次判断的意见或模拟结果 | 不计入已验证成绩 |
| `Outcome` | 关联执行记录、复核者、依据、标签或已执行行为的成败 | 任务标签可以比较预测。行动结果只证明已选行为的实际结果 |
| `Withdrawal` | 被撤回的有效结果或选择、原因、复核者 | 从当前统计中剔除，过去的时点仍可复现 |

同一条反馈可以通过两种方式更正。直接订正须填入 `supersedes` 指向当前生效结果并提供 `reason`。尚未查明的错误应先撤回，待有依据后再确认。撤回选择会一并作废其当前结果。重复的相同收据只处理一次，同键异文会拒绝。任务标签和行动成败需要独立的流。未选的行动没有实测结果。

发生时间使用 `occurred_at`，系统获知时间使用 `known_at`，均要求带时区。迟到的结果按获知顺序追加，原执行时间决定它属于哪一段表现窗口。当前系统能保留当时提供的特征，不能自行证明上游确实在决策前拿到了这些特征。

## 业务事实、执行表现和方法竞争

[投影](../adl_lite/experience/projection.py)从有效反馈重建两个视图。

- 业务事实按已定义的情境聚合独立标签，给出来源和各标签的计数。标签有明确多数且样本充分时可以给出众数作为简单备选。选择了什么行动才造成什么结果，需要额外的识别设计。
- 执行表现按情境、执行者版本和方法版本分别计算。有行动结果时继续按所选动作分组。保留总执行数、已核实数、命中数、失败引用、费用和近期成绩。近期窗口按执行时间选取，缺失的反馈占用执行名额。旧反馈今天刚到也不会变成今天的新胜绩。最近没有反馈时准确率和区间均未知。

默认策略检查最近 8 次匹配执行，至少 4 条已核实结果，最低覆盖率为 50%，最低命中率为 60%。这些数字是可替换的示例参数。区间采用 Wilson 描述区间，不处理选择偏差、分组相关或分布漂移。低于命中门槛时返回 `pause`。来源缺失、范围或任务不符、版本过期、样本不足和模拟流均返回 `review`。条件具备时返回 `candidate`。不把分数直接写回历史最高认可度。

[配对比较](../adl_lite/experience/comparison.py)评估候选能否胜过指定对照。

1. 为同一版本的执行者建立一批尚未收取结果的案例。把所有候选对每个案例的答案、所继承的反馈量、本轮反馈量及已知维护成本写入 `Proposal`。
2. 用 `Panel.freeze` 固定预测、预算、最低案例数和改对、改错各一件的价值与代价。由独立方在揭晓结果之前保存 `panel.digest`。
3. 录入独立标签，用 `panel.evaluate(ledger, control=指定版本, expected_digest=预先保存的摘要)` 对比。同案缺失、重复预测、处理者版本混合、超预算或只有已选行动成败时无法比较。
4. 账面收益等于改对数乘单次价值，减去改错数乘单次代价，再减两种方法的维护成本差。成本不全时净值为空。模拟流和证据不足的比较只作复核材料。标签订正后旧比较会失效，需要重新计算。

所有成本使用流定义的同一整数单位。账本的累计成本含尝试、撤回和订正，不能因失败证据被撤回就抹掉当时的支出。比较器里的维护成本是由调用方提供的各方法成本，需按同一口径核算。相同的公共成本可以相消。程序不能查证外部是否另行调用模型、偷看过答案或遗漏成本。

## 保存、迁移与缺失处理

```python
from pathlib import Path
from adl_lite.experience import ExperienceLedger, project
from adl_lite.memory import ADLMemory

# 由交接方独立提供 agreed_head 和约定好的 expected_spec。
def take_over(bundle: Path, agreed_head: str, expected_spec, new_directory: Path):
    ledger = ExperienceLedger.read(
        bundle, expected_head=agreed_head, expected_spec=expected_spec
    )
    new_directory.mkdir(parents=True, exist_ok=False)
    memory = ADLMemory(str(new_directory / "journal.db"),
                       cold_base_dir=new_directory / "cold")
    try:
        memory.store_with_events(ledger.document(), relocate=True)
        restored = ExperienceLedger.replay(
            memory.retrieve_chain(expected_spec.stream), expected_spec=expected_spec
        )
        old = restored.at(through=agreed_head)
        return project(old).knowledge, project(restored).knowledge
    finally:
        memory.close()
```

- 日常保存使用 `memory.store(ledger.document())`。文档、历史版本和热事件尾部在同一事务提交。正常追加只写新增事件。新冷文件在提交前写入独立版本。失败时旧版仍可用，未被引用的文件可能留下。本次没有自动清理历史归档。
- `relocate=True` 用于向空目标迁入完整、已核验的事件链。接收者本地重新生成归档，不需要打开原机器的文件。如果新增了本地归档标记，新链头会变化，原链头仍能回看。遇到先前写入者已经提交的分支，加载最新链后重新应用新记录。
- [依赖索引](../adl_lite/experience/dependencies.py)显式登记原始输入、统计组和派生版本。提供完整的当前输入及上次检查点，调度器只重算变化的节点及下游。输入缺失时，依赖它的结果不可用。版本变化或图结构变化时使相应缓存失效。算法必须只使用已声明的输入。检查点在内存中，独立进程可从完整账本重建。
- 需要受控资料时，用 `Reference.of(key, bytes)` 保存标识和内容摘要。投影通过调用方提供的 `resolve(key)` 读取内容，CLI 的 `--artifacts` 接受本地键到 UTF-8 文本的 JSON 映射。缺件或内容不符会阻断新交付。只有文字说明的 `evidence` 字段不等于已获取外部原件。先前已导出的包无法自动感知源文件后来丢失，使用方须按当前版本重新核验。
- [KSI 适配器](../adl_lite/experience/relay.py)只传汇总候选。用 `Handover.pin(knowledge, generation)` 固定范围、版本和摘要，以 `send` 写入本地存储，以 `receive` 从只读库核对。历史生成号不能被覆盖。旧版可供回查，新版资料不全时应保留上次可核验版本供人工复核。不会自动恢复旧版执行权限。

## 使用边界

校准 YAML 继续支持历史格式。原有汇总值可作起点，但没有原始反馈标识的旧记录无法事后自动去重。已丢失的原始签名、个案选择或历史正文也无法凭空恢复。现有证据链需要迁移时应先备份数据库和归档目录。检测到缺件或冲突时不得把剩余片段当成完整历史。

当前实现适合受控的本地进程。审核者白名单依赖可信录入方确认身份。链、摘要和版本比对不能替代身份认证。旧 ADL 完整性检查对要求证明的事件检查结构和证明是否存在，验证实际签名仍须调用对应验签接口。汇总包包含分组、来源和失败引用，需要依权限分发。KSI 的任务范围不提供独立的访问控制。原始记录不应把密钥、敏感正文或未获许可的信息混入可见特征。
