# Relay 两项交接实验还有多少改善空间

2026-12-26 · [研究取舍](../../../docs/RELAY-RESEARCH-DECISION.zh-CN.md) · [原方案及结果](../README.zh-CN.md)

这是看过结果后的诊断。假定有一位知道后续所有答案的评委，允许他在原来规定的时点，从原来允许的选项里做最好的选择。这样可以算出这批数据上换一个选择算法至多还能改善多少。事后评委不能用于上线，也不能拿来估计真实泛化能力。

## 一、同一批案例交给四种语言模型接手情形

依据 `codex/ksi-adl-research` 的本地快照 `07c0a6e95ba91a166509717b043e1268540e5180`。原始来源为 [CLINC150](https://aclanthology.org/D19-1131/) 的[固定公开数据](https://github.com/clinc/oos-eval/tree/828f8093932c8fe6ca7936c3d2e52903b1c523de)，按 [CC BY 3.0](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) 使用。项目先去重、分组、改成五选一，再保存各候选的逐题选择。下列诊断只使用存档。

**先区分两批考核。** 主实验的 2,400 条请求用于检查同一套分工的反转。以同一个案例分类器为参照，加入原任 A 的判断改对 95 件、改错 34 件。使用同样的分工加入弱模型 B 的判断改对 43 件、改错 412 件。净值分别为 +61 和 −369。模型权重由研究程序使用前期表现拟定。实际模型只看到当前请求与备选项。

后续复验使用另外 1,200 条请求，每条由四种接手情形分别判断，合计 4,800 次交付。每种接手情形有两批历史，各评价 600 条。原规则让接手者每批重做 300 条已核实旧案，然后在所有服务台统一选一个权重。选项包括只看案例、六种混合比例和只看模型。结果越高越好。

| 接手情形 | 沿用前任 | 只看案例 | 实际重验后选择 | 每批事后最优 | 每批每领域事后最优 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B 降级 | 899 | 1,083 | 1,083 | 1,087 | 1,097 |
| C 同档 | 1,105 | 1,110 | 1,110 | 1,110 | 1,117 |
| J 较强 | 1,117 | 1,110 | 1,118 | 1,120 | 1,135 |
| A 恢复 | 1,121 | 1,110 | 1,127 | 1,139 | 1,152 |
| 合计 | 4,242 | 4,413 | 4,438 | 4,456 | 4,501 |

1. **相对谁改善很重要。** 4,438 比直接沿用多 196 件，换成只看案例就能比直接沿用多 171 件。两者之差是 25 件，占全部判断的 0.52 个百分点。相对每次都用同一固定比例的事后最佳值 4,434，差 4 件。按原成本模型，实际选择需要 2,400 次旧案重验及 1,200 次日常调用。只看案例无需新模型推理，构建案例库仍有成本。
2. **即使知道答案也达不到原准确率门槛。** 在每个“接手情形 × 历史批次”里，把各权重的十个领域正确数相加，取最大值，再加总八次。最高比只用案例多 43 件，约 0.896 个百分点。原规则要求按领域配对重抽的 95% 区间下界严格高于 +1 点。进一步允许评委在每次重抽中重新选最优值，2.5% 分位也只有 +0.4375 点。任一固定的可实施选择在每次重抽中均不超过它，因此对应分位也不可能超过它。这不推翻独立的调用节约判据。
3. **拆细之后，也得能提前选出来。** 若每领域可以选不同的权重，事后空间扩大到净增 88 件。用同样的旧案，每领域按 30 次重做表现选择、同分取小下标，实际为 4,423，净增 10 件，分领域重抽区间为 [−0.19, +0.73] 点。改读前任在同一批旧案上的表现得到 4,351。每组只看 30 件，领先至少 1 件才切换，与原先超过 1% 的要求相容。该项是事后探索，不能代替新样本。

### 在本地重算

从本研究分支根目录打开 PowerShell。前一分支和当前分支在同一父目录时，可直接按以下命令读取。复算需要 Python 和 NumPy，无需模型、网络或原始文本。原约定在前一分支的 `experiments/continuity/SWITCH.zh-CN.md`，核分见 `experiments/continuity/check_switch.py`。此次另外用原始标签和两份 `predictions.csv.gz` 复核主实验的改对改错数及复验各行前四列。

```powershell
$ksi = (Resolve-Path "../FIDES-ksi").Path
$csv = Join-Path $ksi "experiments/continuity/results/switch/domains.csv"
@'
import csv, random, sys
from pathlib import Path
import numpy as np

path = Path(sys.argv[1])
with path.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
keys = sorted({(r["stage"], r["history"]) for r in rows})
domains = list(dict.fromkeys(r["domain"] for r in rows))
index = {(r["stage"], r["history"], r["domain"]): r for r in rows}
assert len(index) == len(rows) == 80 and len(keys) == 8 and len(domains) == 10
assert all(int(r["n"]) == 60 for r in rows)
cols = [f"w{i}" for i in range(8)] + ["gate", "frozen"]
table = np.array([[[int(index[a, b, d][c]) for c in cols] for d in domains]
                  for a, b in keys])
wins = table[:, :, :8]
pooled = wins.sum(axis=1).max(axis=1)
print("frozen, facts, gate, hindsight", table[:, :, -1].sum(),
      wins[:, :, 0].sum(), table[:, :, -2].sum(), pooled.sum())
rng = random.Random(20261226)
draws = np.array([[rng.randrange(10) for _ in range(10)] for _ in range(20000)])
counts = (draws[:, :, None] == np.arange(10)).sum(axis=1)
gains = wins - wins[:, :, :1]
envelope = (counts @ gains.transpose(1, 0, 2).reshape(10, 64)).reshape(-1, 8, 8)
upper = envelope.max(axis=2).sum(axis=1)
actual = counts @ (table[:, :, -2] - wins[:, :, 0]).sum(axis=0)
print("gate and upper, lower endpoints", *(round(np.sort(x)[499] / 48, 6)
                                         for x in (actual, upper)))
print("hindsight per domain", wins.max(axis=2).sum())
import gzip, json
root = path.parents[1]
rule = json.loads((root / "switch.json").read_bytes())["rules"]
with gzip.open(root / "panel/events.jsonl.gz", "rt", encoding="utf-8") as f:
    payloads = [json.loads(line)["payload"] for line in f]
trials = {r["fit"]: r["trials"] for r in payloads if "fit" in r}
for source, label in (("Replay", "gate"), ("Prior", "previous")):
    selected = []
    for i, (a, b) in enumerate(keys):
        t = trials[f"{b}/{a}/{source}"]
        assert len({v[0] for v in t}) == len(t) == 300
        stats = np.zeros((10, 8), dtype=int)
        for uid, desk, wave, mask in t:
            stats[desk // 3] += (mask >> np.arange(8)) & 1
        assert stats.sum(0).tolist() == rule[f"{b}/{a}"][label]["correct"]
        choice = stats.argmax(axis=1)
        selected.append(wins[i, np.arange(10), choice])
    benefit = np.asarray(selected) - wins[:, :, 0]
    interval = np.sort(counts @ benefit.sum(0))[[499, 19499]] / 48
    print(source, np.sum(selected), benefit.sum(), interval.round(6),
          benefit.reshape(4, 2, 10).sum(axis=(1, 2)))
'@ | python - $csv
```

## 二、已有预测程序在两个历史版本中选一个

[原约定](../../rsi_transfer/PROTOCOL.zh-CN.md)指定日频为主。M4 赛方的历史预测程序 D、E 各有 173 组，每组先参考 8 条本地反馈，锁定三个起点使用同一版历史，随后考核 16 条。合计 2,768 条不同考核序列。误差为 sMAPE，越低越好。此处 A、B 是预测方法的代号，与上节的语言模型无关。

对每个执行者和每一组，分别计算只用 A 历史的平均误差和使用 A+B 历史的平均误差。每个平均数覆盖三个起点各 16 条序列。允许事后选择较小的平均误差，再对执行者和组等权平均。最后放宽条件，允许三个起点分别选择，作为敏感性检查。

| 频率 | 组数 | 总用新版 | 总用固定组合 Com | 每组事后最优 | 各起点独立事后最优 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 日频 | 173 | 3.0436 | 2.9415 | 3.0245 | 3.0240 |
| 周频 | 12 | 8.3788 | 8.6132 | 8.0962 | 8.0927 |
| 小时 | 17 | 18.2155 | 23.7676 | 14.9692 | 14.9543 |

日频即使提前知道答案，相对总用新版最多改善 0.0191，低于要求的 0.05，并且仍落后于固定组合 0.0830。原来的[实际规则](../../rsi_transfer/results/scores.json)得到 3.2083。周、小时结果说明选项的价值依赖场景，不能把日频结论外推到所有工作，也不能改用这两项宣称主检验成功。

### 在本地重算

按[复验文档](../REPLAY.zh-CN.md)准备好 `$data` 后执行。下面的程序校验已封存的动作、分组和既有平均分。另一路用[独立评分程序](../../recheck_rsi.py)的 `evaluation_ids`、`curves` 和 `select` 从预测文件重建了同样的各组误差，复算出的结果一致。

```powershell
@'
from pathlib import Path
import sys
import numpy as np
from adl_lite.experience.records import fingerprint
from experiments.rsi.archive import load, selected
from experiments.rsi_transfer.inputs import RANGES, batches, values

src = Path(sys.argv[1])
out = Path("experiments/rsi_transfer/results")
plan = load(out / "plans.json.gz")
scores = load(out / "scores.json")
assert fingerprint(plan) == scores["plans"]
for freq in RANGES:
    data, _ = batches(src, freq)
    sealed = plan["frequency"][freq]
    assert fingerprint([e.cases for e in data]) == sealed["assignment"]
    obs = []
    for actor, cube in values(src, freq, data, feedback=False).items():
        actions = sealed["actors"][actor]["choices"]
        def loss(k):
            z = selected(cube, np.array(actions[k])).mean(axis=2)
            target = scores["results"][freq]["actors"][actor]["loss"][k]
            assert abs(z.mean() - target) < 1e-8
            return z
        a, b, c = map(loss, ("old", "latest", "Com"))
        joint = np.minimum(a.mean(axis=1), b.mean(axis=1))
        finer = np.minimum(a, b)
        obs.append([b.mean(), c.mean(), joint.mean(), finer.mean()])
    newest, fixed, best, relaxed = np.mean(obs, axis=0)
    print(freq, len(data), *(round(x, 7) for x in
          (newest, fixed, best, relaxed, newest - best, fixed - best)))
'@ | python - $data
```
