# Relay

**When an AI agent hands off a task, which parts of its experience should the next agent trust?**

[中文](README.zh-CN.md) · [Project map](docs/PROJECTS.md) · [Research and evidence](research/README.md) · [Python framework](FIDES.md) · [Rust kernel](https://github.com/sunnyang1/agentrsi-core) · [Versions](VERSIONS.md)

Imagine a service desk that replaces its routing model. The cases the team verified last month are still useful. The old rule for when to trust the model may now send requests to the wrong desk. Relay tests whether the next agent can identify what changed, choose an informative check and revise a rule without losing the record of why it worked before.

In a [2,400-request study](https://github.com/sunnyang1/Relay/blob/ef31f79966a1088c0c85647ace0a621e08bcf1bc/experiments/continuity/README.md), a weaker model using the previous division of work got **76.17%** right. A classifier using the verified cases alone reached **91.54%**. The distinction between inheriting evidence and inheriting a decision rule motivates the rest of the project.

## Quick start

The shortest check needs Python 3.10+ and Git. It reads published result tables using the standard library and requires no model key.

```bash
git clone https://github.com/sunnyang1/Relay.git
cd Relay
python -I -B research/check_summaries.py
```

The script recomputes five sets of comparisons, including the effect of mismatched references and the cost of sharing forecasts. To generate fresh observations from seeds, run the [state discovery experiment](research/state-discovery/README.md). For the agent framework, follow the [FIDES installation and examples](FIDES.md#quick-start).

## One experiment you can reproduce

A simulated device changes without warning. The agent knows its old four-state map and can press two buttons. It must decide when the old map has failed and check a replacement using noisy readings.

| What the agent asks next | Repaired within 1,000 readings | Repaired by the end |
| --- | ---: | ---: |
| Rotate after each pair of readings | 0/256 | 255/256 |
| Repeat the same question for 32 pairs | 70/256 | 253/256 |
| Keep asking while the evidence persists | **244/256** | **255/256** |

The main gain was **earlier recovery**. With enough time, rotation caught up. The device is resettable and the agent knows that at most five states are needed. [Protocol, results and limitations](research/state-discovery/README.md) · [Per-batch evidence](research/state-discovery/evidence/monitoring.json)

## Architecture

| I want to… | Start here |
| --- | --- |
| Understand the 22 research topics and unresolved questions | [Research index](research/README.md) |
| Replay a correction, study a model switch or compare recursive selectors | [Handover research snapshot](https://github.com/sunnyang1/Relay/tree/ef31f79966a1088c0c85647ace0a621e08bcf1bc) |
| Evaluate a proposed change and inspect its history | [FIDES](FIDES.md#how-a-proposed-change-is-evaluated) implements these checks in the `adl_lite` Python package. |
| Verify a code repair or compare evidence budgets | [RealFix](experiments/realfix/) evaluates behavior. The [project map](docs/PROJECTS.md) connects RealFix, FAE-01 through FAE-06, the parallel studies and the Olympiad pilot. |
| Record an approved command and rebuild task state | [agentrsi-core](https://github.com/sunnyang1/agentrsi-core) provides the optional authoritative Rust kernel. [Check the Python binding](VERSIONS.md) before combining builds. |

The offline research runs independently of the task runtime. In a governed workflow, FIDES evaluates a candidate against recorded cases. A separate approval determines whether it can run. The Rust kernel can record accepted task commands. The event history lets an investigator reconstruct the decision.

## What remains open

Across 64 independent chains, the study did not establish that handing down observations from 16 different environments beat taking fresh measurements in one environment. Another test found that a short-input CSV model missed a field-length limit. A researcher supplied the counter. **Can a successor discover a useful quantity by itself and reuse it on an unfamiliar task?** That is a proposed test. [See the evidence and controls](research/README.md).

## Contributing

A useful replication reports the exact revision, the competing method, what each agent was allowed to observe, the cost of failed attempts and a counterexample if one appears. [Contribution guide](CONTRIBUTING.md) · [Evaluation guide](docs/fides_eval_v0_1.md) · [CI](https://github.com/sunnyang1/Relay/actions/workflows/ci.yml) · [Change history](CHANGELOG.md)

## License

[MIT](LICENSE). The study protocols identify third-party datasets and their terms.
