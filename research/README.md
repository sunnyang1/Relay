# Relay research

[中文](README.zh-CN.md) · [Project overview](../README.md) · [State discovery experiment](state-discovery/README.md)

**What should one agent leave behind so the next can make a better decision?** A record needs enough context for a successor to question it. If an instrument changes at the same time as the system it measures, even a long sequence of readings can support two incompatible explanations.

This **2026-12-31** snapshot connects 22 research topics. The strongest results concern when to collect another measurement. Whether successive agents learn to design better experiments remains open.

## Evidence that changed a decision

| Question | Observation | Implication |
|---|---|---|
| Are old and new observations about the same object? | In 96 simulated chains, matching reference observations reduced mean loss by **0.00834** after costs versus retaining no reference. Incorrect matches increased loss by **0.03769**. | The gain fell short of the 0.02 engineering target. Check object identity before trusting a handover. |
| Did the object change or did the instrument fail? | With a budget of 64 checks, changing the wiring eight times and targeting affected objects raised forced-choice accuracy from **50.0% to 86.4%**. When abstention was allowed, 39.6% remained unresolved. | A controlled intervention can distinguish explanations that agree on the original wiring. Report the unresolved cases as well. |
| Does variety help beyond collecting fresh data? | On 64 independent chains, pooling 16 environments reduced mean squared error by **0.000216** or **0.000156** versus 16 rounds of fresh measurements in one environment, depending on the sampling rule. Both intervals included zero. | The study cannot establish an advantage for changing environments or a gain at every handover. |
| When should a region use forecasts from other regions? | Across 96 simulated groups, the local estimate had the lowest error over 512 steps (**0.687055** versus **0.687620** for adaptive sharing). Adaptive sharing beat the local estimate over the 128 steps after the scenarios diverged. | Preserve the local baseline and report both windows. The operational default stayed unchanged. |
| Did the student learn to locate evidence? | In a development pilot, varying the presentation order improved Qwen's assisted whole-table checks from **0/32 to 26/32**. Pythia showed no such gain. With assistance removed, both varied-order groups scored **0/128** per model on individual questions. | A system that supplies the relevant cells can conceal a retrieval failure. Tests on new model families are pending. |
| Can a learner repair a model after an unannounced change? | In a [four-to-five-state simulation](state-discovery/README.md), adaptive questioning recovered **244/256** changed machines within 1,000 readings. Repeating a question 32 times recovered 70 and cycling recovered zero. With more time, both adaptive questioning and cycling recovered 255. | The demonstrated benefit is earlier recovery under an assumed state bound. Open-ended concept formation remains untested. |

Each row has its own control, unit of analysis and loss function. These findings do not establish perpetual improvement, production reliability or savings on model usage.

## How the research fits together

Names in code font identify study lines. The index covers their findings and plans. The public snapshot includes selected tables and the linked experiment. It omits the full development workspaces, training data and model weights.

| Research line | Role in the investigation |
|---|---|
| `model-change` · `diagnostic-handoff` | Proposed tests of a model replacement. Give successors the same final procedure, then vary the failure history and the cases available to detect a harmful transfer. |
| `adl-lite-audit` · `event-learning` · `relay-poc` | Separate the facts available at decision time from later corrections. Event replay and classification pilots show why a successor needs sampling context and a simple local control. |
| `relay-review` · `relay-novelty` · `relay-next` | Design reviews narrowed the question to evidence that becomes impossible or costly to recover after the handover. These reviews make no priority claim. |
| `relay-culture` · `relay-jepa` · `relay-design` | Experiments replaced questions or visual observers. A learned predictor can compare observations. The experiment-selection rule still required separate design, and the primary rule failed on a changed mechanism. |
| `relay-closure` · `relay-generations` · `relay-trials` | A three-generation test led to the paired-reference comparison above. The capacity test lacked a binding limit. Two development conditions failed to justify enlarging the study of inherited experiment design. |
| `relay-taste` | An earlier agent could nominate a useful case. Simple public-record and largest-error controls left its unique contribution unresolved. |
| `relay-diagnosis` · `relay-applicability` · `relay-runtime` | The wiring and 16-handover studies led to tests of when to suspend one inference and when to resume sharing. Forecast error and recovery time can move in opposite directions. |
| `relay-teaching` · `cross-generation-teaching` | A curriculum-selection proposal led to a small adapter-training pilot with Qwen2.5-0.5B and Pythia-160M. The assisted checks above tested students. The pilot did not establish that an inherited teacher can teach a new model family. |
| `state-discovery` · `concept-formation` | A learner tested competing finite-state explanations. In a separate parser probe, a human supplied the counting mechanism. The next proposed test removes that mechanism and checks whether a learned quantity helps on new tasks. |

## Check the reported numbers

From the repository root, run the following command with Python 3.10 or later. The check uses only the standard library.

```sh
python -I -B research/check_summaries.py
```

The [checker](check_summaries.py) recomputes selected contrasts from the seven tables below. It checks arithmetic and consistency. It cannot retrain the models or regenerate the original observations. Use the [state discovery instructions](state-discovery/README.md) for the separate simulation.

- **Reference pairs.** [Per-chain differences](evidence/reference-chains.csv) average two equally weighted scenarios. Positive values favor paired references. In [costs by arm](evidence/reference-costs.csv), billed loss adds the fixed fee in thousandths divided among 256 items. The 0.00834 mean gain covers 69 improved and 27 worsened chains.
- **Diagnosis.** [F2 policy means](evidence/diagnosis.csv) cover 1,024 simulated labs. Compare `reach` with `fixed_reach` at 64 checks. Target and instrument faults have equal weight. The unresolved share is one minus the correct and wrong declaration rates at the 0.8 decision threshold.
- **Repeated handover.** [Scores](evidence/handover-scores.csv) average errors over the first 64 outcomes after a change. Subtract `pooled` from `same` under each sampling rule. The [64 comparisons](evidence/handover-tests.csv) use simultaneous 95% Bonferroni intervals. Feedback counts match, but archival costs differ.
- **Sharing.** [Balanced scenario](evidence/sharing.csv) weights recovery and persistent mismatch equally. Compare `local` and `aligned`. The gain column uses the 128-step window. Lower mean squared error is better.
- **Teaching.** [R3 scores after interference](evidence/teaching.csv) use two seeds per model and the same 16 tables per seed within a model. An assisted table passes only if all eight questions pass. Each unassisted score covers 64 individual questions per seed. The two models used different test sets.
