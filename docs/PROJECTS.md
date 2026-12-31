# How the Relay projects fit together

[Relay](../README.md) · [中文](PROJECTS.zh-CN.md) · [Research index](../research/README.md) · 2026-12-31

**What should a new agent inherit?** A past fix can give a successor a useful example, a rule that no longer applies, or both. Relay studies how to tell them apart. The engineering projects preserve the evidence and control changes. The experiments ask whether an inherited method earns its place on new tasks.

```mermaid
flowchart TD
    relay["Relay"] --> hand["Experience handover"]
    relay --> studies["Learning and measurement studies"]
    relay --> py["FIDES · adl_lite"]
    hand --> ksi["KSI bridge and continuity"]
    hand --> rsi["Recursive selection"]
    studies --> discovery["State discovery"]
    py --> evals["RealFix and FAE studies"]
    py --> gov["Governed task commands"]
    gov -->|PyO3 v8| rust["agentrsi-core"]
    rust --> db["SQLite or PostgreSQL"]
```

## Two repositories

| Start here | Responsibility | Where to look |
| --- | --- | --- |
| **Relay** | Research program and home of the Python framework. Earlier material uses the project name **AgentRSI**. | [Research questions and results](../research/README.md) |
| FIDES and ADL Lite, inside Relay | FIDES proposes and evaluates changes. The Python package `adl_lite` implements this framework and provides event histories, evidence and handoff checks. | [Evolution](../adl_lite/evolution/) · [Evidence](../adl_lite/evidence/) · [Governance](../adl_lite/maat/) |
| **[agentrsi-core](https://github.com/sunnyang1/agentrsi-core)** | The Rust kernel validates commands, commits task events and rebuilds state. Its Python binding connects the two repositories. | [Python adapter](../adl_lite/kernel_authority.py) · [Kernel binding](https://github.com/sunnyang1/agentrsi-core/blob/main/crates/agentrsi-py/src/lib.rs) |

In authoritative mode, the adapter expects `adr-011-p2.0-migration-v8`. Rust commits the events to SQLite or PostgreSQL. Python builds a view from the returned events. A missing binding or a rejected command stops the write. When reproducing a run, record both repository revisions and the binding contract. The contract identifies the interface, independently of package versions.

The [dashboard](../dashboard/), [FDE extensions](../adl_lite/fde/), [API](../adl_lite/api.py), [CLI](../adl_lite/cli.py) and [MCP server](../adl_lite/mcp_server.py) live in Relay. The [case study](../case_study/), [formal models](../formal/) and [TLA+ specifications](../specs/) cover separate aspects of the implementation.

The [initial evaluation snapshot](../PROVENANCE.md) came from [the earlier FIDES repository](https://github.com/sunnyang1/FIDES/tree/9d5aa61e0da67a9241b3f7b9c89da39524ff6f80). The archive became the starting point of a separate Git history. Use Relay for current research and refer to the upstream revision when tracing the original RealFix inputs.

## From a code change to a verified result

The [FIDES evaluation guide](fides_eval_v0_1.md) connects three checks. **ProxyGauntlet** tests whether misleading gains can pass governance. **ValleyPath** tests whether preserving alternative candidates helps a search cross a neutral step. **[RealFix](../experiments/realfix/)** checks edits in isolated repositories and scores their behavior.

The following are development studies. Each result belongs to its own tasks, controls and scoring rules. The [RealFix status file](../experiments/status.json) tracks the separate benchmark decisions.

| Study | What changed the interpretation |
| --- | --- |
| RealFix P0-10, review and Calibration 01 | Each of four strategies passed 0 of 8 ordinary tasks. The extra lookup fired in 0 of 18 candidates. Its effect when triggered remains unknown. |
| AgentRSI Parallel 01 | **RC02** found no eligible real pairs for the extra-evidence comparison. **FLOW01** tested a shorter edit and verification workflow on fixed examples. Independent checks caught 26 false fixes that passed public checks. **EVAL01** checked request counts, costs and denominators across experiments. |
| FAE-01 to 03 | Compared repository layouts, rules in file names and virtual aliases. Aliases and physical renames passed the same cases in a small pilot. The shared first file choice could make both fail. See the [path study in Chinese](path_contracts_evaluation_zh.md). |
| FAE-04 | Adaptive reading changed estimated cost per successful edit by −17.2% for DeepSeek and +18.2% for Kimi. One task family accounted for both net gains in successful edits. |
| FAE-05 | After offline calibration, exact text replacements delivered 8 more changes than strict diffs across 24 model–task pairs. A separate study favored reading all eight short files when permitted and affordable. |
| FAE-06 | Six model switches exposed a ceiling. Every fixed workflow already solved all eight new tasks for each model, leaving no measurable room for the adaptive workflow to improve. |

## When the executor changes

The [integrated research branch](https://github.com/sunnyang1/Relay/tree/ef31f79966a1088c0c85647ace0a621e08bcf1bc) brings together committed changes from three worktrees. Its offline example runs on local records. Full replications also require the inputs described in each protocol.

| Track | Question and finding |
| --- | --- |
| FIDES · experience handover | Can a successor replay corrections and inspect prior decisions? A candidate method carries its supporting cases. Deployment still requires separate approval. |
| FIDES-ksi · continuity | Can verified cases survive a model change? On 2,400 service requests, a classifier using past labels alone reached 91.54% accuracy. Copying the previous division of work with a weaker model reached 76.17%. The [upstream KSI project](https://github.com/recursive-knowledge/KSI) supplied a research interface. The bridge studies did not establish an extra benefit from KSI. |
| FIDES-rsi · recursive self-improvement | Does an improved selector choose a better successor? In the main forecasting comparison, recursive selection, the original selector and pooled ranking chose the same rule. |
| Olympiad pilot · separate transfer test | On six boards with complete comparisons, updating inherited advice gained 3.00 points on average over starting fresh. Missing responses could reverse the sign. A later offline stress test examined a hand-written fallback on 64 new boards. |

The [research index](../research/README.md) follows the next question. When a rule starts failing, which observation would let the successor decide whether to keep, revise or retire it?
