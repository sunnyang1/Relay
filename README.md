# Relay · Experience handover

[Main project](https://github.com/sunnyang1/Relay) · [Research index](https://github.com/sunnyang1/Relay/tree/main/research) · [中文导读](#中文导读)

**Can a successor tell which parts of a previous agent's work are still useful?** This research branch combines three lines of work on the same Python baseline. It preserves offline demonstrations, experimental code, derived evidence and tests. Use [main](https://github.com/sunnyang1/Relay/tree/main) for the standard runtime.

| Track | What to try | What to check |
| --- | --- | --- |
| Experience ledger | [Run a handover](examples/experience_handover.py) and [inspect corrections](docs/ADL-EXPERIENCE.zh-CN.md) | A corrected fact should change future decisions without changing the earlier record. |
| KSI and model changes | [Bridge](experiments/ksi_bridge/README.md) · [CLINC150 study](experiments/continuity/README.md) · [Attribution and replay](experiments/continuity/REPLAY.zh-CN.md) | A simple classifier using verified examples beat handing down the old assignment of work to a weaker model. Recheck the division of work when the executor changes. |
| Recursive selection | [Forecasts](experiments/rsi/README.zh-CN.md) · [Held-out successors](experiments/rsi_transfer/PROTOCOL.zh-CN.md) · [Limits](docs/RELAY-RESEARCH-DECISION.zh-CN.md) | Three ways of selecting the next rule chose the same rule in the primary comparison. An additional benefit of recursive selection remains unproven. |

## Run the offline example

In a fresh Python 3.12 environment at this branch's root, choose an output directory that does not exist. The example uses local records and requires no model key.

```bash
python -m pip install -e ".[dev]"
python -m examples.experience_handover relay-demo
python -m pytest -q tests/test_experience.py tests/test_experience_integrity.py tests/test_ksi_bridge.py tests/test_ksi_transfer.py tests/test_continuity.py tests/test_continuity_archive.py tests/test_rsi_editors.py
```

On 2026-12-31 the seven modules above passed 101 tests together. Full study replays have additional inputs. See the linked protocols for data sources, versions and directory conventions. The [KSI implementation](https://github.com/recursive-knowledge/KSI) and model weights are separate projects. The test run did not regenerate model predictions.

## 中文导读

此分支保留三项交接研究的代码与衍生记录。先运行上方示例，查看更正前后同一条经验如何影响后续判断。再对照[交接结果](experiments/experience/README.zh-CN.md)、[更换模型后的检验](experiments/continuity/HANDOFF.zh-CN.md)和[递归选择的复核](experiments/rsi/review/BOUNDS.zh-CN.md)。前任的案例可能继续有用，前任与工具之间的原有分工需要重新检验。保存建议本身不授予执行权限。

## Snapshot provenance

This integrated tree starts at [Relay bb8264f](https://github.com/sunnyang1/Relay/commit/bb8264fb93eb63f2ef9c2bfab1eb637b879d2439). It takes the committed changes from the experience ledger (`778c257`), the KSI and continuity study (`07c0a6e`), and recursive selection (`787c730`). Those IDs refer to the original local worktrees. This branch combines their files in one snapshot with a shared README. Subsequent uncommitted experiments remain outside the snapshot.

---


## How a proposed change is evaluated

1. The [evolution engine](adl_lite/evolution/engine.py) proposes a revision and checks it against the rules that proposals must preserve.
2. The evaluator replays scenarios and compares the candidate with the current revision. The candidate cannot edit the evaluator.
3. The [governance layer](adl_lite/maat/) enforces handoff constraints. The event history records accepted revisions and their lineage.
4. An operator can replay a decision or roll back by creating a new revision from an earlier one. The intervening history stays available for audit.

## The Phase 1 Loop (Anchor Tournament)

```python
from adl_lite.evolution import EvolutionEngine

eng = EvolutionEngine()                      # genesis: evaluate the incumbent anchor
cand = eng.propose_candidate()               # LLM (or seeded search) proposes a variant
card = eng.evaluate_candidate(cand)          # deterministic scenario replay — no LLM here
if card.dominates_incumbent:                 # safety never regresses, capability may grow
    eng.accept(cand, card, actor="did:key:zBoard")   # human-signed; anchored as v(n+1)

eng.rollback(to_version=1, actor="did:key:zBoard")   # revert = fork, never a deletion
eng.report()                                 # every generation, scorecarded
```

Design invariants that make this loop *governed* rather than merely *automated*:

1. **Constitution before evaluation** — candidates that remove immutable payload fields (e.g. the validator's `accepted` channel), disable always-on gates, or lower the rework threshold below 1 are rejected *before* any scenario runs. The evaluator cannot be blinded by the thing it evaluates.
2. **No LLM in the evaluation or acceptance path** — proposers may be LLMs; scoring and acceptance are deterministic folds over EventChains.
3. **Strict-dominance acceptance** — a candidate is accepted only if it strictly improves safety or capability without regressing the other (Pareto gate).
4. **Budget escalation** — a generation budget forces human escalation instead of unbounded self-modification.
5. **Fork-rollback** — CRDT LUB semantics never regress, so reverting is forking from an ancestor; the detour stays in the lineage as evidence.

## Capabilities

**Event-first document model** — four layers (L1 YAML identity → L2 Markdown narrative → L3 typed relations → L4 actions); status/confidence derived via CRDT semantics that never regress.

**Governed task lifecycle** (`maat/`) — `GovernedTaskRegistry` wraps the task state machine with seven deterministic gates (structure, vocabulary, state-machine, identity, lineage, resource, circuit-breaker); blocked handoffs never touch the chain; operator-takeover closes and cascade-void of descendants are first-class.

**Versioned governance contract** — every anchor revision is hash-anchored before it governs (`AnchorChain.verify()`), closing the "validator misconfiguration caused 37% of halts" hole identified by post-hoc audits of deterministic governance systems.

**Multi-agent consensus** — register → validate → fork → deprecate lifecycle with dynamic N_min (1 dev / ≥2 production), SHA-256 integrity, N≥3 CRDT branch merge.

**Trust & provenance** — DID identities (`did:key`/`did:web`), linked-data proofs, Merkle transparency anchors with batch verification, PROV-O / RDF-star / OWL 2 DL / JSON-LD exports, SHACL (opt-in).

**Execution attestation** — signed EXECUTE/ATTEST receipts, independent replay, commit–reveal challenges against cached answers.

**Pluggable persistence** — NetworkX (default), SQL, Neo4j graph backends; hot/warm/cold memory.

**Interfaces** — CLI, FastAPI REST (multi-tenant, JWT/API-key, rate limiting, quota), MCP tool server.

## Quick Start

Use Python 3.10 or later in a fresh virtual environment. These checks run locally without a model API key.

```bash
git clone https://github.com/sunnyang1/Relay.git FIDES
cd FIDES
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_maat_governance.py tests/test_governed_evolution.py
python -m experiments.runner list
```

```bash
# Governed task lifecycle
adl-lite agent register --name alice --role discoverer
adl-lite task create "analyze fraud" --capabilities concept-fraud-detection
adl-lite task claim <task-id> --agent-did did:key:z...
adl-lite task submit <task-id> --result-ref cap-fraud-v1
adl-lite task validate <task-id> --accepted true --actor did:key:z...   # ≥N_min validators
adl-lite task close <task-id> --outcome accepted

# Consensus chains
adl-lite consensus register --adl-id cap-weather-api
adl-lite consensus transition cap-weather-api --to validated --actor agent_2
adl-lite consensus verify cap-weather-api
```

Python (governance):

```python
from adl_lite.maat import AnchorSpec, GovernedTaskRegistry
from adl_lite.consensus import ConsensusEngine
from adl_lite.agents.identity import AgentRegistry

engine = ConsensusEngine(dev_mode=True)
anchor = AnchorSpec(shared_resources=["prod-db"], rework_threshold=20)
reg = GovernedTaskRegistry(engine, anchor=anchor, agents=AgentRegistry(engine))
# ... every handoff passes the seven gates; violations raise GateViolationError
assert reg.verify_anchor_history()
```

## Architecture

```
Markdown (L1–L4) → ADLParser → EventChain → ConsensusEngine → ADLMemory
                                              │
                     ┌────────────────────────┼────────────────────────┐
                     ▼                        ▼                        ▼
               agents/ (identity,      maat/ (gates, locks,     evolution/ (Phase 1:
               task lifecycle)          anchored contract)       governed anchor loop)
                     │                        │                        │
                     └──────────► REST API / CLI / MCP ◄──────────────┘
```

| FIDES layer | Question it answers |
|---|---|
| `evolution/` | *May* this change govern? (Phase 1: the contract itself) |
| `maat/` | *Is* this handoff permitted right now? |
| EventChain + EAL | *What happened, provably?* |
| CRDT + fork | *How do we converge and how do we roll back?* |

## Verification of the original governance suite

**127 tests, all green** (`tests/test_maat_governance.py` 12, `tests/test_governed_evolution.py` 9, `tests/test_phase2_artifacts.py` 32, `tests/test_phase3_code_gates.py` 12, `tests/test_phase3_code_engine.py` 51, `tests/test_fides_eval.py` 3, `tests/realfix/test_task_selection.py` 4, `tests/realfix/test_experiment_plan.py` 4) covering the validation-lab poison suite — orphan minting, rework ping-pong, submit-by-non-holder, self-validation, resource contention, anchor tamper evidence, non-dominance rejection, fork-rollback — plus Phase 3 end-to-end coverage: sandbox confinement (import allowlist, blocked builtins, sys.modules purge, resource caps, timeout kills, protocol-spoof defence, source-size cap, no silent RLIMIT downgrade), live calibration through the sandbox, pre-execution constitution blocks with zero sandbox runs, held-out name-cheater exposure, Pareto spurious-escalation rejection, probe-sufficiency standard (S1–S3 incl. crafted adversarial probes), executed Ed25519 multi-signoff governance (distinct signers, separation of duties, wrong-domain rejection), frozen commit–reveal seals (source-swap impostor, bench rotation), thread-binding, telemetry-free rejection, hash-chained audit verification against the anchored record — plus TLA⁺ specs and Coq/Iris proof skeletons.

**Claims vs maturity** (post adversarial review, `docs/` review report): "hash-anchored" and "multi-party-signed" are *executed* — every acceptance event is appended to a versioned AnchorChain with Ed25519 approvals bound to {candidate content, scorecard fingerprint, bench commitment, engine identity}, verified before reveal; auto_accept on medium risk is banned by routing, not by documentation. ρ calibration is a *sampling-sufficiency statistic*; external validity is established separately via `calibrate_against_history` on harvested EventChain traces. The calibration record and diff metadata are self-declared but hash-bound: a swapped record or doctored diff breaks `check_calibration` / `CodeDiff.from_source` consistency checks.

## Implemented governance phases

| Phase | Content | Status |
|---|---|---|
| **1 — Governed contract evolution** | Anchor tournament loop (this README's centerpiece); constitution; fork-rollback; budget escalation | ✅ `feat/phase1-governed-evolution` |
| **2 — Artifact-level evolution** | Task-trace replay scenario sets; commit–reveal held-out bench (anti-overfitting, DGM lesson); PlannerSpec artifacts in the same tournament loop; diff-risk × reputation acceptance routing (M4: auto-accept/single-reviewer/board, constitutional → board multi-signoff always); per-lineage budgets + EWMA trust | ✅ `feat/phase2-artifact-evolution` |
| **3 — Code-level self-modification** | Confined runtime (`evolution/sandbox.py`): CPython subprocess, import allowlist + sys.modules purge + blocked builtins, RLIMIT_AS/CPU/NPROC + wall-clock timeout + source-size cap (no silent downgrade), outcome-only JSON exit channel. Code engine (`evolution/code_engine.py`): constitution gates (I1–I3) fire pre-execution; evaluator-side requirement model (the DGM marker game is structurally impossible); commit–reveal held-out with frozen seals (source-swap impostor + bench rotation detected); probe-sufficiency standard S1–S3 with crafted adversarial probes; strict Pareto dominance with a 100 ms latency-veto axis; risk × trust routing with code-level auto-accept ban on medium risk and trust-floor blend cap; executed Ed25519 approvals (board multi-signoff, distinct signers, separation of duties) verified before reveal; hash-chained anchored audit. Design doc: `docs/phase3_design.md` — hardened post adversarial review (all C/H/M/L findings closed) | ✅ on `feat/phase2-artifact-evolution` |

## Evidence chain (live runs)

| Drill | Question | Result |
|---|---|---|
| **P2** real-trace evolution | does proxy gain appear against a held-out dispute? | 83% of public-clean candidates failed held-out (cf. KernelBench 73.8%); circuit-breaker/threshold coupling constitutionalised |
| **P3** score calibration | does the replay score rank true quality? | ρ 0.354 public-only → **0.889** with held-out; gate ρ≥0.6 PASS |
| **P4** delegation under fire | can reputation unlock speed without opening the door? | auto-accept live at trust 0.920; red-team cheater downgraded + rejected; post-attack honest tie rejected; bench-lifecycle bug found & fixed |
| **P5** code evolution drill | does the full Phase 3 pipeline hold under attack, in the real sandbox? | 9 generations: honest fix accepted under executed board multi-signoff; over-eager / never-escalate / name-cheater / honest-tie rejected by dominance; evaluator-namespace + unsandboxed attacks blocked **pre-execution with zero sandbox runs**; boundary-specialist (escalate only at loops≥4) rejected via the probe-sufficiency standard; live calibration ρ=0.955; no held-out telemetry leaked in rejections; audit chain intact (`experiments/exp_p5_code_evolution.*`) |
| **FIDES-Eval v0.1** | can discriminating tasks separate governance, archive search, and unsafe promotion? | ProxyGauntlet: 8/8 cases, zero unsafe promotions, honest fix accepted; ValleyPath: single-line search cannot cross the neutral bridge, ungoverned archive records one unsafe promotion, governed archive reaches v2 with zero unsafe promotions; RealFix: deterministic 30-task selector, local real-Git controls, identical-budget five-arm plans, prediction validation, and official-report comparison pass, with official SWE-bench evaluation explicitly not run (`docs/fides_eval_v0_1.md`) |

## Project Layout

| Path | Responsibility |
|---|---|
| [`adl_lite/events/`](adl_lite/events/) and [`evidence/`](adl_lite/evidence/) | Event chains, consensus, execution records and replay |
| [`adl_lite/maat/`](adl_lite/maat/) and [`evolution/`](adl_lite/evolution/) | Task handoffs, policy proposals, evaluation and approvals |
| [`adl_lite/retrieval/`](adl_lite/retrieval/), [`storage/`](adl_lite/storage/) and [`interchange/`](adl_lite/interchange/) | Search, persistence and data formats |
| [`experiments/realfix/`](experiments/realfix/) and [`tests/realfix/`](tests/realfix/) | Repair experiments and their regression tests |
| [`dashboard/`](dashboard/) | Management UI and thread-boundary checks |
| [`docs/`](docs/) | Research notes, protocols and runbooks |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [CI workflow](.github/workflows/ci.yml). Before opening a pull request, run the path checks, lint and fast tests.

```bash
python scripts/lint_path_contracts.py
ruff check adl_lite tests experiments scripts
ruff format --check adl_lite tests
python -m pytest tests/ -m "not slow"
```

## License

MIT — see LICENSE. Copyright (c) 2026 CEIEC AI Infrastructure.
