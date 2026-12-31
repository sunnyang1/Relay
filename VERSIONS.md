# Relay version record

[Project map](docs/PROJECTS.md) · [Research index](research/README.md) · [Package changelog](CHANGELOG.md) · [Machine-readable record](research/snapshot.json)

## 2026-12-31 · Research snapshot

Use the three revisions together when comparing results. The snapshot date identifies a collection of studies. Each software package keeps its own version.

| Component | Revision | Scope |
| --- | --- | --- |
| Relay | The commit containing this record, based on [bb8264f](https://github.com/sunnyang1/Relay/commit/bb8264fb93eb63f2ef9c2bfab1eb637b879d2439) | The main branch adds research materials and guides. Its Python runtime is unchanged. |
| Handover study | [ef31f79966a1088c0c85647ace0a621e08bcf1bc](https://github.com/sunnyang1/Relay/tree/ef31f79966a1088c0c85647ace0a621e08bcf1bc) | The separate `research/handover-2026.12.31` branch combines committed experience, KSI and recursive selection experiments. Its README lists the three local source revisions. |
| Rust kernel | [dab350f6294960521fd5efd0561ef27ba495135e](https://github.com/sunnyang1/agentrsi-core/tree/dab350f6294960521fd5efd0561ef27ba495135e) | [Compatibility record](https://github.com/sunnyang1/agentrsi-core/blob/dab350f6294960521fd5efd0561ef27ba495135e/docs/COMPATIBILITY.md). Crates remain at `0.1.0`. Python and Rust both expect `adr-011-p2.0-migration-v8`. |

The [earlier FIDES evaluation](PROVENANCE.md) is a source record. The current Python distribution uses `adl-lite` and imports as `adl_lite`. In this baseline [package metadata](pyproject.toml) declares `0.9.0-alpha` and the [runtime string](adl_lite/__init__.py) is `0.9.0-alpha.maat-dev`. Pin the Git revision for reproduction. Reconcile the two fields before the next package release.

### What was checked

- In the main snapshot, `python -I -B research/check_summaries.py` recalculated the five table comparisons. The two Python quick-start test modules passed 21 tests.
- [State discovery](research/state-discovery/README.md) rebuilt the pilot and ten formal batches. All 24 tests passed and the audit reproduced 244, 70 and 0 timely repairs out of 256.
- In the handover snapshot, the seven documented test modules passed 101 tests and the offline example produced a report. The full model runs were not repeated.
- The kernel check covered 59 Rust tests in four crates and 99 Python tests with a previously built v8 binding. Seven tests required the optional `faiss-cpu` dependency and were skipped. No new wheel or live PostgreSQL validation was part of this check.

### Maintaining the next snapshot

1. Start from the current default branch. Keep experiments with runtime changes on a separate branch until reviewed. Record the exact commits used for the Python code, study branch and kernel.
2. Update both language indexes and the changelog. Label protocols, development pilots, held-out results and negative findings. Preserve the earlier evidence and publish a correction as a new commit.
3. Run the listed checks and record skips. The [manifest](research/snapshot.json) lists SHA-256 digests of the research files except itself. Verify from the root with `python -I -B research/verify_snapshot.py`. Regenerate that manifest when the evidence changes, after reviewing each input.
4. Use a dated research identifier such as `research-YYYY.MM.DD`. Reserve `v*` tags for package releases, which trigger the [software release workflow](.github/workflows/release.yml). When citing an experiment, include its commit and file path.

## 中文说明

本次按研究日期归档。主分支提供导航、结果表与可重跑的状态发现实验。交接研究分支保留三个工作树中已提交的实验代码，Rust 内核单独维护。对应提交见上表。Python 打包版本和运行时字符串存在历史差异，复现时请使用 Git 提交号。下一次软件发版前应统一两处版本。

后续更新请保留历史证据、在新提交里记录更正，并同步中英文索引。研究快照使用日期，软件发布单独走版本流程。核验命令会检查清单中每个文件的原始字节，完整实验需要分别执行文档中的重放步骤。
