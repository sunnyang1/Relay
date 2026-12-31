# When should an agent repeat a measurement?

[中文全文](README.zh-CN.md) · [Research index](../README.md) · [Protocol](SCHEDULE-PLAN.zh-CN.md) · [Pooled results](evidence/monitoring.json)

A simulated device has two buttons and a noisy readout. A learner inherits an accurate four-state model. Without announcing the change, the simulator splits a state. The learner must notice that the old map no longer explains the readings and test a replacement. Only the evaluator sees the change time and the true machine.

**The order of questions changed how quickly the learner recovered.** The learner could compare two histories that ended in the same old state. A persistent difference was a reason to keep probing. When the evidence faded, the adaptive policy moved on. The other policies either rotated after every pair or stayed for 32 pairs. All three had the same 75 questions, evidence threshold and repair procedure.

| Question policy | Recovered in 1,000 readings | Recovered by end of run | Median readings on success |
| --- | ---: | ---: | ---: |
| Rotate after each pair | 0/256 | 255/256 | 3,331 |
| Repeat for 32 pairs | 70/256 | 253/256 | 1,919 |
| Follow a persistent difference, up to 50 pairs | **244/256** | 255/256 | **677** |

A successful repair must have the minimum state count and predict the correct output sign for **every input sequence**. Cost starts at the hidden change and includes waiting for an alarm and independently measuring the replacement. Both independent batches reached 122/128 within budget under adaptive questioning. Of the 12 misses, 11 finished late and one abstained. The final counts for adaptive questioning and rotation were equal.

## Reproduce from the repository root

Use a fresh environment. The reference run used Windows x64, CPython 3.12.16, NumPy 2.5.5 and a default CSV field limit of 131,072. No model service, Rust build, or private dataset is required.

```bash
cd research/state-discovery
python -m pip install -r requirements.txt
python -B -m unittest
python -B reproduce.py --jobs 4
```

The last command runs in a temporary directory. To keep the generated traces, append `--output replay-01` with a new directory name. The [driver](reproduce.py) regenerates the pilot and ten formal batches, checks [uncompressed observation digests](evidence/observations.json), compares the formal summaries and runs [the audit](verify.py). Expect `All requested checks passed.` Byte-level comparisons can depend on line endings, floating-point behavior and the compression library. Preserve the published files when investigating a mismatch.

For a fast inspection, open [batch 1](evidence/schedule1.json) and [batch 2](evidence/schedule2.json). Under `results.split` add `by_limit["1000"]` across batches separately for each policy. The [pooled table](evidence/monitoring.json) gives the medians across successful runs. Averaging two medians would change the statistic.

## What the design assumes

The device can be reset. Transitions are deterministic and stable after the change. The learner knows the noise model and a five-state upper bound. It can test action sequences up to eight buttons during repair. These are simulated machines. The protocol was recorded locally before the new samples, without external preregistration.

The [CSV check](CSV.zh-CN.md) illustrates the boundary. A finite graph handled short inputs but missed a field-length limit on long ones. Researchers supplied a counter as an additional hypothesis. Whether an agent can discover and reuse that concept on its own remains open.

[Design history](decisions.tsv) · [Monitoring argument](MONITOR.zh-CN.md) · [Controls and misses](SCHEDULE.zh-CN.md) · [Original verification log](verification.log)
