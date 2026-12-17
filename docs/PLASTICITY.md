# Experimental online adapter

Studio leaves the adapter off during inference. Running `adapt` explicitly performs a supervised, synthetic continual learning experiment. All real logits come from the selected frozen C99 model. Neither model bytes nor the original recurrent state are changed. The intervention changes action scores in this experiment only.

## What is measured

The experimental question is whether a bounded bias update can learn an artificial shift, and how many original decisions it changes. The target generator deliberately belongs to the adapter's hypothesis class. A closed-form solution is available to anyone who knows the target rule. This makes it a useful control for the update mechanism. It provides no evidence of new navigation skill, biological plasticity, improved generalization, or learning from environmental rewards.

Each seed selects action `k = seed mod outputCount`. A synthetic teacher adds 1.5 to that action's logit before argmax. Original labels are the unmodified C99 actions. The learner sees only the shifted action label and its own scores. Each error adds `min(rate, clip)` to the correct action offset and subtracts the same amount from the predicted one. Offsets saturate at ±2. Equal scores favor the first index. The extra persistent learned state costs four bytes per output. Evaluation arrays, replay state and JSON overhead are separate. `checkpointBytes` is the UTF-8 size of the serialized adapter, including its metadata.

An episode starts with zero recurrent state and lasts 16 vectors. `observations` in [adapter.js](../src/plasticity/adapter.js) defines the uint32 seed mixing and LCG. The high 24 bits produce synthetic inputs in [−1, 1). Distinct split constants select training and evaluation streams. A run compares shifted accuracy and original-action agreement on eight identical held-out episodes before and after online updates. Held-out vectors never drive updates. Reusing the evaluation seed to tune settings would contaminate this comparison.

- `before.frozen` and `after.frozen` measure the unmodified action's accuracy against the shifted labels. These should match.
- `adaptive` measures the adjusted argmax against those labels. On a new run, `before.adaptive` equals the frozen score.
- `retention` measures agreement with original actions. `forgetting` is the drop in retention during this run. This is a proxy for forgetting on a constructed task.
- `curve` stores per-episode counts of correct online predictions **before** the update. An interrupted episode can contribute a partial block.

## Reproduction

```sh
node --test tests/plasticity.test.mjs
node tests/plasticity.test.mjs --measure
```

The second command writes [benchmarks/plasticity.json](../benchmarks/plasticity.json). It runs baseline WebAssembly, ROM streaming and compact workspaces on all six bundled models. Each of eight seeds 40 through 47 uses 128 updates or opportunities to update, learning rate 0.02, clip 0.1, a fresh adapter and 128 held-out vectors. Each record includes model, source, runtime and input stream fingerprints. The vectors within a recurrent trajectory are dependent. The following means across seeds are descriptive. This is a preliminary mechanism test.

| Model | Frozen shifted accuracy | Adaptive shifted accuracy | Original agreement lost |
|---|---:|---:|---:|
| PICO-1 | 96.48% | 97.07% | 0.78 pp |
| ASCENT Core28 | 94.92% | 95.41% | 0.68 pp |
| ASCENT Micro14 | 93.65% | 94.92% | 1.66 pp |
| Connectome fixture | 32.03% | 93.46% | 62.50 pp |
| Bias fixture | 36.72% | 91.70% | 57.52 pp |
| AION Nano | 94.92% | 95.41% | 0.68 pp |

The largest apparent gains occur on synthetic fixtures with severe loss of original behavior. At seed 42, ASCENT Core28 produced no improvement and Micro14 lost 3.125 points of original agreement without increasing shifted accuracy. AION and Core28 share the same controller weights and do not count as independent replications.

## API and rollback

```js
import {adapt} from './src/plasticity/adapter.js'

const a = adapt(engine, {seed:42, rate:0.02, clip:0.1, steps:57})
const b = adapt(engine, {seed:42, steps:71, checkpoint:a.checkpoint})
const restored = adapt(engine, {seed:42, steps:0, checkpoint:a.checkpoint})
const fresh = adapt(engine, {seed:42, steps:0})
```

Use a worker for the synchronous loop. Steps can range from 0 to 2,048 per call. The cumulative limit is 100 million. Learning rate is in [0,1] and clipping in (0,1]. The adapter file holds the model body hash, protocol, seed, steps seen, float32 offsets and a CRC-32 for accidental damage. A checkpoint from a different seed or model fails validation. It contains no executable code. CRC-32 cannot authenticate data. For exact continuation keep the model, backend, mode, numeric settings and code fixed. An incomplete episode is reconstructed from its seed with at most 15 extra C99 steps. The function restores the caller's recurrent state on exit, even if the run throws.
