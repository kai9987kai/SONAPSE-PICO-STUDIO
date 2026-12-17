# Training and compression

**The 2,184-byte student lost most of its teacher's clean navigation ability.** In the larger run it completed 15 of 128 clean layouts. ASCENT Core28 completed 86 of the same 128. The student passes its own numerical replay checks. Those checks establish that the exported policy executes as trained, even when the policy makes poor decisions.

## Which tool to use

* The browser [converter](../src/models/conversion.js) requantizes multi-row tensors to signed INT4 or INT8. It derives a positive FP16 scale from each row's peak magnitude, zeros weights below the chosen magnitude threshold, and retains single-row tensors. It runs the original and derivative through the same C99 backend on identical observations, recording action changes, state and logit differences, byte counts, and the resulting fraction of zeros. This supports rapid **post-training** tests. Requantizing an already compact tensor may increase size or error. The dense format stores zero codes too.
* The [Python companion](../python/train.py) fits a narrower GRU on CPU with PyTorch and exports `.pico` v1. Its teacher must implement the [55-input GridWorld contract](NAVIGATION.md), with four actions and 1–512 hidden units. Input files are capped at 4 MiB. Shape alone cannot prove sensor semantics. The trainer rejects connectomes, arbitrary framework checkpoints, and PICO v2. It never executes model-supplied code. The C99 runtime performs inference only.

## Run from the repository root

This guide also accompanies deployment exports. The training scripts, source links and study files below refer to the full Studio source tree. The deployment ZIP contains only the inference kit and selected documentation.

The recorded environment used Python 3.12.10, NumPy 2.4.3, PyTorch 2.11.0+cpu and a single CPU thread. Use an isolated environment with a compatible CPU wheel. Installation may require network access, while fitting and evaluation work offline with the dependencies installed.

```sh
python -m pip install -r python/requirements.txt
python -m pip install ziglang==0.17.1
python scripts/compile.py
python -m unittest discover -s tests -p test_training.py
```

Each new job requires a fresh output directory. The first command fits the pilot. The second evaluates its export with Node and the native CLI. The remaining two reproduce the extended run.

```sh
python python/train.py --teacher models/ascent.pico --out runs/pilot --hidden 12 --train 64 --eval 24 --epochs 8 --prune 0.1 --bits 4 --noise 0.05 --seed 42 --lr 0.005 --qat
node python/verify-export.mjs runs/pilot
python python/train.py --teacher models/ascent.pico --out runs/extended --hidden 12 --train 512 --eval 128 --epochs 24 --prune 0.1 --bits 4 --noise 0.05 --seed 42 --lr 0.005 --qat
node python/verify-export.mjs runs/extended
```

Open `student.pico` in Model library. For the navigation environment, confirm the adapter for this new model. Compare its file SHA-256 against `report.json → models → student → sha256`. The [export verifier](../python/verify-export.mjs) also checks the trace digest and pinned runtime revision. It writes JSON to standard output and exits with a failure if any execution mode exceeds tolerance or changes an action. The tests cover format rejection, projected recurrence, exact same-environment resume, and the AION/Core28 weight identity.

## Resume and inspect a run

The CLI prints the mean loss for each epoch. A completed epoch atomically replaces `checkpoint.bin`. This KD01 checkpoint contains JSON configuration, loss history, float32 parameter arrays, both Adam moments, and a SHA-256 footer. The optimizer step is reconstructed from batch count and epoch. This file is separate from the PST2 inference checkpoint.

Resume only a working copy. For example, after the pilot, the following trains two more epochs.

```sh
python python/train.py --teacher models/ascent.pico --out runs/pilot --hidden 12 --train 64 --eval 24 --epochs 10 --prune 0.1 --bits 4 --noise 0.05 --seed 42 --lr 0.005 --qat --resume
```

`--epochs` is the total target. Keep the training script, upstream files, teacher, dependencies, seed, datasets and other settings fixed. Mismatches fail validation. Training uses a deterministic per-epoch permutation. The job regenerates its observations and checks their digest before resuming. Calling with zero epochs makes a projection and export control without an optimizer checkpoint.

The CLI preserves `report-<id-prefix>.json` at each completed evaluation and updates `report.json` plus the models, checkpoint and trace at their usual names. Copy the entire output directory before continuing if you need to retain earlier binaries. Each report contains the loss series, split configuration, source and model hashes, per-episode results, paired counts and fixed-input replay. Size targets use strict decimal byte thresholds of 1,000,000, 128,000, 32,000, 10,000, 5,000 and 1,000. Both recorded students meet the first five.

## Method

1. Rank teacher units by output-column norm and retain the top `--hidden` units, slicing the corresponding reset, update and candidate rows together with the recurrent columns and biases. This structured reduction initializes the student.
2. Roll out the unmodified teacher on clean 13×13 worlds. Independently flip each of the 50 map bits for the student's input with probability `--noise`. Previous action and pickup remain those of the clean teacher. The student learns from teacher trajectories, so it sees limited examples of recovery after its own errors.
3. Optimize all student parameters with Adam, 16 episodes per batch, global gradient norm clipped to 1. Ignore padding. The loss is 0.5 times hard teacher-action cross-entropy plus 2 times the KL divergence from teacher to student at temperature 2. With `--qat`, the forward pass uses the ASCENT fake quantizer and straight-through gradients. Without it, training uses FP32. Export accepts 4, 8, 16 or 32 bits. Non-FP32 exports use FP16 biases.
4. After fitting, prune the lowest absolute entries independently in each of `w_ih`, `w_hh` and `head_w`. `--prune 0.1` zeros the first floor(0.1 × entries) of each sorted matrix, including existing zeros. This changes function without adding a sparse kernel.
5. Evaluate all exported variants with the ASCENT NumPy reference. Success requires collecting all five resources within 60 steps. Reset each policy on each layout. For the recorded seed, training begins at layout 10,042 and validation at 1,500,000. Layout fingerprints must be unique across both splits. The evaluation includes both closed-loop rollouts and replay on identical control observations.

## Recorded results

Each cell counts successful layouts. The pilot uses 24 validation seeds. The extended run uses 128 and includes the pilot seeds.

| Run | Bit flips | Teacher | Projection | Fitted FP32 | Pruned FP32 | INT4 student |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 0% | 17 | 0 | 2 | 2 | 2 |
| Pilot | 5% | 2 | 2 | 5 | 2 | 4 |
| Extended | 0% | 86 | 4 | 19 | 15 | 15 |
| Extended | 5% | 14 | 2 | 11 | 17 | 17 |

The 4,888-byte teacher shrank by 55.3%. The three FP32 derivatives each occupy 10,696 bytes. Loss fell from 2.7024 to 1.6612 in the pilot and from 2.2317 to 0.8717 in the extended run. On clean layouts the extended student's largest deficit was already visible before pruning or quantized export. It chose a different action on 1,096 of 5,989 clean teacher observations. With noise, the exported policy beat the teacher on 15 layouts and lost on 12, with 101 ties. This small difference leaves a robustness gain unresolved.

* [Pilot report](../benchmarks/training/pilot/report.json) and [runtime checks](../benchmarks/training/pilot/parity.json)
* [Extended report](../benchmarks/training/extended/report.json) and [runtime checks](../benchmarks/training/extended/parity.json)

Both `student.ptrc` files cover the first four clean validation episodes, 240 steps each. All eight mode/workspace pairs passed on native C99 and both WebAssembly builds. All actions agreed and the worst absolute logit error was 9.54 × 10⁻⁷. These are single-seed exploratory results with overlapping layouts, possible upstream teacher exposure and no locked test. Before recommending a smaller controller, evaluate multiple independent training seeds against the same teacher and an independently frozen split.

The companion includes [ASCENT](../python/ascent/LICENSE) `env.py`, `policy.py` and `pico.py` by Kai Piper and contributors, under MIT, at `81e0e51669c0667c80bf7016ff7dccf004269fb9`. Its [source hashes](../fixtures/catalog.json) and the [teacher manifest](../models/manifest.json) identify the inputs. Preserve these notices with redistributed code and derivatives.
