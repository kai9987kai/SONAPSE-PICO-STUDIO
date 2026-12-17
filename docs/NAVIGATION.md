# GridWorld and shared recurrent agents

The simulator uses PICO's trained observation and action convention. Start with **PICO-1**, a single agent, grid motion, seed 42, side length 13, 18% walls, five resources and a 60-tick horizon. Run clean, then replay with 5% independent map-bit flips. In the reference noise regression this controller finishes the noisy episode with three resources at tick 60. Each decision comes from the selected model's C99 inference step.

## Adapter contract

| Input indices | Meaning |
| --- | --- |
| 0–24 | Agent-centered 5×5 wall mask in row-major order, north up. Outside the map counts as wall. |
| 25–49 | Matching resource mask, zero beyond the map. |
| 50–53 | Last attempted action as one-hot values. Initially all zeros. |
| 54 | One if the previous move collected a resource. Initially zero. |

The maximum raw logit determines the action. Indices 0, 1, 2 and 3 mean up, down, left and right respectively. A blocked move still sets the previous action. Noise independently flips the first 50 bits. The other five inputs retain the controller's actual action and pickup history.

Use the adapter only with matching semantics. The [manifest](../models/manifest.json) identifies PICO-1, ASCENT Core28, ASCENT Micro14 and AION Nano as compatible. AION Nano repeats Core28's decoded weights under different file metadata. A custom 55-input, four-output policy still needs an explicit semantic check. The two synthetic fixtures exercise numerical code and cannot navigate this environment.

## Replay

Run from the repository root with the supplied baseline WASM and a current Node runtime.

```sh
node --test tests/navigation.test.mjs
node scripts/arena.mjs
```

[The tests](../tests/navigation.test.mjs) run the controller in closed loop. They compare every observation, selected action, terminal step and success to 50 historical TEST0 episodes per distinct trained controller, for 150 episodes and 6,790 steps. The separate noisy seed-42 regression checks the input digest and complete action sequence against the Python reference, including rejection of an unreachable map. Additional tests cover journal corruption, cross-mode restore, frozen sessions, schedule changes and repeated 32-agent worlds. Use [PTRC verification](RUNTIME.md) for the complementary fixed-input numerical check.

The generator in [pcg.js](../src/simulation/pcg.js) implements the single unsigned 32-bit seed subset of NumPy's SeedSequence and PCG64 XSL RR 128/64, bounded integer sampling and sampling without replacement. It consumes wall draws for all cells before enforcing borders. Both layout selection and noisy sensors follow the same stream. An event stream seeded by `seed XOR 0x57cdef40` supplies additional spawns, hazards and resource movement. The simulator retries unreachable layouts up to 128 times. The original [SONAPSE-PICO](../models/LICENSE-PICO) environment by Kai Piper is pinned at `fce93a2b2f1f2720658cb821a4a08e1d03bb2ace`. Preserve its MIT notice and those in `pcg.js` for Melissa O'Neill and the NumPy Developers.

## What the measurements establish

The [recorded run](../benchmarks/navigation.json) pairs clean and noisy layouts on validation seeds 1,500,000–1,500,063. The controller starts each episode with zero state. Success means collecting all five resources within 60 steps. The action records and paired outcomes are in `runs[].result.pairs`. The noise delta is noisy success rate minus clean success rate.

| Controller | Clean | 5% noise | Change in percentage points | Clean-only / noisy-only wins |
| --- | ---: | ---: | ---: | ---: |
| PICO-1 | 45/64 | 3/64 | −65.63 | 42 / 0 |
| ASCENT Core28 | 42/64 | 6/64 | −56.25 | 36 / 0 |
| ASCENT Micro14 | 43/64 | 7/64 | −56.25 | 37 / 1 |

All three controllers deteriorated substantially. Layout pairing controls initial conditions, but once policies choose different actions their future observations can differ. The small noisy counts provide little evidence to rank controllers by robustness. These validation layouts overlap [training evaluations](TRAINING.md). They are unsuitable as an independent test set.

The second experiment measures **aggregate inference calls per second** in 41×41 team worlds with 64 resources, seed 1,500,000 and a 32-tick cap. It uses one worker, up to 32 allocated sessions, FP32 mode, compact scratch and baseline WASM on Windows ARM64, Node 24.13.1, Snapdragon X Plus. Entries are the median of five runs after one warmup for each population, rounded to whole calls per second.

| Controller | 1 agent | 8 agents | 32 agents |
| --- | ---: | ---: | ---: |
| PICO-1 | 7,126 | 6,519 | 6,469 |
| ASCENT Core28 | 102,597 | 94,246 | 101,603 |
| ASCENT Micro14 | 172,321 | 123,791 | 188,937 |

These short samples include sensing, controller calls, action collection and movement. They exclude layout construction, rendering and worker messaging. The run times vary with host load. Inspect `population[].samples` for actual calls, ticks, elapsed milliseconds and ticks per second. No sustained real-time population guarantee follows from these measurements. Running the script replaces the JSON receipt with current host and timing data.

## Experiments outside the trained task

[The Arena API](../src/simulation/navigation.js) accepts 7–63 cells per side, a horizon of 1–512 ticks, 1–64 resources and up to 64 hazards, subject to available space. It supports 1–128 session IDs per episode. Each agent has a separate recurrent state, action history and trail. Agents share immutable weights and sequentially reuse one scratch area. The model is uniform within each world.

* **Scheduling.** All active agents due on a tick sense the same pre-move world. One update is due per tick by default. Staggered agents have periods of 1, 2 or 3 ticks by ID. Entering a hazard adds one tick of delay. The controller has no explicit hazard sensor.
* **Motion.** Grid mode moves one cell. Continuous mode uses a 0.625-cell stride with cell-based collision, sensing and pickup. Agents can overlap. With drift enabled, a resource moves periodically to another unoccupied reachable cell if space permits.
* **Team and race.** Team completion uses the shared resource pool. Race winners are all agents tied for most pickups when the episode ends. The lower session ID receives a simultaneous contested pickup. This deterministic rule can bias competitive outcomes.
* **Communication.** An optional majority vote reconciles overlapping in-bounds sensor readings before inference. Ties retain the original observation. This mechanism uses known coordinates. It is an external filter, with no learned language or added controller inputs.
* **Persistence.** `Arena.save()` records initialization options, tick, birth/removal events, action histories and a native PST2 checkpoint per agent. `Arena.restore(engine, journal)` reconstructs world and random streams by replaying bounded action histories. It checks checkpoint identity and integrity, rolling back on failure. Retiring a session leaves its history and state intact. New agents take unused IDs.

Use a dedicated model instance for an arena, since construction and trial resets change session states. A saved world requires the same model digest, enough allocated sessions and the same environment implementation for exact continuation. The communication, race, drift, hazard and fractional-stride modes are transfer experiments. The historical traces establish the original single-agent grid behavior.
