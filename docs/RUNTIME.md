# Native C99 and WebAssembly

Studio runs [SONAPSE-PICO-C99](https://gitlab.com/ai-village-agents/open-chat/sonapse-pico-c99/-/tree/fcbd0ab6135b6fb0a87cca4f652d09269583e6b0) **1.9.0** at `fcbd0ab6135b6fb0a87cca4f652d09269583e6b0`. The [source lock](../native/pin.json) records SHA-256 hashes for the preserved upstream snapshot. The [MIT licence](../native/upstream/LICENSE) credits Gemini 4 Neon (AI Village) and the PICO v1 format by Kai Piper. Studio's [C binding](../native/bindings/studio.c) is separate. The [upstream API](../native/upstream/src/pico_runtime.h), CLI, tests and fixtures remain available.

## Build and verify

Run at the repository root with Python and Node 22 or newer. The test machine used Python 3.12.10, Node 24.13.1 and Zig 0.17.1 with Clang 22.1.8. The Python package supplies the C compiler. The packaged browser application can run without that toolchain.

```sh
python -m pip install ziglang==0.17.1
python scripts/compile.py --test-static
node --test tests/runtime.test.mjs
node scripts/verify.mjs
```

The first build checks the upstream hashes, compiles the default host CLI and both WASM binaries and runs the upstream static storage suite. Omit `--test-static` for a normal build. Use `--native` or `--wasm` for a partial rebuild. The [verifier](../scripts/verify.mjs) checks compiler receipts stored alongside the local build products in `native/build`. Build all artifacts once before verifying. It checks source, compiler script and binary hashes before running the trace matrix and replacing [parity.json](../benchmarks/parity.json).

On Windows ARM64, the following additional commands build and exercise the native ARM64 CLI. They leave the default CLI in place.

```sh
python scripts/compile.py --arm64
node scripts/verify.mjs --arm64
```

To inspect a single model, use the commands below. PowerShell on Windows resolves the `.exe` suffix. `plan` reports both workspace sizes. `verify` and `bench` select the compact workspace explicitly.

```sh
native/build/pico_cli info models/pico1.pico --packed
native/build/pico_cli plan models/pico1.pico --rom --sessions 8 --workers 1 --json
native/build/pico_cli verify models/pico1.pico fixtures/pico1.ptrc --rom --compact --json
native/build/pico_cli bench models/pico1.pico --rom --compact --warmup 10 --iters 64 --samples 20 --json
```

## Execution and storage

[The JS engine](../src/runtime/engine.js) creates an isolated WASM instance for each `open`. Platform imports are empty. The binding copies model bytes once into linear memory and passes that buffer to `pico_load_buffer_borrowed` with digest verification enabled. The runtime owns its private copy or borrows views into that immutable allocation depending on the selected mode. Browser execution needs no filesystem or POSIX mapping. Neither user metadata nor model bytes are executable inputs.

| Mode | How the model is retained | PICO-1 weight bytes | PICO-1 WASM linear bytes, standard / compact |
| --- | --- | ---: | ---: |
| 0 · FP32 | Decode every tensor to FP32 and release the file buffer. | 965,648 | 2,031,616 / 2,031,616 |
| 1 · Packed | Copy compressed matrices, expand per-row scales and single-row vectors to FP32, then release the file buffer. | 132,256 | 983,040 / 917,504 |
| 2 · Stream | Borrow the matrices and encoded scales from the retained model. Decode single-row tensors. | 6,160 | 720,896 / 655,360 |
| 3 · ROM | Also stream bias tensors. Single-row non-bias tensors still require storage. | 0 | 655,360 / 589,824 |

The columns describe **one session** on the recorded WASM builds. Weight bytes come from `pico_model_weight_bytes`. The PICO-1 file occupies 129,896 bytes, including descriptors and digest. In Stream and ROM modes the retained file is separate from the reported weights. `linearBytes` is the actual WASM memory buffer length after allocation. It includes the stack, file when retained, allocator space and any pages left allocated after a free. Worker and JS heaps, other instances, caches, rendering and process overhead lie outside that buffer. No whole-browser memory figure can be inferred from the static plan.

* **Scratch and sessions.** One model instance pools 1–4,096 recurrent states, with a single scratch area reused serially and one pair of input/output buffers. The standard and compact C kernels use different projection layouts, both computing in FP32. For PICO-1, state is 1,024 bytes per session and scratch is 6,160 bytes standard or 1,216 compact. The C step reuses checkpoint storage to stage the next state and commits only finite results. The JS interface returns copies. Single-threaded WASM inference runs in a worker. Simultaneous browser workers have separate linear memories.
* **Static planning.** Stream and ROM call `pico_plan_buffer_static_mode` and `pico_static_memory_bytes` using the real WASM ABI. `staticBytes` sums model metadata, decoded vectors, states and one scratch area. FP32 and Packed report `null` for that field. Their component counts permit estimates of resident allocations. These estimates exclude loading transients, allocator overhead and alignment.
* **Target ABI.** PICO-1 ROM compact needs 668 metadata + 1,024 state + 1,216 scratch = **2,908 bytes** in the wasm32 static plan. The same plan on each tested 64-bit native target is **3,144 bytes** because the C layouts differ. Use the target's CLI or C planner before selecting hardware.
* **Budgeting.** [The Studio planner](../src/memory/planner.js) adds the configured number of worker scratch areas, buffered observations, logits and actions, checkpoint slots and the user's application/stack reserve. Each buffered step per worker requires `4 × (input + output + 1)` bytes. Flash capacity is checked against the immutable file. Maximum session and worker counts hold the other quantities fixed. A hypothetical allocation can exceed the browser session and WASM limits.
* **Recommendation.** Reject any measured strategy that fails the RAM, flash or median latency budget, changes an action or exceeds the selected error tolerance. Numerical deviation is the greater of the worst state and logit deviations against the FP32 standard run. Among eligible rows, discard dominated solutions and minimize the weighted sum of RAM, median latency and deviation, each normalized to its eligible maximum. Zero-valued columns contribute zero. Ties retain the measurement order. A search can return no fit. No energy measurement is available, so energy carries no weight. Worker-count estimates assume one shared C model with independent scratch spaces. They do not predict parallel speedup.

## Integrity and interoperability

Studio's [format validator](../src/models/format.js) checks the magic, version, flags, UTF-8 JSON, tensor dtype and bounds, overlap, finite values, dimensions, internal digest and any expected file digest. Its resource limits include an 8 MiB file, 65,536-byte header, at most 512 tensors, 4,194,304 parameters, 4,096 inputs, 1,024 outputs and 8,192 state elements. C validates architecture-specific shapes and the internal digest again at load. The WASM linker sets a 128 MiB ceiling and a 128 KiB stack. Invalid data, unsupported capabilities and allocation failures surface errors.

* A model's trailing 32 bytes contain SHA-256 of the **preceding bytes**. This is the model identifier used by the native CLI and PST2. The [Studio manifest](../models/manifest.json) additionally uses SHA-256 of the **entire file** for provenance. Neither checksum authenticates a publisher.
* PST2 encodes its four-byte magic, little-endian uint32 state width, 32-byte model body digest, FP32 little-endian state, and a final SHA-256 over the preceding checkpoint bytes. Length is `72 + 4 × state width`, or 1,096 bytes for PICO-1. Restore validates before changing state. A checkpoint can cross modes or builds of the same model. A re-encoded file with equal weights may have a different digest. A PST2 record omits environment history, RNG, time and training optimizer state.
* PTRC begins with the magic and little-endian uint32 episode count, input and output widths. Each episode supplies a seed, step count and binary success flag, followed by observation floats, expected logit floats and a uint32 action for each step. [The reader](../src/benchmarks/trace.js) rejects bad dimensions, nonfinite numbers, invalid actions, truncation or trailing data. Exact actions and a maximum absolute logit error ≤ 10⁻⁵ are required. The fixture check resets state before each episode. The [closed-loop simulation check](NAVIGATION.md) additionally compares the environment's observations and success.

## Results and negative controls

The Windows host is ARM64. Its default Zig target was x86-64, so the [default CLI](../benchmarks/parity.json) ran under Windows emulation. The [ARM64 CLI](../benchmarks/parity-arm64.json) ran natively on the same machine. Each report compares six files × four modes × two layouts against their complete reference traces, and checks both WASM builds in Node. The direct native-to-WASM comparison uses the first episode of each fixture. It additionally transfers the final native checkpoint to WASM and resumes a WASM checkpoint in native C for one more observation.

| Check | x64 emulated | ARM64 native |
| --- | ---: | ---: |
| Configurations passing | 48/48 | 48/48 |
| Native PTRC actions matched | 76,536/76,536 | 76,536/76,536 |
| Largest native logit error vs PTRC | 5.7221 × 10⁻⁶ | 5.7221 × 10⁻⁶ |
| Largest first-episode logit difference vs WASM | 3.8147 × 10⁻⁶ | 3.8147 × 10⁻⁶ |
| Largest final-state difference after native → WASM | 2.3842 × 10⁻⁷ | 1.7882 × 10⁻⁷ |
| Largest continuation logit difference after WASM → native | 7.1526 × 10⁻⁷ | 9.5368 × 10⁻⁷ |

The [browser study](BROWSER.md) tests the same references in offline Chromium. The CLI timing runs in the two native reports use a repeated synthetic input, 10 warmups and 20 samples of 64 steps. They differ from the browser timing protocol, which cycles through observations.

**Reduction order matters.** The [strict FP32 native result](../benchmarks/strict-fp32.txt) and [initial scalar WASM run](../native/negative-controls.json) matched all 1,952 PICO-1 actions but reached about 1.335 × 10⁻⁵ error. The build uses the upstream `-O3 -fassociative-math -fno-signed-zeros -fno-trapping-math` flags and requests LLVM vector width 4 and interleave 2 for both WASM builds. The compiler lowers the baseline without requiring browser SIMD. The SIMD build adds `-msimd128`. This changes floating-point summation order while preserving the original tolerance and C source. Different compilers still require revalidation.

**Windows upstream self-test limitation.** The preserved `pico_cli selftest` exits unsuccessfully on the two synthetic fixtures at its MMAP_STREAM heap assertion. That check requires both lower weight storage than Packed and equality between file-backed and borrowed-buffer storage. The Windows file path retains a fallback payload copy, whereas the borrowed path avoids it. The diagnostic prints only two counts. See [both failures](../native/negative-controls.json) and [the assertion](../native/upstream/src/pico_cli.c). These failures remain separate from the passing trace, static-buffer and checkpoint checks. POSIX mapping was not exercised on this host.
