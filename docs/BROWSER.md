# Browser numerical verification and timing

**All 96 configurations passed in offline Chromium** on the recorded host. Across 153,072 replayed steps the browser chose every expected action. Maximum absolute logit error was 5.72205 × 10⁻⁶ against an acceptance limit of 10⁻⁵. This result covers the bundled files and traces on the tested browser.

## Reproduce the measurements

Run from the repository root. Install dependencies once, then the parity runner operates offline. The recorded versions were Node 24.13.1, Python 3.12.10, Playwright 1.65.2, Zig 0.17.1 and esbuild 0.28.2.

```sh
npm ci
python -m pip install ziglang==0.17.1 playwright==1.65.2
python -m playwright install chromium
python scripts/compile.py --wasm
python scripts/browser_parity.py
```

[The runner](../scripts/browser_parity.py) builds the runtime and measurement JavaScript into a temporary local test page, launches Chromium headless with its context offline and service workers blocked, verifies the WASM, model and trace hashes, and evaluates both builds. It replaces the [JSON receipt](../benchmarks/browser-parity.json) and exits unsuccessfully on a numerical failure. The receipt contains source and binary identifiers, compiler configuration, browser metadata, raw timings and the first mismatch if present. This exercise tests numerical modules directly. Use Studio's application smoke tests separately for UI controls, storage, packaging and worker transport.

The host was a Snapdragon X Plus, eight logical processors, running Windows 11 ARM64. Chromium 159.0.8154.6 ran as an x64 process under Windows emulation, identified by its PE machine value `0x8664`. The page reported `navigator.onLine === false` and `crossOriginIsolated === false`. These timings should not be used to predict native ARM64 browser performance or physical device throughput.

## Numerical checks

The [bundle manifest](../models/manifest.json) pins the original MIT-licensed PICO-1, ASCENT, C99 fixture and AION sources and identifies the reference for each file. For every row in the table, the runner tries four weight modes, both workspace layouts and both WASM builds. Every PTRC episode starts with zero recurrent state. For each observation it compares the action index exactly and every output logit against the recorded FP32 value. PICO-1 and the two ASCENT exports use historical GridWorld traces. The synthetic traces exercise odd dimensions, packed bias vectors and connectome blocks.

| Model file | Episodes per configuration | Steps per configuration | Worst absolute logit error over 16 configurations |
| --- | ---: | ---: | ---: |
| PICO-1 | 50 | 1,952 | 5.72205 × 10⁻⁶ |
| ASCENT Core28 | 50 | 2,287 | 2.86103 × 10⁻⁶ |
| ASCENT Micro14 | 50 | 2,551 | 2.86103 × 10⁻⁶ |
| Connectome | 10 | 250 | 5.36442 × 10⁻⁷ |
| Quantized GRU | 8 | 240 | 3.57628 × 10⁻⁷ |
| AION Nano | 50 | 2,287 | 2.86103 × 10⁻⁶ |

The aggregate includes repeated inputs across configurations, plus AION's replay of the Core28 trace. These two files have identical decoded tensors. The count measures verification work, with no inference about independent training replicates. [Native comparisons](RUNTIME.md) also check transferable recurrent state.

## Timing protocol

The [measurement code](../src/benchmarks/measure.js) times PICO-1 and Core28 after numerical verification. Each uses one session. The input sequence is the first episode of the recorded trace, with 60 and 47 observations respectively. Each of 20 samples resets the session, performs 10 warmup calls and then measures 128 calls. The timed loop starts from the first observation and cycles through the sequence without resetting on wraparound. Its sample mean is elapsed time divided by 128. An action checksum must be identical across repetitions.

* **Median and p95** are microseconds per call across the 20 sample means. The median averages the middle two values. The p95 uses the 19th value in ascending order.
* **Single p95** is the 95th percentile of individually timed calls from a separate single pass over the observations. Short calls can finish within one timer tick. A recorded zero means the clock could not resolve the interval.
* **Steps/s** is 1,000,000 divided by the unrounded median in microseconds. Timing includes JS input validation, the C99 call and copying output logits. Display, simulation, outer worker messaging and network transport are excluded.
* **Other raw fields** separate module compilation (`compileMs`), instance and model creation (`loadMs`), the first call on that instance (`firstUs`), and the mean duration of 32 checkpoint round trips (`checkpointUs`). A first call here is on a fresh instance of an already compiled module. Browser startup and page load are outside the measurement.

### PICO-1

| Strategy | Baseline median µs | Baseline p95 µs | SIMD median µs | SIMD p95 µs | SIMD single p95 µs | SIMD steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 standard | 193.36 | 222.66 | 326.95 | 427.34 | 500.0 | 3059 |
| FP32 compact | 173.83 | 196.87 | 98.44 | 147.66 | 300.0 | 10159 |
| Packed standard | 351.17 | 431.25 | 184.37 | 219.53 | 300.0 | 5424 |
| Packed compact | 373.44 | 449.22 | 227.73 | 306.25 | 400.0 | 4391 |
| Stream standard | 371.88 | 537.50 | 178.13 | 217.97 | 400.0 | 5614 |
| Stream compact | 425.78 | 498.44 | 208.20 | 233.59 | 300.0 | 4803 |
| ROM standard | 447.27 | 571.88 | 200.39 | 296.09 | 400.0 | 4990 |
| ROM compact | 444.53 | 516.41 | 205.47 | 246.88 | 500.0 | 4867 |

### ASCENT Core28

| Strategy | Baseline median µs | Baseline p95 µs | SIMD median µs | SIMD p95 µs | SIMD single p95 µs | SIMD steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 standard | 10.94 | 16.41 | 7.81 | 15.63 | 100.0 | 128000 |
| FP32 compact | 6.25 | 14.84 | 8.20 | 10.94 | 100.0 | 121905 |
| Packed standard | 17.97 | 26.56 | 12.50 | 19.53 | 100.0 | 80000 |
| Packed compact | 17.58 | 26.56 | 12.89 | 19.53 | 100.0 | 77576 |
| Stream standard | 17.58 | 21.09 | 11.33 | 15.63 | 100.0 | 88276 |
| Stream compact | 19.14 | 29.69 | 14.06 | 23.44 | 100.0 | 71111 |
| ROM standard | 17.19 | 21.09 | 13.28 | 17.97 | 100.0 | 75294 |
| ROM compact | 19.14 | 25.78 | 14.06 | 17.19 | 100.0 | 71111 |

The smallest PICO-1 WASM allocation in this run was ROM compact at 589,824 bytes. FP32 compact occupied 2,031,616 bytes but had the lowest PICO-1 SIMD median. Standard FP32 was slower with SIMD than with baseline on PICO-1 in this run. Mode order was fixed, compilation and optimization can continue in the background, and timer quantization and other activity on the host affect these short samples. Repeat locally before selecting a strategy. There are no confidence intervals for between-device performance.
