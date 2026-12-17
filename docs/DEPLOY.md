# Deploying a PICO v1 controller

Studio generates code and data for a **specific model**. Freeze its file SHA-256, observation schema, action mapping, runtime revision and reference observations before integrating it. The supplied native example uses the ROM strategy and compact scratch even when you selected a different mode in the lab. It performs two diagnostic calls, all zeros then all ones. Replace those observations with the training schema before using the actions.

## From a Studio deployment archive

Extract your own export into a new directory. Work from that directory for the commands in this section. Compare the digest of `model.pico` to the value saved when you selected the model. Verify the companion files against `SHA256SUMS`, for example with `sha256sum -c SHA256SUMS` where available. Checksums detect changes. They cannot identify the author of an untrusted bundle. Only compile and load source and native libraries you trust.

### C99

`model.h` contains an immutable byte array, sizes and tensor capacities. Only `pico_plugin.c` defines `STUDIO_DEFINE_MODEL`. At initialization the wrapper asks upstream C to verify the embedded file, computes the ROM plan, compares dimensions and capacities, and then loads it into caller-owned storage. Instantiate a separate `studio_session_t` for each independent state. Its internal pointers refer to the struct's own storage, so keep its address stable.

On Windows, run these commands in PowerShell with the tested Zig compiler package.

```powershell
python -m pip install ziglang==0.17.1
python -m ziglang cc -std=c99 -O2 -DSTUDIO_NO_HEAP main.c pico_plugin.c pico_runtime.c -lm -o demo.exe
.\demo.exe
python -m ziglang cc -std=c99 -O2 -DSTUDIO_BUILD_DLL -shared pico_plugin.c pico_runtime.c -lm -o studio_pico.dll
python run.py .\studio_pico.dll
```

On Linux or macOS, compile the command-line example first and then use the shared-library commands for your operating system. These commands are unverified on those hosts.

```sh
cc -std=c99 -O2 -DSTUDIO_NO_HEAP main.c pico_plugin.c pico_runtime.c -lm -o demo
./demo
# Linux shared library
cc -std=c99 -O2 -DSTUDIO_BUILD_DLL -shared -fPIC pico_plugin.c pico_runtime.c -lm -o libstudio_pico.so
python3 run.py ./libstudio_pico.so
# macOS shared library
cc -std=c99 -O2 -DSTUDIO_BUILD_DLL -dynamiclib -fPIC pico_plugin.c pico_runtime.c -lm -o libstudio_pico.dylib
python3 run.py ./libstudio_pico.dylib
```

The diagnostics write the model, static session and I/O byte counts to stderr, then one action and its logits per observation to stdout. Each call returns an action index ≥ 0 or a negative status. Check errors before consuming logits. `studio_reset` zeroes the state. Keep inputs, outputs and session storage disjoint, and serialize calls for each session. Use a fresh initialization at each model change. The example shared library provides `studio_create` and `studio_destroy` for managed clients. This convenience pair allocates the session on the heap.

### Python and Unity

`run.py` uses Python's standard-library `ctypes`. A context manager releases the handle even if a step fails. Match the library architecture to the **Python process**. For example, an x64 Python environment running under emulation on ARM64 Windows consumes an x64 DLL.

```python
from run import Session

with Session("./studio_pico.dll") as agent:
    action, logits = agent.step([0.0] * agent.n)
    print(action, logits)
    agent.reset()
```

For a Unity desktop project, build `studio_pico` for the editor or player CPU and operating system. Place the dynamic library in the project's `Assets/Plugins` subtree and select the matching target and CPU in the plugin importer. Add `PicoController.cs` to the C# project without defining `STUDIO_TEST`. Keep a `PicoController` per agent. Call `Step(float[])` at the intended inference cadence and `Reset()` at episode boundaries. Read `Logits` before the next step overwrites them. Call `Dispose()` from `OnDestroy`. Define the four movement outputs only for policies with the PICO GridWorld contract. Editor import, IL2CPP, mobile and Unity WebGL all require separate tests. The desktop dynamic library cannot be used directly in a browser.

### JavaScript and WebAssembly

Use `node run.mjs` in a current Node environment, or serve the extracted directory locally and open `http://127.0.0.1:8872/`. Select a free port if the studio is already using 8872.

```sh
python -m http.server 8872 --bind 127.0.0.1
```

For an application with ES modules, the following instantiates the baseline build with two independent sessions. Load trusted executable bytes from your own distribution.

```js
import { open } from './engine.js'

async function read(path) {
  const response = await fetch(path)
  if (!response.ok) throw Error('Unable to load ' + path)
  return new Uint8Array(await response.arrayBuffer())
}
const net = await open(await read('pico.wasm'), await read('model.pico'),
  {mode: 3, compact: true, sessions: 2})
const x = new Float32Array(net.info.input)
const first = net.step(x, 0)
const saved = net.checkpoint(0)
net.restore(saved, 1)
console.log(first.action, first.logits, net.info)
```

Use `pico-simd.wasm` only after checking support with `WebAssembly.validate`. Treat instantiation and model errors as failures. The model's internal digest is validated by C. For distribution integrity also verify against an independently retained whole-file hash. Local HTTP or HTTPS avoids browser restrictions on module and binary fetches from disk.

## Embedded systems and ARM targets

* On Linux ARM and Raspberry Pi, use the Unix recipe with the correct native or cross toolchain and target ABI. Check against the same input stream on the device. The Windows ARM64 CLI is a separate build target.
* On a microcontroller, including ESP32-class targets, start with `STUDIO_NO_HEAP` and compile the C sources with a compatible C99 library, IEEE-754 float32 and the required math functions. Omit desktop `main.c` and call the plugin from firmware. Link the generated byte array into readable, contiguous, byte-addressable flash where the target supports ordinary pointer access. Verify flash placement in the map file. A device requiring explicit program-memory reads needs a different reader or a retained RAM copy.
* Allocate `studio_session_t` and the input and output arrays statically. Check the target's `sizeof` values, linker map, startup stack, high-water stack, latency and allocator overhead. The wrapper's static data path uses the C static loader. The example does not establish a working freestanding libc port or total firmware size. For large populations consider one immutable `pico_model_t`, one state per agent, and separate scratch for simultaneous workers via `pico_model_run_session_batch_compact`.
* Recheck numerical tolerances on the final compiler, target and optimization flags. The deployment smoke uses `-O2` and just two observations. The full PICO-1 trace exposed an over-tolerance reduction in another build. For a release, run the full matching trace before enabling the target.

## Repository validation

Run from the **Studio repository root** with Node, Python and `ziglang==0.17.1` installed.

```sh
node --test tests/deployment.test.mjs
node scripts/test-deploy.mjs
```

The script generates headers under `native/build/examples/<model-id>/`, builds the static example and dynamic library, then tests C99 and Python against baseline ROM-compact WASM. On Windows it also tests C# P/Invoke if the .NET Framework x64 compiler is available. It replaces `benchmarks/deploy.json`. The recorded Windows run covered all six bundled files, including both mixed-precision fixtures. All three clients matched both actions per file. The worst absolute logit difference was below 1.91 × 10⁻⁶. No Unity Editor or physical embedded board was exercised.

| File | Immutable model bytes | Session struct bytes | Input + logits bytes |
| --- | ---: | ---: | ---: |
| PICO-1 | 129,896 | 3,144 | 236 |
| ASCENT Core28 | 4,888 | 1,200 | 236 |
| ASCENT Micro14 | 2,480 | 1,040 | 236 |
| Connectome fixture | 2,564 | 1,744 | 68 |
| GRU bias fixture | 1,054 | 976 | 44 |
| AION Nano | 4,918 | 1,200 | 236 |

These are host ABI values. They exclude stack, code, process memory and possible alignment between independent objects. In this example the action is returned as an integer. The general planner also budgets an action buffer for each I/O step.

Retain `THIRD-PARTY.txt` with the export. The C99 implementation is MIT-licensed by Gemini 4 Neon (AI Village), built for Kai Piper's PICO v1 format. The bundled models and upstream notices have separate attribution. Imported model terms remain those of their providers.
