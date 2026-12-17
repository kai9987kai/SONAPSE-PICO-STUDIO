# SONAPSE-PICO-STUDIO

An offline compact neural controller workbench built on SONAPSE-PICO-C99 1.9.0. The application, six example files, reference observations, fonts, workers and both WASM builds are embedded in the [portable HTML](dist/SONAPSE-PICO-STUDIO.html). No account, network inference or Python service is needed.

## Start here

Double-click the portable file in Chromium, or run the following from this directory and open http://127.0.0.1:8872/ in a browser.

~~~sh
npm start
~~~

This uses Python 3 on the local loopback interface. The direct equivalent is `python -m http.server 8872 --bind 127.0.0.1 --directory dist`. Use npm.cmd on Windows if PowerShell disables npm.ps1. Publish the contents of dist/ as a static site, including sw.js. Use HTTPS or localhost for Web Crypto and offline page caching. File URLs can have browser-specific storage restrictions. Keep a project export before changing URL, clearing browser data or updating the application.

1. Inference lab starts with one actual PICO-1 step from the first recorded episode. Run cycles observations. Step advances once. Reset clears state. Scrubbing the history previews past frames without changing the current state. Checkpoints exports native PST2 files.
2. Open Agent world and run seed 42 for a closed-loop task. Set Agents to 3, expand Assign controllers and choose Core28 and Micro14 alongside PICO-1. Click New episode. Try sensory noise or more agents, then compare against the clean control in Benchmarks. The reference input stream in the lab stays fixed even if the model changes actions.
3. Open Architecture to select a node, isolate sampled connections, inspect tensor histograms and export a PNG. The topology is sampled. The heatmap displays measured recurrent values.
4. In Memory planner enter RAM and flash budgets in bytes, then Measure & optimize. Apply the recommendation explicitly. The planner uses the wasm32 ABI. Check a native deployment with the target CLI.
5. In Interventions change a state group or mask a weight range. Open Evidence to inspect, replay and export the paired results. Training supports browser compression and local Python distillation. Plasticity runs separately from live inference.
6. Drop a PICO v1 file into the studio or import a folder in Model library. Datasets accepts numeric matrices or headerless CSV. Deployment creates a self-contained developer ZIP including a generated C header.

The folder button opens projects. Save captures the current state and stream cursor. Save worlds separately. Export project preserves local assets and records, with built-ins referenced by ID. Restore creates a new project. The default quota is 24 MiB per project, configurable up to 64 MiB. Evidence is append-only through the UI. Export and create another project when full. Browser storage is neither permanent nor tamper-proof. Use one editing tab per project.

## Build and verify

The checked-in dist and wasm directories run without a compiler. Rebuilding the web package needs Node 22+ and the locked npm development dependencies. To reproduce the full tested workflow use Node 24, Python 3.12 and these commands from the repository root. Installation needs network access unless cached. The Python training dependencies are optional for inference.

~~~sh
npm ci
python -m pip install ziglang==0.17.1 playwright==1.65.2
python -m playwright install chromium
python scripts/compile.py --test-static
npm run build
npm test
npm run browser
python tests/tabs.py
npm run verify
python scripts/browser_parity.py
node scripts/arena.mjs
node scripts/test-deploy.mjs
python -m pip install -r python/requirements.txt
python -m unittest discover -s tests -p test_training.py
~~~

On Windows ARM64 also run `python scripts/compile.py --arm64` then `node scripts/verify.mjs --arm64`. The verification scripts regenerate reports in benchmarks/. Preserve previous measurements before rerunning. Use [training instructions](docs/TRAINING.md) for fresh and resumed jobs.

## Results and interpretation

| Check | Recorded result |
| --- | --- |
| [Native ARM64](benchmarks/parity-arm64.json) and [emulated Windows x64](benchmarks/parity.json) | 48/48 each across six files, four weight modes and two workspace layouts |
| [Offline Chromium](benchmarks/browser-parity.json) | 96/96 across baseline and SIMD, 153,072 replay steps, no action mismatches, maximum absolute logit error 5.73e-6 or less |
| PICO-1 ROM compact, one session and one worker | 2,908 B static wasm32 plan and 3,144 B native 64-bit plan. The actual WASM allocation was 589,824 B. File storage, I/O and reserves are separate from the static total. |
| [Extended distillation](benchmarks/training/extended/report.json) | The 2,184 B student solved 15/128 clean layouts versus 86/128 for Core28. At 5% noise the counts were 17 and 14. This small difference needs independent validation. |

The initial strict reduction failed the original 1e-5 logit gate despite matching all actions. The final build uses upstream math flags and explicit LLVM lane settings. The preserved upstream Windows file-mapping self-test still fails on the synthetic fixtures because Windows retains a copied payload. See [negative controls](native/negative-controls.json). No upstream source was changed to suppress failures.

## Source and documentation

- [Architecture and format](docs/ARCHITECTURE.md), [JS API](docs/API.md), [C99 and ABI](docs/RUNTIME.md)
- [Ecosystem and licence audit](docs/ECOSYSTEM.md), [model pins](models/manifest.json), [C source hashes](native/pin.json)
- [Browser benchmark methods](docs/BROWSER.md), [navigation](docs/NAVIGATION.md), [online adaptation](docs/PLASTICITY.md)
- [Training and controls](docs/TRAINING.md), [deployment](docs/DEPLOY.md), [release notes and roadmap](CHANGELOG.md)

Studio code is offered under the [MIT licence](LICENSE). Original authors retain their rights. The distribution contains [third-party notices](dist/THIRD-PARTY.txt). Only import models and datasets you have permission to use.
