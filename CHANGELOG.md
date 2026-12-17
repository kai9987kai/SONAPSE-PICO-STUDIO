# 0.2.0 · 17 December 2026

Agent world now supports one controller per initial agent. Select Assign controllers before New episode. Each distinct model digest gets its own WASM instance and scratch area. Agent states use independent slots. Saved rosters restore with PST2 checkpoints and survive memory-mode changes. New births use the active controller. Existing worlds without a roster retain their original shared policy.

IndexedDB saves compare revision tokens inside one read-write transaction. A stale tab cannot overwrite a newer save. Export the stale project before reloading and restore it under a separate project ID. This requires all editors to run 0.2.0 or newer. There is no automatic merge.

Validation passed 28 Node tests, the full packaged Chromium suite and python tests/tabs.py. The C99 and WASM binaries are unchanged. Keep older portable builds for exact replay of earlier receipts.

# 0.1.0 · 17 December 2026

First runnable local release. Includes the licensed C99 runtime, scalar and SIMD WebAssembly, six PICO v1 examples, 13 workspaces, persistent projects, deployment kits, paired research tools and a CPU GRU training companion. Static and portable builds share identical HTML. The source tree contains measured receipts and negative controls.

## Known limits and priorities

1. Expand platform verification beyond Windows and Chromium. Resolve the upstream Windows mapping assertion separately from borrowed-buffer checks. Validate a Unity Editor project and measure real stack, flash and RAM on physical boards. Current C# checks exercise desktop interop.
2. Add automatic merging, project migration tests and independent signing of evidence. Current archives detect accidental corruption only. Use one editor per project.
3. Extend validation to independent training seeds, new layouts and held-out latency measurements for planner choices. Fixed-order microbenchmarks can be affected by JIT warmup. The planner is advisory. It does not estimate power.
4. Extend training beyond navigation GRUs to connectomes and additional learning algorithms. Add validated exporters for more SUPERMIX architectures. PIC2, arbitrary checkpoints and raw biological networks are unsupported. Distillation and adaptation results are preliminary.
5. Expand visualization and simulation beyond sampled 2D graphs, shared-controller worlds and the existing sensor contracts. 3D, camera and microphone capture, automatic remote model fetching and multithreaded WASM kernels are not implemented.
