# Architecture and PICO v1 format

## Runtime boundaries

The entry point src/ui/app.js owns navigation, the selected project and the bounded 256-frame history. The lab starts a dedicated worker through src/inference/client.js. Requests are serialized by src/inference/worker.js. A worker compiles a trusted embedded module and instantiates the wrapper in src/runtime/engine.js. The wrapper copies model bytes into a private WASM allocation. native/bindings/studio.c calls the unchanged C99 loader and session kernels. Returned vectors are independent typed arrays transferred back to the UI. A model failure produces an error and never invokes a substitute controller.

The world has a separate pool per assigned model digest, up to 128 recurrent states and a serialized scheduler. A mode transition creates a replacement instance and restores PST2 before committing. An active arena uses its environment journal and checkpoints. Research jobs create disposable workers so cancellation can terminate a job without mutating the live model. This is worker isolation, not a shared-memory threaded kernel.

The graph uses a bounded sample of matrix entries and Canvas drawing. src/models/format.js reads individual entries without decoding the whole network. The inspector computes full single-tensor distributions on demand. Simulation, compression, interventions, benchmarks and plasticity live in separate modules. The local Python trainer is a standalone process. The web application never evaluates checkpoint code.

## Byte layout

All integers and floating-point values are little endian. A 12-byte prefix contains ASCII PICO, uint16 version 1, uint16 flags 0 and uint32 UTF-8 JSON length. The JSON starts at byte 12 and can occupy at most 65,536 bytes. Round the end up to an eight-byte boundary for the payload base. The last 32 bytes contain SHA-256 of everything before the digest. The registry also hashes the entire file, footer included.

The model object defines kind and in_dim. Each tensors entry contains name, dtype, shape [rows, columns], offset and nbytes. Offsets are payload-relative. f32 and f16 are IEEE floating point. i8 and i4 are signed codes with a separate scale descriptor for one FP16 multiplier per row. INT4 uses the low nibble first, then the high nibble. Flatten before packing, including odd-width rows. For a scalar at flat index j use scale[floor(j / columns)]. Bias vectors have one row. Overlap, invalid ranges, nonfinite tensor values and unsupported shapes are rejected. See [runtime limits](RUNTIME.md).

- GRU uses hidden width H, w_ih [3H,I], w_hh [3H,H], b_ih and b_hh [1,3H]. Gate order is reset, update, candidate. head_w [O,H] and head_b [1,O] produce raw logits.
- Connectome uses regions R, region_size K and edges [destination, source]. w_in [2RK,I] and b_in feed candidate and gate projections. Each blkN [2K,K] is associated with edge N. The readout consumes the last region. Total recurrent state has RK elements.

PST2 is the native model-bound checkpoint format. A PTRC trace starts with ASCII PTRC, followed by uint32 episode count and input/output dimensions. Each episode gives uint32 seed, length and success flag, then per step FP32 input, FP32 reference logits and uint32 action. No implicit state carry between episodes.

## Evidence and trust

IndexedDB stores versioned projects. Binary fields are base64 in exported JSON. Import checks the outer digest, rebuilds model and dataset descriptors, checks receipt seals and creates a separate project. The seals hash JSON serialization before adding the seal field. Anyone able to rewrite the archive can recompute a seal. Treat imported results as claims. A matching replay requires the recorded Studio build, backend, runtime and file hash. Retain the exact HTML with the archive. Browser data can be evicted and stale writes from other 0.2.0 tabs are rejected by transactional revision checks.

Fixed-input tests report maximum component differences over time. Navigation uses closed-loop actions and can diverge into different observations. Benchmark medians are sample statistics on one machine. Neither a trace pass nor a smaller model establishes task improvement. The local reports distinguish synthetic fixtures, historical reference data and exploratory validation.
