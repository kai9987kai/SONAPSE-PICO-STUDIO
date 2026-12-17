# Studio runtime API

Use Node 22+ with ES modules, or a browser worker. Supply trusted Studio WASM only. A model is always data. In the deployment ZIP, import from ./engine.js and read ./model.pico and ./pico.wasm.

```js
import {readFile} from 'node:fs/promises'
import {open} from './src/runtime/engine.js'
const wasm = await readFile('wasm/pico.wasm')
const model = await readFile('models/pico1.pico')
const net = await open(wasm, model, {mode:3, compact:true, sessions:2})
const input = new Float32Array(net.info.input)
const {action, logits} = net.step(input, 0)
const bytes = net.checkpoint(0)
net.restore(bytes, 1)
console.log(action, logits, net.info)
```

Mode indices 0–3 select FP32, packed, borrowed matrices and ROM. Defaults are FP32, standard scratch and one session. Pass a Uint8Array or compiled WebAssembly.Module as the first argument. Each instance owns one model and 1–4096 independently addressable states. Serialize calls on an instance. Drop all references to release it.

All methods below are synchronous. Session indices start at zero and default to zero.

| API | Contract |
| --- | --- |
| step(vector, session) | Supply exactly info.input finite float32-compatible numbers. Returns the argmax action and a copy of raw FP32 logits. |
| reset(session) | Zero this state. |
| state(session) | Copy the recurrent float vector of length info.hidden. |
| setState(vector, session) | Replace one state after checking length and finiteness. |
| checkpoint(session) | Export a model-bound PST2 Uint8Array. |
| restore(bytes, session) | Check size, checksum, model and state before committing. |

info includes dimensions, mode, compact, backend, runtime, weightBytes, metadataBytes, scratchBytes, stateBytes, linearBytes and staticBytes. The latter covers streaming or ROM static memory for the supplied sessions and one workspace. It is null for other modes. Invalid inputs and native failures throw. Do not reuse a trapped instance.

For Studio import limits and additional JS checks use inspect(bytes, expectedWholeFileSHA256) from src/models/format.js before open. Browser cryptography requires a secure context. The digest identifies bytes, not authorship.
