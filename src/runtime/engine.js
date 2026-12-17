// No file system, platform imports or shared global state. Only the Studio
// build supplies wasmBytes. A .pico import is always data, never executable.
const failures = [
  '', 'Invalid runtime argument', 'I/O failure', 'Invalid .pico model format',
  'SHA-256 checksum mismatch', 'Unsupported .pico version or architecture',
  'WebAssembly allocation failed (128 MiB ceiling)', 'Invalid checkpoint format',
  'Checkpoint belongs to a different model', 'Non-finite state or logit. State unchanged'
]

function check(code) {
  if (code < 0) throw new Error(failures[-code] || 'C99 runtime error ' + code)
  return code
}

function checkInteger(n, min, max, name) {
  if (!Number.isInteger(n) || n < min || n > max) {
    throw new RangeError(name + ' must be an integer in ' + min + '…' + max)
  }
  return n
}

function writeFloats(source, target) {
  if (!(Array.isArray(source) || ArrayBuffer.isView(source)) || source.length !== target.length)
    throw new RangeError('Expected a vector of length ' + target.length)
  for (let i = 0; i < target.length; i++) {
    const v = source[i]
    if (typeof v !== 'number' || !Number.isFinite(Math.fround(v)))
      throw new RangeError('Expected a finite float32 at index ' + i)
    target[i] = v
  }
}

export async function open(wasmBytes, modelBytes, {mode = 0, compact = false, sessions = 1} = {}) {
  checkInteger(mode, 0, 3, 'mode')
  checkInteger(sessions, 1, 4096, 'sessions')
  if (typeof compact !== 'boolean') throw new TypeError('compact must be boolean')
  if (!(modelBytes instanceof Uint8Array) || modelBytes.length < 44 || modelBytes.length > 8388608)
    throw new RangeError('Expected .pico Uint8Array, 44 bytes to 8 MiB')
  const module = wasmBytes instanceof WebAssembly.Module ? wasmBytes : await WebAssembly.compile(wasmBytes)
  const w = new WebAssembly.Instance(module).exports
  w._initialize()
  const start = w.reserve(modelBytes.length)
  if (!start) check(-6)
  new Uint8Array(w.memory.buffer, start, modelBytes.length).set(modelBytes)
  check(w.load(mode, Number(compact), sessions))
  // All allocations are complete. Neither inference nor checkpoints grow memory.
  const memory = w.memory.buffer
  const info = Object.freeze({
    backend: w.simd() ? 'simd' : 'baseline', runtime: '1.9.0', mode, compact, sessions,
    kind: w.kind() ? 'connectome' : 'gru',
    input: w.in_dim(), output: w.out_dim(), hidden: w.hidden(),
    metadataBytes: w.metadata_bytes(), weightBytes: w.weight_bytes(),
    stateBytes: 4 * w.hidden(), checkpointBytes: w.cp_bytes(),
    scratchBytes: compact ? w.compact_bytes() : w.standard_bytes(),
    standardScratchBytes: w.standard_bytes(), compactScratchBytes: w.compact_bytes(),
    staticBytes: w.plan_bytes() || null, linearBytes: memory.byteLength
  })
  const obs = new Float32Array(memory, w.in_ptr(), info.input)
  const logits = new Float32Array(memory, w.out_ptr(), info.output)
  const cp = new Uint8Array(memory, w.cp_ptr(), info.checkpointBytes)
  const session = s => checkInteger(s, 0, sessions - 1, 'session')
  const state = s => new Float32Array(memory, w.state_ptr(session(s)), info.hidden)
  return Object.freeze({
    info,
    step(vector, s = 0) {
      session(s)
      writeFloats(vector, obs)
      return {action: check(w.step(s)), logits: logits.slice()}
    },
    reset(s = 0) { state(s).fill(0) },
    state(s = 0) { return state(s).slice() },
    setState(vector, s = 0) {
      const target = state(s)
      const temp = new Float32Array(info.hidden)
      writeFloats(vector, temp)
      target.set(temp)
    },
    checkpoint(s = 0) {
      check(w.save(session(s)))
      return cp.slice()
    },
    restore(bytes, s = 0) {
      session(s)
      if (!(bytes instanceof Uint8Array) || bytes.length !== cp.length)
        throw new RangeError('Expected a PST2 checkpoint of ' + cp.length + ' bytes')
      cp.set(bytes)
      check(w.restore(s))
    }
  })
}
