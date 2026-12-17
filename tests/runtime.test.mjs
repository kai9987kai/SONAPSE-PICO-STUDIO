import {test} from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {readFileSync as read, existsSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {open} from '../src/runtime/engine.js'

const native = 'native/build/pico_cli' + (process.platform === 'win32' ? '.exe' : '')
const base = new WebAssembly.Module(read('wasm/pico.wasm'))
const simd = new WebAssembly.Module(read('wasm/pico-simd.wasm'))
const hash = data => createHash('sha256').update(data).digest()
const model = name => read('models/' + name + '.pico')
const obs = (n, index) => Float32Array.from({length:n}, (_, i) => ((i + index) % 17 - 8) / 8)

test('GitLab source lock and standalone C99 modules', () => {
  const pin = JSON.parse(read('native/pin.json'))
  for (const [name, digest] of Object.entries(pin.sha256))
    assert.equal(hash(read('native/upstream/' + name)).toString('hex'), digest, name)
  for (const m of [base, simd]) assert.deepEqual(WebAssembly.Module.imports(m), [])
})

for (const name of ['bias', 'connectome']) {
  test(name + ' • pooled sessions, immutable buffers, compact and standard replay', async () => {
    for (const mode of [0, 1, 2, 3]) {
      const bytes = model(name)
      const pool = await open(base, bytes, {mode, sessions: 4, compact:true})
      const oracle = await open(base, bytes, {mode})
      bytes.fill(0)
      const {input, metadataBytes, weightBytes, scratchBytes, stateBytes, staticBytes} = pool.info
      assert.equal(pool.info.backend, 'baseline')
      assert.equal(staticBytes, mode < 2 ? null : metadataBytes + weightBytes + scratchBytes + 4 * stateBytes)
      for (let i=0; i<24; i++) {
        const x = obs(input, i)
        const predicted = oracle.step(x)
        assert.deepEqual(pool.step(x, 0), predicted)
        assert.deepEqual(pool.state(0), oracle.state())
        pool.step(obs(input, i+5), 3)
        assert.deepEqual(pool.step(x, 2), predicted)
      }
      assert.notDeepEqual(pool.state(3), pool.state(0))
      assert.ok(pool.state(1).every(x => x === 0))
      const before = pool.state()
      pool.state().fill(99)
      assert.deepEqual(pool.state(), before)
      pool.reset(3)
      assert.deepEqual(pool.state(3), pool.state(1))
      pool.setState(before, 3)
      assert.deepEqual(pool.state(3), before)
      const saved = pool.checkpoint()
      const sim = await open(simd, model(name), {mode, compact:false})
      assert.equal(sim.info.backend, 'simd')
      sim.restore(saved)
      assert.deepEqual(sim.checkpoint(), saved)
      const x = obs(input, 9)
      const a = pool.step(x), b = sim.step(x)
      assert.equal(a.action, b.action)
      assert.ok(a.logits.every((v,i) => Math.abs(v-b.logits[i]) < 1e-5))
    }
  })
}

test('Wasm32 static C plans include exactly the reported per-session and workspace costs', async () => {
  for (const mode of [2, 3]) for (const compact of [true, false]) {
    const {info} = await open(base, model('pico1'), {mode, compact, sessions: 8})
    assert.equal(info.stateBytes, 1024)
    assert.equal(info.checkpointBytes, 1096)
    assert.equal(info.metadataBytes, 668)
    assert.equal(info.weightBytes, mode === 2 ? 6160 : 0)
    assert.equal(info.scratchBytes, compact ? 1216 : 6160)
    assert.equal(info.staticBytes, 668 + info.weightBytes + 8192 + info.scratchBytes)
    assert.ok(info.linearBytes >= info.staticBytes + model('pico1').length)
    assert.equal(info.linearBytes % 65536, 0)
  }
})

test('C99 rejects malformed models, bad checksums and unsupported versions', async () => {
  for (const [idx, pattern] of [[0,/format/],[4,/Unsupported/],[100,/checksum/]]) {
    const bytes = model('bias')
    bytes[idx] ^= 1
    await assert.rejects(open(base, bytes), pattern)
  }
  for (const bytes of [new Uint8Array(), new Uint8Array(8388609), model('bias').slice(0,100)])
    await assert.rejects(open(base, bytes))
  const corrupt = model('bias')
  corrupt[corrupt.indexOf('head_b')] = 'x'.charCodeAt()
  corrupt.set(hash(corrupt.subarray(0,-32)), corrupt.length-32)
  await assert.rejects(open(base, corrupt), /format/)
})

test('invalid inputs and corrupt, mismatched or nonfinite checkpoints are transactional', async () => {
  for (const options of [{mode:-1},{mode:4},{mode:'2'},{compact:2},{sessions:4097},{sessions:0.5}])
    await assert.rejects(open(base, model('bias'), options))
  const net = await open(base, model('bias'))
  const x = obs(net.info.input, 1)
  net.step(x)
  const saved = net.checkpoint()
  for (const session of [-1,1,NaN,0.1]) {
    assert.throws(() => net.step(x,session))
    assert.throws(() => net.restore(saved,session))
    assert.throws(() => net.reset(session))
  }
  assert.throws(() => net.step([]))
  for (const v of [NaN,Infinity,-Infinity,1e80,'0']) {
    assert.throws(() => net.step([...x.slice(1),v]))
    assert.throws(() => net.setState([...net.state().slice(1),v]))
  }
  const tampered = saved.slice()
  tampered[48] ^= 1
  assert.throws(() => net.restore(tampered), /checksum/)
  assert.throws(() => net.restore(saved.slice(1)))
  function sign(b) { b.set(hash(b.subarray(0,-32)), b.length-32); return b }
  tampered[8] ^= 1
  assert.throws(() => net.restore(sign(tampered)), /different model/)
  const nan = saved.slice()
  new DataView(nan.buffer).setFloat32(40, NaN, true)
  assert.throws(() => net.restore(sign(nan)), /Non-finite/)
  assert.deepEqual(net.checkpoint(), saved)
})

test('PST2 crosses native and browser runtimes in both directions',
  {skip: !existsSync(native) && 'Build native CLI with python scripts/compile.py --native'}, async () => {
    const dir = mkdtempSync(join(tmpdir(), 'pico-state-'))
    try {
      const path = join(dir,'state.pst2')
      const cli = (vector, ...args) => execFileSync(native, ['run','models/bias.pico','--rom',...args],
        {input:Array.from(vector).join(' ')+'\n'}).toString().trim().split(/\s+/).map(Number)
      const net = await open(base, model('bias'), {mode:1,compact:true})
      const x = obs(net.info.input, 0)
      cli(x, '--save-checkpoint', path)
      net.restore(read(path))
      net.step(x)
      writeFileSync(path, net.checkpoint())
      const [act, ...logits] = cli(x, '--load-state', path)
      const y = net.step(x)
      assert.equal(y.action, act)
      assert.equal(logits.length, net.info.output)
      assert.ok(y.logits.every((v,i) => Math.abs(v-logits[i]) < 1e-5))
    } finally { rmSync(dir, {recursive:true, force:true}) }
  })
