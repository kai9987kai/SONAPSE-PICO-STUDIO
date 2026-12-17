import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync as file } from 'node:fs'
import { open } from '../src/runtime/engine.js'
import { Arena, paired, benchmarkPopulation } from '../src/simulation/navigation.js'

const wasm = file('wasm/pico.wasm')
const load = (name = 'ascent', sessions = 1, mode = 0) =>
  open(wasm, file(`models/${name}.pico`), { sessions, mode, compact: true })

for (const model of ['pico1', 'ascent', 'micro']) {
  test(`Closed-loop ${model} reproduces reference actions, observations and success`, async () => {
    const engine = await load(model)
    const trace = file(`fixtures/${model}.ptrc`)
    let pos = 16
    assert.equal(trace.readUInt32LE(4), 50)
    for (let i = 0; i < 50; i++) {
      const seed = trace.readUInt32LE(pos)
      const steps = trace.readUInt32LE(pos + 4)
      const success = trace.readUInt32LE(pos + 8)
      pos += 12
      const arena = new Arena(engine, { seed })
      for (let j = 0; j < steps; ++j) {
        assert.ok(!arena.done)
        arena.advance()
        assert.deepEqual(arena.input, Array.from({ length: 55 }, (_, k) => trace.readFloatLE(pos + 4 * k)))
        assert.equal(arena.agents[0].last, trace.readUInt32LE(pos + 236))
        pos += 240
      }
      assert.ok(arena.done)
      assert.equal(+arena.success, success)
    }
    assert.equal(pos, trace.length)
  })
}

test('Noisy PICO-1 reproduces upstream env.py and NumPy 2.4.3, including a rejected layout', async () => {
  const arena = new Arena(await load('pico1'), { noise: .05, seed: 42 })
  const digest = createHash('sha256')
  while (!arena.done) digest.update(Uint8Array.from(arena.tick().input))
  assert.equal(digest.digest('hex'), 'eddc81d25f677e960e4048b868c778767d5a3496be2899ecc483364be042ac68')
  assert.equal(arena.agents[0].actions.join(''), '032110011333222000332133331133300312011232202210010223101300')
  assert.equal(arena.agents[0].collected, 3)
  assert.equal(arena.t, 60)
})

test('Independent states, asynchronous schedules, race, birth, removal and deterministic cross-mode restore', async () => {
  const e = await load('ascent', 5)
  const a = new Arena(e, { count: 4, seed: 0xffffffff, size: 15, food: 12, task: 'race',
    stagger: true, drift: 3, hazards: 5, motion: 'continuous', communication: true, noise: .13 })
  a.tick()
  assert.notDeepEqual(e.state(0), e.state(1))
  const frozen = e.state(2)
  a.tick()
  assert.deepEqual(e.state(2), frozen)
  a.remove(2)
  assert.equal(a.spawn(), 4)
  assert.throws(() => a.spawn())
  a.tick()
  assert.ok(a.agents.some(agent => !Number.isInteger(agent.x) || !Number.isInteger(agent.y)))
  const journal = JSON.parse(JSON.stringify(a.save()))
  const b = Arena.restore(await load('ascent', 5), journal)
  const rom = Arena.restore(await load('ascent', 5, 3), journal)
  assert.deepEqual(a.view(), b.view())
  assert.deepEqual(a.save(), rom.save())
  while (!a.done) {
    assert.deepEqual(a.tick(), b.tick())
    assert.deepEqual(a.save(), b.save())
    const { logits, ...world } = rom.tick()
    const { logits: fp32, ...reference } = a.view()
    assert.deepEqual(world, reference)
    for (let j = 0; j < 4; ++j) assert.ok(Math.abs(logits[j] - fp32[j]) < 1e-5)
  }
  assert.deepEqual(e.state(2), frozen)
  assert.ok(a.view().winners.length > 0)
  assert.equal(a.calls, a.agents.reduce((s, p) => s + p.actions.length, 0))
})

test('Reject incompatible data, budget violations and corrupt journals without clobbering sessions', async () => {
  const incompatible = await load('connectome')
  assert.throws(() => new Arena(incompatible), /55 PICO/)
  const engine = await load('ascent', 2)
  for (const bad of [{ size: 1 }, { noise: NaN }, { seed: -1 }, { count: 3 }, { limit: 1e10 }, { size: 7, food: 60 }])
    assert.throws(() => new Arena(engine, bad))
  const a = new Arena(engine, { count: 2 })
  a.tick()
  const save = a.save()
  a.tick()
  const before = a.save()
  save.checkpoints[1][0] ^= 1
  assert.throws(() => Arena.restore(engine, save))
  assert.deepEqual(before, a.save())
  save.actions[0][0] = 4
  assert.throws(() => Arena.restore(engine, save), /Action/)
  assert.deepEqual(before, a.save())
})

test('Paired replay shares resets, seeds and noise, intervention affects the modified arm alone', async () => {
  const engine = await load()
  const options = { episodes: 3, noise: .1 }
  const sham = paired(engine, options, () => {})
  assert.ok(sham.pairs.every(p => JSON.stringify(p.baseline) === JSON.stringify(p.modified)))
  const lesion = paired(engine, options, ({ input }) => input.fill(0))
  assert.deepEqual(lesion.baseline, sham.baseline)
  assert.notDeepEqual(lesion.pairs[0].baseline.actions, lesion.pairs[0].modified.actions)
  assert.equal(lesion.successDelta, lesion.modified.successRate - lesion.baseline.successRate)
})

test('Repeated 32-agent episodes keep histories bounded and account for each call', async () => {
  const engine = await load('micro', 32)
  const options = { count: 32, size: 41, food: 64, limit: 128 }
  for (let seed = 0; seed < 3; ++seed) {
    const result = benchmarkPopulation(engine, { ...options, seed })
    assert.equal(result.calls, 32 * result.ticks)
    assert.ok(result.ticks <= options.limit)
    assert.equal(result.callsPerSecond, result.calls * 1000 / result.elapsedMs)
  }
})
