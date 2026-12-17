// PICO GridWorld adapter based on SONAPSE-PICO/env.py, MIT (c) 2026 Kai Piper.
// The 55 sensors and four actions are a task contract, not a guess about
// arbitrary networks with matching dimensions. See docs/NAVIGATION.md.
import { PCG } from './pcg.js'

const dx = [0, 0, -1, 1], dy = [-1, 1, 0, 0]
const cell = (a, n) => Math.floor(a.y + .5) * n + Math.floor(a.x + .5)
const maxAgents = 128
const maxSeed = 0xffffffff

function range(name, value, lo, hi, integer = true) {
  if (!(integer ? Number.isInteger(value) : Number.isFinite(value)) || value < lo || value > hi)
    throw RangeError(`${name} must be ${integer ? 'an integer ' : ''}in [${lo}, ${hi}]`)
  return value
}

function config(o) {
  const { seed = 42, size = 13, food = 5, count = 1, noise = 0, limit = 60,
    task = count === 1 ? 'solo' : 'team', motion = 'grid', wall = .18,
    hazards = 0, drift = 0, stagger = false, communication = false } = o
  range('Seed', seed, 0, maxSeed)
  range('Size', size, 7, 63)
  range('Population', count, 1, maxAgents)
  range('Food', food, 1, 64)
  range('Hazards', hazards, 0, 64)
  range('Resource movement period', drift, 0, 512)
  range('Horizon', limit, 1, 512)
  range('Wall fraction', wall, 0, .45, false)
  range('Noise', noise, 0, 1, false)
  if (food + hazards + 5 > (size - 2) ** 2) throw Error('Too many objects for this map')
  if (!['solo', 'race', 'team'].includes(task) || !['grid', 'continuous'].includes(motion) ||
      typeof stagger !== 'boolean' || typeof communication !== 'boolean') throw Error('Invalid world settings')
  if (task === 'solo' && count !== 1) throw Error('Select team or race for more than one agent')
  return { seed, size, food, count, noise, limit, task, motion, wall, hazards, drift, stagger, communication }
}

function layout(o, random) {
  const { size: n, food, wall, hazards } = o
  for (let attempt = 0; attempt < 128; ++attempt) {
    const walls = [], free = []
    for (let i = 0; i < n * n; ++i) {
      walls[i] = +(random.random() < wall || i < n || i >= n * (n - 1) || i % n === 0 || i % n === n - 1)
      if (!walls[i]) free.push(i)
    }
    if (free.length < food + hazards + 5) continue
    const [start, ...items] = random.choose(free.length, food + 1).map(i => free[i])
    const reach = new Set([start])
    for (const pos of reach) {
      for (const next of [pos - n, pos + n, pos - 1, pos + 1]) if (!walls[next]) reach.add(next)
    }
    if (items.every(i => reach.has(i)) && reach.size >= food + hazards + 1)
      return { walls, start, items: new Set(items), reach: [...reach] }
  }
  throw Error('No reachable layout in 128 attempts. Try fewer walls or a larger map.')
}

function sensorCells(a, n) {
  const indices = []
  const c = cell(a, n)
  for (let y = Math.floor(c / n) - 2; y <= Math.floor(c / n) + 2; ++y) {
    for (let x = c % n - 2; x <= c % n + 2; ++x) {
      indices.push(y < 0 || x < 0 || y >= n || x >= n ? -1 : y * n + x)
    }
  }
  return indices
}

// Exchange only overlapping sensor bits. Registration uses agent coordinates.
// Decisions are simultaneous, so communication cannot depend on update order.
function confer(batch) {
  const sums = new Map()
  for (const { cells, input } of batch) {
    cells.forEach((i, j) => {
      if (i < 0) return
      if (!sums.has(i)) sums.set(i, [0, 0])
      const pair = sums.get(i)
      pair[0] += 2 * input[j] - 1
      pair[1] += 2 * input[j + 25] - 1
    })
  }
  for (const { cells, input } of batch) {
    cells.forEach((i, j) => {
      if (i < 0) return
      const [wall, food] = sums.get(i)
      if (wall) input[j] = +(wall > 0)
      if (food) input[j + 25] = +(food > 0)
    })
  }
}

export class Arena {
  constructor(engine, options = {}) {
    if (engine.info.input !== 55 || engine.info.output !== 4)
      throw Error('GridWorld requires 55 PICO observations and four movement logits')
    const o = this.options = config(options)
    this.engine = engine
    this.random = new PCG(o.seed)
    this.events = new PCG((o.seed ^ 0x57cdef40) >>> 0)
    Object.assign(this, layout(o, this.random))
    const safe = this.reach.filter(i => i !== this.start && !this.items.has(i))
    this.hazards = new Set(this.events.choose(safe.length, o.hazards).map(i => safe[i]))
    this.t = this.calls = 0
    this.agents = []
    this.changes = []
    if (o.count > engine.info.sessions) throw Error('Allocate at least one session per agent')
    for (let id = 0; id < o.count; ++id) this._add()
  }

  get success() { return !this.items.size }
  get done() { return this.success || this.t >= this.options.limit || !this.agents.some(a => a.active) }

  _add() {
    const id = this.agents.length
    range('Session', id, 0, maxAgents - 1)
    if (id >= this.engine.info.sessions) throw Error('Allocate a spare session before adding agents')
    const n = this.options.size
    const available = this.reach.filter(i => !this.items.has(i) && !this.hazards.has(i))
    const pos = !id || !available.length ? this.start : available[this.events.below(available.length)]
    this.engine.reset(id)
    this.agents.push({ id, x: pos % n, y: Math.floor(pos / n), collected: 0, last: -1, got: 0,
      period: this.options.stagger ? 1 + id % 3 : 1, due: this.t, trail: [pos], actions: [], active: true })
    return id
  }

  spawn() {
    if (this.t >= this.options.limit || this.success) throw Error('Episode ended')
    const id = this._add()
    if (this.options.task === 'solo') this.options.task = 'team'
    this.changes.push({ at: this.t, spawn: true })
    return id
  }

  remove(id) {
    range('Agent', id, 0, this.agents.length - 1)
    if (this.done || !this.agents[id].active) throw Error('Agent no longer available')
    this.agents[id].active = false
    this.changes.push({ at: this.t, remove: id })
  }

  _sense(a) {
    const cells = sensorCells(a, this.options.size)
    const input = new Float32Array(55)
    cells.forEach((i, j) => {
      input[j] = i < 0 ? 1 : this.walls[i]
      input[j + 25] = +this.items.has(i)
    })
    if (this.options.noise) {
      for (let j = 0; j < 50; ++j) if (this.random.random() < this.options.noise) input[j] = 1 - input[j]
    }
    if (a.last >= 0) input[50 + a.last] = 1
    input[54] = a.got
    return { a, cells, input }
  }

  _move(a, action) {
    const { size: n, motion } = this.options
    const stride = motion === 'grid' ? 1 : .625
    const next = { x: a.x + dx[action] * stride, y: a.y + dy[action] * stride }
    if (!this.walls[cell(next, n)]) Object.assign(a, next)
    const index = cell(a, n)
    a.got = +this.items.delete(index)
    a.collected += a.got
    a.due = this.t + a.period + +this.hazards.has(index)
    a.trail.push(index)
    a.actions.push(action)
    a.last = action
  }

  _drift() {
    const taken = new Set(this.agents.filter(a => a.active).map(a => cell(a, this.options.size)))
    const available = this.reach.filter(i => !taken.has(i) && !this.hazards.has(i) && !this.items.has(i))
    if (!available.length) return
    this.items.delete([...this.items][this.events.below(this.items.size)])
    this.items.add(available[this.events.below(available.length)])
  }

  // All active sessions see the pre-movement world. Tied pickups go to the
  // lowest session ID. Rendering is deliberately separate from the hot loop.
  advance(intervention) {
    if (this.done) return
    const batch = this.agents.filter(a => a.active && a.due <= this.t).map(a => this._sense(a))
    if (this.options.communication) confer(batch)
    for (const { a, input } of batch) {
      intervention?.({ engine: this.engine, input, session: a.id, t: this.t })
      const { action, logits } = this.engine.step(input, a.id)
      range('Action', action, 0, 3)
      if (!a.id) {
        this.input = Array.from(input)
        this.logits = Array.from(logits)
      }
      this._move(a, action)
      ++this.calls
    }
    ++this.t
    if (this.options.drift && this.t % this.options.drift === 0 && !this.done) this._drift()
  }

  tick(intervention) {
    this.advance(intervention)
    return this.view()
  }

  view() {
    const { size, task, limit } = this.options
    const best = Math.max(...this.agents.map(a => a.collected))
    return {
      size, task, limit, walls: this.walls.slice(), food: [...this.items], hazards: [...this.hazards],
      agents: this.agents.map(a => ({ ...a, trail: a.trail.slice(), actions: a.actions.slice() })),
      t: this.t, calls: this.calls, done: this.done, success: this.success,
      winners: task === 'race' && this.done ? this.agents.filter(a => a.collected === best).map(a => a.id) : [],
      input: this.input?.slice() ?? [], logits: this.logits?.slice() ?? [],
    }
  }

  // Rebuild environment and random streams from a bounded action journal.
  // Only native checksummed, model-bound checkpoints restore recurrent state.
  save() {
    return {
      version: 1, options: { ...this.options }, t: this.t, changes: this.changes.map(e => ({ ...e })),
      logits: this.logits?.slice() ?? [], actions: this.agents.map(a => a.actions.slice()),
      checkpoints: this.agents.map(a => Array.from(this.engine.checkpoint(a.id))),
    }
  }

  static restore(engine, data) {
    const { version, options, t, changes, actions, checkpoints, logits } = data
    if (version !== 1 || ![changes, actions, checkpoints, logits].every(Array.isArray) ||
        changes.length > maxAgents * 2 || actions.length > maxAgents || checkpoints.length !== actions.length ||
        ![0, 4].includes(logits.length) || !logits.every(Number.isFinite))
      throw Error('Invalid arena snapshot')
    range('Saved tick', t, 0, config(options).limit)
    const cursor = new Uint16Array(actions.length)
    for (const path of actions) if (!Array.isArray(path) || path.length > t) throw Error('Invalid action journal')
    const arena = new Arena({
      info: engine.info,
      reset(id) { range('Session', id, 0, actions.length - 1) },
      step(_, id) { return { action: actions[id][cursor[id]++], logits } },
    }, options)
    let event = 0
    while (true) {
      while (changes[event]?.at === arena.t) {
        const change = changes[event++]
        if (change.spawn === true) arena.spawn()
        else arena.remove(change.remove)
      }
      if (arena.t === t) break
      if (arena.done) throw Error('Action journal extends past episode end')
      arena.advance()
    }
    if (event !== changes.length || arena.agents.length !== actions.length ||
        actions.some((path, i) => path.length !== cursor[i])) throw Error('Inconsistent action journal')
    const old = checkpoints.map((bytes, id) => {
      const previous = engine.checkpoint(id)
      if (!Array.isArray(bytes) || bytes.length !== previous.length ||
          bytes.some(b => !Number.isInteger(b) || b < 0 || b > 255)) throw Error('Invalid state bytes')
      return previous
    })
    try {
      checkpoints.forEach((bytes, id) => engine.restore(Uint8Array.from(bytes), id))
    } catch (error) {
      old.forEach((bytes, id) => engine.restore(bytes, id))
      throw error
    }
    arena.engine = engine
    return arena
  }
}

// Paired closed-loop trials share layout seeds. Observations may differ after
// an intervention. Use trace playback for identical-input diagnostics.
export function paired(engine, options = {}, intervention) {
  const { seed = 42, noise = .05, episodes = 8 } = options
  range('Episodes', episodes, 1, 128)
  range('First seed', seed, 0, maxSeed - episodes + 1)
  const pairs = []
  function play(seed, noise, hook) {
    const arena = new Arena(engine, { ...options, task: 'solo', count: 1, seed, noise })
    while (!arena.done) arena.advance(hook)
    const { collected, actions } = arena.agents[0]
    return { success: arena.success, collected, steps: arena.t, actions }
  }
  for (let i = 0; i < episodes; ++i) {
    pairs.push({
      seed: seed + i, baseline: play(seed + i, intervention ? noise : 0),
      modified: play(seed + i, noise, intervention),
    })
  }
  function summary(arm) {
    const mean = key => pairs.reduce((sum, pair) => sum + pair[arm][key], 0) / episodes
    return { successRate: mean('success'), meanFood: mean('collected'), meanSteps: mean('steps') }
  }
  const baseline = summary('baseline'), modified = summary('modified')
  return { episodes, pairs, baseline, modified, successDelta: modified.successRate - baseline.successRate }
}

export function benchmarkPopulation(engine, options = {}) {
  const { count = 8 } = options
  const arena = new Arena(engine, { ...options, count, task: 'team' })
  const start = performance.now()
  while (!arena.done) arena.advance()
  const elapsedMs = performance.now() - start
  const calls = arena.calls, ticks = arena.t
  return { count, calls, ticks, elapsedMs, callsPerSecond: elapsedMs ? calls * 1000 / elapsedMs : null,
    ticksPerSecond: elapsedMs ? ticks * 1000 / elapsedMs : null }
}
