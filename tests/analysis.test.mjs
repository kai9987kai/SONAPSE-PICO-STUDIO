import test from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync as read} from 'node:fs'
import {base64, binary, distribution, half, inspect, reader, replace, sha} from '../src/models/format.js'
import {convert} from '../src/models/conversion.js'
import {dataset, generated, parseRows} from '../src/datasets/sequences.js'
import {delta, measure, statistics} from '../src/benchmarks/measure.js'
import {plan, optimize, strategies} from '../src/memory/planner.js'
import {intervene} from '../src/experiments/interventions.js'
import {open} from '../src/runtime/engine.js'

const wasm = await WebAssembly.compile(read('wasm/pico.wasm'))
const bytes = new Uint8Array(read('models/ascent.pico'))
const meta = await inspect(bytes)
const inputs = generated(55, 16, 42)
const hash = b => createHash('sha256').update(b).digest()
const opts = {mode:3, compact:true}

test('file and content checksums are distinct, all catalog leaves decode safely', async () => {
  for (const model of JSON.parse(read('models/manifest.json')).models) {
    const data = read('models/'+model.id+'.pico')
    const m = await inspect(data, model.sha)
    assert.equal(m.sha, hash(data).toString('hex'))
    assert.deepEqual(data.subarray(-32), hash(data.subarray(0,-32)))
    assert.deepEqual(binary(base64(data)), new Uint8Array(data))
    const net = await open(wasm, data)
    assert.equal(net.info.input, m.input)
    assert.equal(net.info.hidden, m.hidden)
    assert.equal(net.info.output, m.output)
    let n = 0
    for (const t of m.header.tensors) {
      const r = reader(data,m,t.name)
      n += r.rows*r.cols
      assert.ok(Number.isFinite(r.value(r.rows*r.cols-1)))
      assert.throws(() => r.value(-1))
      assert.throws(() => r.value(r.rows*r.cols))
    }
    assert.equal(n, m.params)
  }
  await assert.rejects(inspect(bytes, '0'.repeat(64)), /SHA-256/)
  const broken = bytes.slice()
  broken[meta.base] ^= 2
  await assert.rejects(inspect(broken), /checksum/)
  for (const data of [new Uint8Array(44), bytes.slice(0,40), new Uint8Array(8388609)])
    await assert.rejects(inspect(data))
})

test('rechecksummed malformed descriptors and nonfinite scales are rejected', async () => {
  const w = meta.header.tensors.find(t => t.name === 'w_ih')
  const original = reader(bytes,meta,w.name)
  function patch(spec) {
    return replace(bytes,meta,{w_ih:{
      dtype:w.dtype,
      data:bytes.slice(meta.base+w.offset,meta.base+w.offset+w.nbytes),
      scale:bytes.slice(meta.base+w.scale.offset,meta.base+w.scale.offset+w.scale.nbytes),
      ...spec
    }})
  }
  await assert.rejects(patch({data:new Uint8Array(1)}), /bounds/)
  await assert.rejects(patch({scale:new Uint8Array(w.scale.nbytes).fill(255)}), /finite/)
  const overlap = bytes.slice()
  const old = new TextEncoder().encode('"offset":168')
  const pos = Buffer.from(overlap).indexOf(old)
  assert.ok(pos >= 12)
  overlap.set(new TextEncoder().encode('"offset":100'),pos)
  overlap.set(hash(overlap.subarray(0,-32)),overlap.length-32)
  await assert.rejects(inspect(overlap), /verlap/)
  const variants = await patch({data:new Uint8Array(w.nbytes).fill(0x78)})
  const r = reader(variants,await inspect(variants),'w_ih')
  const scale = new DataView(bytes.buffer).getUint16(meta.base+w.scale.offset,true)
  assert.equal(r.value(0), -8*half(scale))
  assert.equal(r.value(1), 7*half(scale))
  assert.notEqual(original.value(0),r.value(0))
  assert.equal(half(1),2**-24)
  assert.equal(half(0xc000),-2)
  const d = distribution([0,0,-2,4])
  assert.equal(d.bins.reduce((a,b)=>a+b),4)
  assert.deepEqual([d.zeros,d.min,d.max,d.mean],[.5,-2,4,.5])
})

test('normalization uses training rows only, flags duplicates across splits and binds preprocessing', async () => {
  const raw = Array.from({length:20}, (_,j) => [j,3])
  raw[19] = raw[0].slice()
  const d = await dataset(raw,'example',true,2)
  assert.deepEqual(d.split,[14,16])
  assert.deepEqual([d.duplicates,d.leaks],[1,1])
  assert.equal(d.features[0].mean,6.5)
  assert.equal(d.features[0].sd,Math.sqrt(16.25))
  assert.equal(d.rows[18][0],Math.fround(11.5/Math.sqrt(16.25)))
  assert.ok(d.rows.every(r=>r[1]===0))
  assert.deepEqual(raw[0],[0,3])
  const csv = raw.map(row=>row.join(',')).join('\r\n')
  assert.equal((await dataset(parseRows(csv),'csv',true,2)).sha,d.sha)
  assert.equal((await dataset(parseRows(JSON.stringify(raw)),'json',true,2)).sha,d.sha)
  assert.notEqual((await dataset(raw,'example',false,2)).sha,d.sha)
  assert.notEqual((await dataset(raw,'example',true,3)).sha,d.sha)
  assert.deepEqual(generated(55,16,42),inputs)
  assert.notDeepEqual(generated(55,16,43),inputs)
})

test('reject invalid rows, normalization overflow and excessive generator work', async () => {
  for (const a of [[], [[1,2],[1]], [[null]], [[Infinity]], [['2']], [[1e12]], parseRows('1,,3')])
    await assert.rejects(dataset(a,'bad'))
  await assert.rejects(dataset([[1]],'bad',true,8))
  await assert.rejects(dataset([[0],[1e-45],[0],[1e10],[0]],'overflow',true,1))
  assert.throws(()=>generated(55,10000,4))
  assert.throws(()=>generated(4097,1,4))
})

test('sample p95 is nearest rank. Step latency and sample-mean latency are computed separately', async () => {
  const values = Array.from({length:20},(_,i)=>20-i)
  assert.deepEqual(statistics(values),{median:10.5,p95:19})
  assert.equal(values[0],20)
  assert.deepEqual(statistics([7,4,6]),{median:6,p95:7})
  for (const bad of [[],[NaN],[1,-1],[Infinity]]) assert.throws(()=>statistics(bad))
  assert.equal(delta([0,1,4],[0,-2,5]),3)
  assert.throws(()=>delta([0],[]))
  const recipe = {samples:3,iters:16,warmup:5,sessions:3}
  const events = []
  const run = await measure(wasm,bytes,inputs,recipe,(i,n)=>events.push([i,n]))
  assert.equal(run.observations,16)
  assert.deepEqual(events,strategies.map((_,k)=>[k,8]))
  const separate = await Promise.all(Array.from({length:3},()=>open(wasm,bytes)))
  for(let i=0;i<5;i++) separate[i%3].step(inputs[i])
  const checksum = inputs.reduce((s,x,k)=>s+separate[k%3].step(x).action,0)
  for (const [i,r] of run.rows.entries()) {
    assert.equal(r.info.mode,strategies[i].mode)
    assert.equal(r.info.compact,strategies[i].compact)
    assert.equal(r.info.sessions,3)
    assert.equal(r.checksum,checksum)
    assert.equal(r.mismatches,0)
    assert.ok(r.logitError<=1e-5 && r.stateError<=1e-5)
    assert.equal(r.means.length,3)
    assert.equal(r.single.length,16)
    assert.equal(r.median,statistics(r.means).median)
    assert.equal(r.p95,Math.max(...r.means))
    assert.equal(r.singleP95,Math.max(...r.single))
    assert.equal(r.stepsPerSecond,1e6/r.median)
    assert.ok([r.loadMs,r.firstUs,r.checkpointUs].every(v=>Number.isFinite(v)&&v>=0))
  }
  await assert.rejects(measure(wasm,bytes,inputs,{samples:100,iters:2048}))
})

const budget = {
  ram:2**20, flash:2**20, sessions:5, workers:2, io:3, checkpoints:2, reserve:4096,
  memoryWeight:1, latencyWeight:0, errorWeight:0, latency:10, tolerance:1e-5
}

test('planner accounts for session sharing, static C workspace, I/O, reserves and independent limits', async () => {
  const {info} = await open(wasm,bytes,{...opts,sessions:5})
  const storage = bytes.length, p = plan(info,storage,budget)
  const io = 3*(55+4+1)*4
  const expected = info.staticBytes + info.scratchBytes + 2*io + 2*info.checkpointBytes + 4096
  assert.equal(p.total,expected)
  assert.equal(p.state,5*28*4)
  assert.equal(p.remaining,budget.ram-expected)
  const exact = plan(info,storage,{...budget,ram:expected,flash:storage})
  assert.deepEqual([exact.fits,exact.maxSessions,exact.maxWorkers],[true,5,2])
  const low = plan(info,storage,{...budget,ram:expected-1})
  assert.deepEqual([low.fits,low.maxSessions,low.maxWorkers],[false,4,1])
  const flash = plan(info,storage,{...budget,flash:storage-1})
  assert.deepEqual([flash.fits,flash.maxSessions,flash.maxWorkers],[false,0,0])
  for (const bad of [{workers:0},{sessions:1.5},{reserve:-1},{ram:Infinity}])
    assert.throws(()=>plan(info,storage,{...budget,...bad}))
})

test('optimizer excludes failed comparisons and dominated strategies, then honors objective weights', async () => {
  const {info} = await open(wasm,bytes,opts)
  const sample = (id,weightBytes,median,stateError=0,mismatches=0) => ({
    id,info:{...info,weightBytes},median,stateError,mismatches,logitError:0
  })
  const rows = [
    sample('lean',100,8),sample('fast',300,2),sample('dominated',400,4),
    sample('inaccurate',0,1,.001),sample('changed',0,1,0,1),sample('slow',0,11)
  ]
  const result = optimize(rows,bytes.length,budget)
  assert.deepEqual(result.items.filter(x=>x.front).map(x=>x.id),['lean','fast'])
  assert.equal(result.best.id,'lean')
  assert.equal(optimize(rows,bytes.length,{...budget,memoryWeight:0,latencyWeight:1}).best.id,'fast')
  assert.equal(optimize(rows,bytes.length,{...budget,ram:1}).best,null)
  assert.throws(()=>optimize(rows,bytes.length,{...budget,memoryWeight:0}))
})
