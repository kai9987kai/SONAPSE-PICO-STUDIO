import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync as read, writeFileSync as save} from 'node:fs'
import {createHash} from 'node:crypto'
import {adapt} from '../src/plasticity/adapter.js'
import {open} from '../src/runtime/engine.js'

const wasm = read('wasm/pico.wasm')
const module = new WebAssembly.Module(wasm)
const load = name => open(module, read('models/'+name+'.pico'), {mode:3,compact:true,sessions:2})
const copy = data => JSON.parse(JSON.stringify(data))

test('adapter uses frozen paired controls and restores both live sessions', async () => {
  const e = await load('connectome')
  e.step(new Float32Array(e.info.input).fill(.3),0)
  e.step(new Float32Array(e.info.input).fill(.7),1)
  const initial = [e.checkpoint(0),e.checkpoint(1)]
  const run = adapt(e)
  assert.deepEqual(copy(run),run)
  assert.deepEqual(adapt(e),run)
  assert.deepEqual([e.checkpoint(0),e.checkpoint(1)],initial)
  assert.equal(run.before.adaptive,run.before.frozen)
  assert.equal(run.after.frozen,run.before.frozen)
  assert.equal(run.memoryBytes,4*e.info.output)
  assert.equal(run.checkpointBytes,Buffer.byteLength(JSON.stringify(run.checkpoint)))
  assert.equal(run.before.retention,1)
  assert.equal(run.forgetting,1-run.after.retention)
  assert.equal(run.curve.reduce((s,i)=>s+i.count,0),run.steps)
  assert.equal(run.curve.reduce((s,i)=>s+i.count-i.correct,0),run.updates)
  assert.ok(run.updates>0)
  assert.ok(run.after.adaptive>run.before.adaptive)
  assert.ok(run.forgetting>0)
  const zero = adapt(e,{rate:0})
  assert.deepEqual(zero.before,zero.after)
  assert.equal(zero.updates,0)
})

test('partial-episode continuation equals full run, saved adapters can roll back', async () => {
  const e = await load('bias')
  const settings = {seed:712,rate:0.1,clip:0.03}
  const initial = adapt(e,{...settings,steps:57})
  const checkpoint = copy(initial.checkpoint)
  const resumed = adapt(e,{...settings,steps:71,checkpoint})
  const continuous = adapt(e,settings)
  assert.deepEqual(resumed.checkpoint,continuous.checkpoint)
  assert.deepEqual(resumed.after,continuous.after)
  assert.deepEqual(resumed.before,initial.after)
  const rewind = adapt(e,{...settings,steps:0,checkpoint})
  assert.deepEqual(rewind.after,initial.after)
  assert.deepEqual(rewind.checkpoint,initial.checkpoint)
  assert.deepEqual(checkpoint,initial.checkpoint)
  assert.ok(continuous.checkpoint.offsets.every(x => Math.abs(x) <= 2))
  assert.deepEqual(continuous.checkpoint,adapt(e,{...settings,rate:0.03}).checkpoint)
})

test('reject invalid hyperparameters, modified and wrong-model adapters', async () => {
  const e = await load('bias')
  for (const o of [{steps:2049},{steps:-1},{seed:1.2},{rate:Infinity},{rate:1.1},{clip:0},{clip:NaN}])
    assert.throws(()=>adapt(e,o))
  const {checkpoint} = adapt(e)
  const other = await load('ascent')
  assert.equal(e.info.output,other.info.output)
  assert.throws(()=>adapt(other,{checkpoint}),/same model/)
  assert.throws(()=>adapt(e,{checkpoint,seed:43}),/seed/)
  assert.throws(()=>adapt(e,{checkpoint:{...checkpoint,seen:12}}),/checksum/)
  for(const x of [NaN,Infinity,3,{},null]){
    const bad = copy(checkpoint)
    bad.offsets[0]=x
    assert.throws(()=>adapt(e,{checkpoint:bad}),/offsets/)
  }
})

if (process.argv.includes('--measure')) {
  const digest = p => createHash('sha256').update(read(p)).digest('hex')
  const rows = []
  for (const {id,sha} of JSON.parse(read('models/manifest.json')).models) {
    const engine = await load(id)
    assert.equal(sha,digest('models/'+id+'.pico'))
    const runs = []
    for (let seed=40; seed<48; seed++) {
      const stream = createHash('sha256')
      const result = adapt({...engine,step(x) {
        stream.update(new Uint8Array(x.buffer,x.byteOffset,x.byteLength))
        return engine.step(x)
      }},{seed})
      runs.push({...result,streamSha256:stream.digest('hex')})
    }
    const mean = f => runs.reduce((sum,r)=>sum+f(r),0)/runs.length
    rows.push({id,sha,info:engine.info,
      frozen:mean(r=>r.before.frozen),adaptive:mean(r=>r.after.adaptive),
      forgetting:mean(r=>r.forgetting),runs})
  }
  const report = {
    id:'pico-offset-v1-seeds-40-47',date:new Date().toISOString(),status:'Preliminary',
    runtime:JSON.parse(read('native/pin.json')).commit,node:process.version,
    wasm:digest('wasm/pico.wasm'),source:digest('src/plasticity/adapter.js'),
    reproduction:'node tests/plasticity.test.mjs --measure',
    protocol:'Synthetic shifted argmax task. Each seed starts with zero offsets. Stream SHA-256 over concatenated little-endian float32 observations for before, training and after. See docs/PLASTICITY.md.',
    rows
  }
  save('benchmarks/plasticity.json',JSON.stringify(report,null,2)+'\n')
  console.table(rows.map(({id,frozen,adaptive,forgetting})=>({id,frozen,adaptive,forgetting})))
}
