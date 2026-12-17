// Optional experiment. The online rule can change only a separate vector of
// action offsets. Real inference, including the recurrent state, stays in C.
import {check, hex, integer} from '../models/format.js'

const protocol = 'pico-offset-v1'
const shift = 1.5, limit = 2, heldOut = 128, block = 16

// Replay uses 16-observation episodes, so continuing an arbitrary checkpoint
// only requires reconstructing the previous 0..15 observations in its episode.
function observations(seed, episode, validation, width) {
  let x = (seed ^ Math.imul(episode + 1, 0x9e3779b9) ^ (validation ? 0x511bc843 : 0x34621eb7)) >>> 0
  const obs = new Float32Array(width)
  return () => {
    for (let i=0; i<width; i++) {
      x = (Math.imul(x, 1664525) + 1013904223) >>> 0
      obs[i] = (x >>> 8) / 8388608 - 1
    }
    return obs
  }
}

function argmax(logits, offsets) {
  let index = 0
  for (let j=1; j<logits.length; j++) {
    if (logits[j] + offsets[j] > logits[index] + offsets[index]) index = j
  }
  return index
}

// CRC-32 protects against accidental corruption. It is not authentication.
function checksum(value) {
  let crc = -1
  for (const byte of new TextEncoder().encode(JSON.stringify(value))) {
    crc ^= byte
    for (let j=0; j<8; j++) crc = (crc >>> 1) ^ (-(crc & 1) & 0xedb88320)
  }
  return ((~crc) >>> 0).toString(16).padStart(8,'0')
}

function unpack(record, digest, seed, output) {
  if (record === null) return {seen:0, offsets:new Float32Array(output)}
  const {model, seen, offsets, crc32} = record
  check(record.protocol === protocol && model === digest && seed === record.seed,
    'Adapter checkpoint requires the same model, protocol and seed')
  integer(seen,0,1e8,'Checkpoint step')
  check(Array.isArray(offsets) && offsets.length === output &&
    offsets.every(x => Number.isFinite(x) && Math.fround(x) === x && Math.abs(x) <= limit),
  'Invalid adapter offsets')
  check(checksum({protocol, model, seed, seen, offsets}) === crc32, 'Adapter checkpoint checksum mismatch')
  return {seen,offsets:Float32Array.from(offsets)}
}

export function adapt(engine, {seed=42,rate=0.02,clip=0.1,steps=128,checkpoint=null} = {}) {
  integer(seed,0,0xffffffff,'Seed')
  integer(steps,0,2048,'Online steps')
  check(Number.isFinite(rate) && rate >= 0 && rate <= 1, 'Learning rate must be in [0,1]')
  check(Number.isFinite(clip) && clip > 0 && clip <= 1, 'Update clip must be in (0,1]')
  const {input,output} = engine.info
  check(output >= 2,'Adapter requires at least two output actions')
  const initial = engine.checkpoint()
  const model = hex(initial.subarray(8,40))
  const {seen,offsets} = unpack(checkpoint,model,seed,output)
  check(seen+steps <= 1e8,'Adapter step limit exceeded')
  const target = seed % output
  const teacher = new Float32Array(output)
  teacher[target] = shift
  const curve = []
  let updates = 0

  function evaluate() {
    let frozen=0, adaptive=0, retention=0
    for (let episode=0; episode<heldOut/block; episode++) {
      const generate=observations(seed,episode,true,input)
      engine.reset()
      for (let i=0; i<block; i++) {
        const {action,logits} = engine.step(generate())
        const label = argmax(logits,teacher)
        const predicted = argmax(logits,offsets)
        frozen += Number(action === label)
        adaptive += Number(predicted === label)
        retention += Number(predicted === action)
      }
    }
    return {frozen:frozen/heldOut,adaptive:adaptive/heldOut,retention:retention/heldOut}
  }

  try {
    const before = evaluate()
    const delta = Math.min(clip,rate)
    for (let start=seen-seen%block; start<seen+steps; start+=block) {
      const generate = observations(seed,start/block,false,input)
      engine.reset()
      let correct=0, count=0
      for (let i=start; i<Math.min(start+block,seen+steps); i++) {
        const {logits} = engine.step(generate())
        if (i < seen) continue
        const expected = argmax(logits,teacher)
        const predicted = argmax(logits,offsets)
        count++
        if (expected === predicted) correct++
        else if (delta) {
          // Online multiclass perceptron with hard bounds on both the
          // individual update and the accumulated logit offset.
          offsets[expected] = Math.min(limit,offsets[expected]+delta)
          offsets[predicted] = Math.max(-limit,offsets[predicted]-delta)
          updates++
        }
      }
      if (count) curve.push({seen:Math.min(start+block,seen+steps),count,correct})
    }
    const after = evaluate()
    const payload = {protocol,model,seed,seen:seen+steps,offsets:Array.from(offsets)}
    const saved = {...payload,crc32:checksum(payload)}
    return {
      protocol,seed,steps,rate,clip,target,shift,heldOut,updates,curve,before,after,
      forgetting:before.retention-after.retention,
      memoryBytes:offsets.byteLength,
      checkpoint:saved,
      checkpointBytes:new TextEncoder().encode(JSON.stringify(saved)).length,
      limitations:'Synthetic +1.5 logit target shift. Accuracy measures agreement with an artificial teacher. Original-task retention measures agreement with the frozen controller. No environment rewards or biological claims.'
    }
  } finally {
    engine.restore(initial)
  }
}
