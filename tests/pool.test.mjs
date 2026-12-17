import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import {pool} from '../src/simulation/pool.js'
import {Arena} from '../src/simulation/navigation.js'
import {sha} from '../src/models/format.js'
import {open} from '../src/runtime/engine.js'
const wasm=read('wasm/pico.wasm'),primary=read('models/pico1.pico')
const bytes=read('models/ascent.pico'),digest=await sha(bytes)
const create=mode=>pool(wasm,primary,{mode,compact:true},['',digest,digest],[{sha:digest,bytes}])
test('mixed sessions match independent controllers and survive mode transfer',async()=>{
 const a=await create(0)
 assert.equal(a.info.pools,2)
 const ref=await Promise.all([primary,bytes,bytes].map(b=>open(wasm,b,{compact:true})))
 for(let k=0;k<20;k++)for(const [i,e] of ref.entries()){
  const x=new Float32Array(55).fill((i+k)/20)
  assert.deepEqual(a.step(x,i),e.step(x))
  assert.deepEqual(a.state(i),e.state())
 }
 const world=new Arena(a,{count:3,seed:42,task:'race'})
 for(let k=0;k<5;k++)world.advance()
 const b=await create(3)
 const copy=Arena.restore(b,world.save())
 for(let i=0;i<3;i++)assert.deepEqual(a.state(i),b.state(i))
 while(!world.done){
  world.advance();copy.advance()
  assert.deepEqual(copy.view().agents,world.view().agents)
 }
 await assert.rejects(pool(wasm,primary,{},[digest],[]),/Missing/)
 await assert.rejects(pool(wasm,primary,{},[digest],[{sha:digest,bytes:primary}]),/changed/)
})
