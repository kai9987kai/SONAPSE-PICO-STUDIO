import {pool} from '../simulation/pool.js'
import {open} from '../runtime/engine.js'
import {inspect,check,reader,distribution,sha} from '../models/format.js'
import {verify,trace} from '../benchmarks/trace.js'
import {measure} from '../benchmarks/measure.js'
import {intervene} from '../experiments/interventions.js'
import {convert} from '../models/conversion.js'
import {Arena,paired,benchmarkPopulation} from '../simulation/navigation.js'
import {adapt} from '../plasticity/adapter.js'
import {strategies} from '../memory/planner.js'
let bytes,wasm,meta,engine,arena,team
async function request({type,payload:p,id}){
 switch(type){
 case 'init':{
  const data=await inspect(p.bytes,p.digest)
  const start=performance.now()
  const mod=await WebAssembly.compile(p.wasm)
  const net=await open(mod,p.bytes,p.options)
  check(data.input===net.info.input&&data.hidden===net.info.hidden&&data.output===net.info.output&&data.header.model.kind===net.info.kind,'Header and runtime disagree')
  if(p.checkpoint)net.restore(p.checkpoint)
  wasm=mod;meta=data;bytes=p.bytes;engine=net;arena=null;team=null
  return {meta,info:net.info,state:net.state(),coldMs:performance.now()-start}
 }
 case 'step':{
  const start=performance.now(),out=engine.step(p)
  return {...out,us:(performance.now()-start)*1000,state:engine.state()}
 }
 case 'batch':{
  const actions=[],start=performance.now()
  let out
  const before=engine.checkpoint()
  try{for(const x of p){out=engine.step(x);actions.push(out.action)}}catch(e){engine.restore(before);throw e}
  return {...out,actions,us:(performance.now()-start)*1000/p.length,state:engine.state()}
 }
 case 'reset':engine.reset();return engine.state()
 case 'checkpoint':return engine.checkpoint()
 case 'restore':engine.restore(p);return engine.state()
 case 'switch':{
  const next=await open(wasm,bytes,p)
  next.restore(engine.checkpoint())
  if(arena){
   const group=await pool(wasm,bytes,p,team.roster,team.assets)
   arena=Arena.restore(group,arena.save())
  }
  engine=next
  return engine.info
 }
 case 'tensor':{
  const r=reader(bytes,meta,p)
  return distribution(Float32Array.from({length:r.rows*r.cols},(_,i)=>r.value(i)))
 }
 case 'plans':{
  const results=[]
  for(const o of strategies)results.push((await open(wasm,bytes,o)).info)
  return results
 }
 case 'newWorld':case 'restoreWorld':{
  const net=await pool(wasm,bytes,engine.info,p.roster,p.assets)
  arena=type==='newWorld'?new Arena(net,p.data):Arena.restore(net,p.data)
  team={roster:p.roster,assets:p.assets}
  return arena.view()
 }
 case 'tick':return arena.tick()
 case 'spawn':arena.spawn();return arena.view()
 case 'remove':arena.remove(p);return arena.view()
 case 'saveWorld':return {...arena.save(),roster:team.roster}
 case 'agentState':return arena.engine.state(p)
 case 'experiment':{
  const {kind,options:o,rows}=p
  const progress=(k,n)=>postMessage({id,progress:[k,n]})
  switch(kind){
  case 'Parity':{
   check(await sha(p.fixture)===p.fixtureSha,'Reference checksum mismatch')
   const ep=trace(p.fixture,meta),results=[]
   for(const opt of strategies){
    progress(results.length,8)
    const e=await open(wasm,bytes,opt)
    results.push({...opt,...verify(e,ep)})
   }
   return {result:{results,pass:results.every(r=>r.pass)}}
  }
  case 'Benchmark':return {result:await measure(wasm,bytes,rows,o,progress)}
  case 'Intervention':return {result:await intervene(wasm,bytes,meta,rows,o)}
  case 'Compression':return convert(wasm,bytes,meta,rows,o)
  case 'Noise':return {result:paired(engine,o)}
  case 'Population':return {result:benchmarkPopulation(engine,o)}
  case 'Adaptation':return {result:adapt(engine,o)}
  }
 }
 }
 throw Error('Unsupported worker command')
}
let queue=Promise.resolve()
onmessage=({data})=>{
 queue=queue.then(async()=>{
  try{
   const value=await request(data)
   const transfers=[value?.state,value?.logits,value?.variant,value].filter(ArrayBuffer.isView).map(x=>x.buffer)
   postMessage({id:data.id,value},transfers)
  }catch(e){postMessage({id:data.id,error:e.message})}
 })
}
