import {open} from '../runtime/engine.js'
import {reader,replace,floats,integer,check,sha} from '../models/format.js'
import {delta} from '../benchmarks/measure.js'
import {random} from '../datasets/sequences.js'
import {paired} from '../simulation/navigation.js'
export function edit(o,rng){
 return ({engine,input,session,t})=>{
  if(t<o.start||t>=o.start+o.duration)return
  if(o.type==='noise'){for(let i=0;i<input.length;i++)input[i]+=(2*rng()-1)*o.value;return}
  if(o.type==='input'){input[o.index]+=o.value;return}
  const state=engine.state(session)
  state.fill(o.type==='replace'?o.value:0,o.index,o.index+o.count)
  engine.setState(state,session)
 }
}
export async function intervene(wasm,bytes,meta,rows,o){
 const modelEdit=['mask','weight'].includes(o.type)
 check(modelEdit||['suppress','replace','input','noise'].includes(o.type),'Unknown intervention')
 integer(o.start,0,rows.length-1,'Start');integer(o.duration,1,rows.length,'Duration')
 check(Number.isFinite(o.value)&&Math.abs(o.value)<=100,'Bounded value required')
 let variant
 if(modelEdit){
  const r=reader(bytes,meta,o.tensor)
  integer(o.index,0,r.rows*r.cols-1,'Weight');integer(o.count,1,r.rows*r.cols-o.index,'Count')
  const a=Float32Array.from({length:r.rows*r.cols},(_,k)=>r.value(k))
  for(let i=o.index;i<o.index+o.count;i++)a[i]=o.type==='mask'?0:a[i]+o.value
  variant=await replace(bytes,meta,{[o.tensor]:floats(a)})
 }else if(o.type==='input')integer(o.index,0,meta.input-1,'Input')
 else if(o.type!=='noise'){integer(o.index,0,meta.hidden-1,'Neuron');integer(o.count,1,meta.hidden-o.index,'Count')}
 const base=await open(wasm,bytes,o),test=await open(wasm,bytes,o),lesion=variant?await open(wasm,variant,o):null
 const series=[],hook=edit(o,random(o.seed))
 for(const [t,x] of rows.entries()){
  const y=Float32Array.from(x)
  if(!lesion)hook({engine:test,input:y,t,session:0})
  const active=lesion&&t>=o.start&&t<o.start+o.duration?lesion:test
  if(active===lesion)lesion.setState(test.state())
  const a=base.step(x),b=active.step(y)
  if(active===lesion)test.setState(lesion.state())
  series.push({t,baseline:a.action,modified:b.action,logit:delta(a.logits,b.logits),state:delta(base.state(),test.state()),a:[...a.logits],b:[...b.logits]})
 }
 let episodes=null
 if(o.navigation&&!lesion)episodes=paired(base,{seed:o.seed,episodes:8,noise:0},edit(o,random(o.seed)))
 return {series,variantSha:variant?await sha(variant):null,mismatches:series.filter(r=>r.baseline!==r.modified).length,maxLogit:Math.max(...series.map(r=>r.logit)),maxState:Math.max(...series.map(r=>r.state)),recoveryStep:series.find(r=>r.t>=o.start+o.duration&&r.state<=1e-5)?.t??null,episodes}
}
