import {open} from '../runtime/engine.js'
import {strategies} from '../memory/planner.js'
import {check,integer} from '../models/format.js'
const now=()=>performance.now()
export function statistics(samples){
 const a=samples.slice().sort((x,y)=>x-y)
 check(a.length>0&&a.every(t=>Number.isFinite(t)&&t>=0),'Invalid timing series')
 return {median:(a[a.length>>1]+a[(a.length-1)>>1])/2,p95:a[Math.ceil(a.length*.95)-1]}
}
export function delta(a,b){
 check(a.length===b.length,'Incompatible dimensions')
 let d=0
 for(let i=0;i<a.length;i++)d=Math.max(d,Math.abs(a[i]-b[i]))
 return d
}
export async function measure(wasm,bytes,rows,{samples=20,iters=64,warmup=8,sessions=1},progress=()=>{}){
 integer(samples,3,100);integer(iters,8,2048);integer(warmup,0,500);integer(sessions,1,128)
 check(samples*(iters+warmup)<=40000,'Reduce samples, warmup or iterations')
 const ref=[],results=[]
 for(const opt of strategies){
  progress(results.length,strategies.length)
  let t=now()
  const e=await open(wasm,bytes,{...opt,sessions})
  check(rows.length>0&&rows.length*(e.info.hidden+e.info.output)<=4*1048576,'Reduce the number of benchmark observations')
  const loadMs=now()-t
  t=now();e.step(rows[0]);const firstUs=(now()-t)*1000
  const clear=()=>{for(let s=0;s<sessions;s++)e.reset(s)}
  clear()
  let logitError=0,stateError=0,mismatches=0
  const single=[]
  for(const [k,x] of rows.entries()){
   const s=k%sessions
   t=now();const {action,logits}=e.step(x,s);single.push((now()-t)*1000)
   const state=e.state(s)
   if(!results.length)ref.push({action,logits,state})
   else{
    logitError=Math.max(logitError,delta(ref[k].logits,logits))
    stateError=Math.max(stateError,delta(ref[k].state,state))
    mismatches+= +(ref[k].action!==action)
   }
  }
  t=now()
  for(let j=0;j<32;j++)e.restore(e.checkpoint())
  const checkpointUs=(now()-t)*1000/32
  const means=[]
  let checksum
  for(let n=0;n<samples;n++){
   clear()
   for(let k=0;k<warmup;k++)e.step(rows[k%rows.length],k%sessions)
   let sum=0
   t=now()
   for(let k=0;k<iters;k++)sum+=e.step(rows[k%rows.length],k%sessions).action
   const elapsed=now()-t
   check(elapsed>0,'Clock resolution insufficient. Increase iterations.')
   means.push(elapsed*1000/iters)
   check(checksum===undefined||checksum===sum,'Repeated action checksum changed')
   checksum=sum
  }
  const stats=statistics(means)
  results.push({info:e.info,loadMs,firstUs,...stats,stepsPerSecond:1e6/stats.median,checkpointUs,means,single,singleP95:statistics(single).p95,logitError,stateError,mismatches,checksum})
 }
 return {rows:results,observations:rows.length}
}
