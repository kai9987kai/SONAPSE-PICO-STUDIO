import {integer,check} from '../models/format.js'
export const modes=['FP32','Packed','Stream','ROM']
export const strategies=modes.flatMap((_,mode)=>[false,true].map(compact=>({mode,compact})))
export function plan(i,storage,o){
 const {sessions,workers,ram,flash,reserve,io,checkpoints}=o
 integer(sessions,1,1e6);integer(workers,1,4096);integer(ram,1,2**40);integer(flash,0,2**40);integer(reserve,0,2**40)
 integer(io,1,65536);integer(checkpoints,0,1000000)
 const shared=i.metadataBytes+i.weightBytes
 const worker=i.scratchBytes+io*(i.input+i.output+1)*4
 const fixed=shared+checkpoints*i.checkpointBytes+reserve
 const total=fixed+sessions*i.stateBytes+workers*worker
 check(Number.isSafeInteger(total),'Budget overflow')
 return {storage,metadata:i.metadataBytes,weights:i.weightBytes,state:i.stateBytes*sessions,scratch:i.scratchBytes*workers,io:io*(i.input+i.output+1)*4*workers,checkpoints:checkpoints*i.checkpointBytes,reserve,total,remaining:ram-total,
 maxSessions:storage>flash?0:Math.max(0,Math.floor((ram-fixed-workers*worker)/i.stateBytes)),maxWorkers:storage>flash?0:Math.max(0,Math.floor((ram-fixed-sessions*i.stateBytes)/worker)),fits:total<=ram&&storage<=flash}
}
export function optimize(rows,bytes,o){
 const weights=[o.memoryWeight,o.latencyWeight,o.errorWeight]
 check(weights.every(x=>Number.isFinite(x)&&x>=0)&&weights.some(x=>x>0),'Provide non-negative weights with positive sum')
 const items=rows.map(r=>{
  const memory=plan(r.info,bytes,o)
  const metrics=[memory.total,r.median,Math.max(r.logitError,r.stateError)]
  return {...r,memory,metrics,eligible:memory.fits&&r.mismatches===0&&metrics[2]<=o.tolerance&&r.median<=o.latency}
 })
 const candidates=items.filter(x=>x.eligible)
 for(const x of candidates){
  x.front=!candidates.some(y=>y.metrics.every((v,j)=>v<=x.metrics[j])&&y.metrics.some((v,j)=>v<x.metrics[j]))
  x.score=x.metrics.reduce((s,v,j)=>s+weights[j]*v/(Math.max(...candidates.map(y=>y.metrics[j]))||1),0)
 }
 const best=candidates.filter(x=>x.front).sort((a,b)=>a.score-b.score)[0]
 return {items,best:best||null}
}

