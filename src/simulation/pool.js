import {open} from '../runtime/engine.js'
import {check,sha,integer} from '../models/format.js'

// Each distinct model owns one immutable weight allocation and one scratch
// area. Session slots are local to that allocation, even for future births.
export async function pool(wasm,primary,options,roster=[],assets=[]){
 check(Array.isArray(roster)&&roster.length<=128,'Invalid controller roster')
 const first=await sha(primary)
 const ids=Array.from({length:128},(_,i)=>roster[i]||first)
 const counts=new Map()
 const slots=ids.map(id=>{
  const slot=counts.get(id)||0
  counts.set(id,slot+1)
  return slot
 })
 check(counts.size<=5,'At most five controller pools')
 const models=new Map()
 for(const [digest,sessions] of counts){
  const bytes=digest===first?primary:assets.find(x=>x.sha===digest)?.bytes
  check(bytes&&await sha(bytes)===digest,'Missing or changed navigation model')
  const net=await open(wasm,bytes,{...options,sessions})
  check(net.info.input===55&&net.info.output===4,'Incompatible navigation controller')
  models.set(digest,net)
 }
 function call(method,id,...args){
  integer(id,0,127,'Agent')
  return models.get(ids[id])[method](...args,slots[id])
 }
 return {
  info:{input:55,output:4,sessions:128,pools:models.size},
  step:(x,id)=>call('step',id,x),reset:id=>call('reset',id),
  checkpoint:id=>call('checkpoint',id),restore:(x,id)=>call('restore',id,x),
  state:id=>call('state',id),ids
 }
}
