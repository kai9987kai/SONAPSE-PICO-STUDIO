import {binary} from '../models/format.js'
let workerURL
export function client(){
 workerURL??=URL.createObjectURL(new Blob([globalThis.PICO.worker],{type:'text/javascript'}))
 const worker=new Worker(workerURL),pending=new Map()
 let id=0,closed=false
 function close(reason='Cancelled'){
  worker.terminate();closed=true
  for(const {reject} of pending.values())reject(Error(reason))
  pending.clear()
 }
 worker.onerror=e=>close(e.message||'Worker failed to start')
 worker.onmessage=({data})=>{
  const q=pending.get(data.id)
  if(!q)return
  if(data.progress){q.progress?.(...data.progress);return}
  pending.delete(data.id)
  if(data.error)q.reject(Error(data.error))
  else q.resolve(data.value)
 }
 function call(type,payload,progress){
  if(closed)return Promise.reject(Error('Worker closed'))
  return new Promise((resolve,reject)=>{
   pending.set(++id,{resolve,reject,progress})
   worker.postMessage({type,payload,id})
  })
 }
 return {call,close,init:(bytes,digest,backend,options,checkpoint)=>call('init',{bytes,digest,wasm:binary(PICO[backend]),options,checkpoint})}
}
