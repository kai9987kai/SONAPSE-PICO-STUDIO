import {sha,check,binary,MiB,integer} from '../models/format.js'
import {dataset} from '../datasets/sequences.js'
let db
export const fresh=name=>({id:crypto.randomUUID(),version:1,name,models:[],datasets:[],evidence:[],saves:[],worlds:[],adapters:[],active:'pico1'})
export async function connect(){
 db=await new Promise((resolve,reject)=>{
  const r=indexedDB.open('sonapse.pico.studio',1)
  r.onupgradeneeded=()=>r.result.createObjectStore('projects',{keyPath:'id'})
  r.onerror=()=>reject(r.error);r.onsuccess=()=>resolve(r.result)
 })
}
function transact(write,fn){
 return new Promise((resolve,reject)=>{
  const tx=db.transaction('projects',write?'readwrite':'readonly')
  const request=fn(tx.objectStore('projects'))
  tx.oncomplete=()=>resolve(request.result)
  tx.onabort=()=>reject(tx.error||Error('Local save failed'))
 })
}
export const get=id=>transact(false,s=>s.get(id))
export const all=()=>transact(false,s=>s.getAll())
export async function save(project,limit=24){
 const bytes=new Blob([JSON.stringify(project)]).size
 check(bytes<=limit*MiB,'Project exceeds quota. Export and start a new workspace or increase quota.')
 const snapshot=structuredClone(project)
 const revision=crypto.randomUUID()
 await new Promise((resolve,reject)=>{
  const tx=db.transaction('projects','readwrite')
  const store=tx.objectStore('projects')
  const read=store.get(snapshot.id)
  let conflict=false
  read.onsuccess=()=>{
   if(read.result&&read.result.revision!==snapshot.revision){
    conflict=true;tx.abort();return
   }
   store.put({...snapshot,revision})
  }
  tx.oncomplete=()=>{project.revision=revision;resolve()}
  tx.onabort=()=>reject(conflict?Error('Another tab saved first. Export this tab’s project before reloading.'):tx.error)
 })
 return bytes
}
export async function seal(data){
 const item=JSON.parse(JSON.stringify(data))
 return {...item,seal:await sha(JSON.stringify(item))}
}
export async function verifySeal({seal,...data}){
 check(seal===await sha(JSON.stringify(data)),'Archive digest mismatch')
 return data
}
export async function unpack(raw,validate){
 const p=await verifySeal(JSON.parse(raw))
 check(p.version===1&&typeof p.name==='string'&&p.name.length<=100,'Unsupported project')
 const limits={models:64,datasets:100,evidence:256,saves:128,worlds:16,adapters:128}
 for(const [key,limit] of Object.entries(limits)){
  check(Array.isArray(p[key]),'Missing collection '+key)
  integer(p[key].length,0,limit,key)
 }
 const ids=new Set()
 for(const m of p.models){
  check(typeof m.name==='string'&&m.name.length<=100&&/^[a-f0-9-]{36}$/.test(m.id)&&!ids.has(m.id)&&typeof m.sha==='string'&&/^[a-f0-9]{64}$/.test(m.sha),'Invalid model manifest')
  ids.add(m.id)
  m.meta=await validate(binary(m.data),m.sha)
 }
 for(const [i,d] of p.datasets.entries()){
  const clean=await dataset(d.normalize?d.raw:d.rows,d.name,d.normalize,d.segment)
  check(clean.sha===d.sha,'Dataset checksum mismatch')
  p.datasets[i]=clean
 }
 for(const e of p.evidence){await verifySeal(e);check(typeof e.kind==='string'&&typeof e.modelSha==='string'&&typeof e.id==='string'&&e.result&&e.config,'Bad record')}
 p.id=crypto.randomUUID();p.name=p.name.slice(0,83)+' · restored';p.imported=true
 return p
}
