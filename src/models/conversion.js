import {reader,replace,check,sha} from './format.js'
import {open} from '../runtime/engine.js'
import {delta} from '../benchmarks/measure.js'
// Round to a positive float16 scale before assigning codes.
function scale16(max){
 if(max===0)return 1
 check(max<=65504,'Outside scale range')
 if(max<2**-14)return Math.max(1,Math.round(max*2**24))
 const exp=Math.floor(Math.log2(max))
 return ((exp+15)<<10)+Math.round((max/2**exp-1)*1024)
}
import {half} from './format.js'
export async function convert(wasm,bytes,meta,obs,o){
 const {bits,threshold}=o
 check([4,8].includes(bits)&&threshold>=0&&threshold<=100,'Invalid compression settings')
 const updates={}
 let zeros=0,weights=0
 for(const t of meta.header.tensors){
  if(t.shape[0]===1)continue
  const {rows,cols,value}=reader(bytes,meta,t.name)
  const data=new Uint8Array(Math.ceil(rows*cols*bits/8)),scales=new Uint16Array(rows)
  const maxCode=2**(bits-1)-1
  for(let r=0;r<rows;r++){
   let peak=0
   for(let j=0;j<cols;j++)peak=Math.max(peak,Math.abs(value(r*cols+j)))
   scales[r]=scale16(peak/maxCode)
   for(let j=0;j<cols;j++){
    const k=r*cols+j,v=value(k)
    const q=Math.abs(v)<threshold?0:Math.max(-maxCode,Math.min(maxCode,Math.round(v/half(scales[r]))))
    if(!q)zeros++
    weights++
    if(bits===8)data[k]=q
    else data[k>>1]|=(q&15)<<(4*(k&1))
   }
  }
  updates[t.name]={dtype:'i'+bits,data,scale:new Uint8Array(scales.buffer)}
 }
 const variant=await replace(bytes,meta,updates)
 const a=await open(wasm,bytes,o),b=await open(wasm,variant,o)
 const series=obs.map(x=>{
  const orig=a.step(x),alt=b.step(x)
  return {baseline:orig.action,modified:alt.action,logit:delta(orig.logits,alt.logits),state:delta(a.state(),b.state())}
 })
 return {variant,result:{series,bytes:variant.length,original:bytes.length,variantSha:await sha(variant),sparsity:zeros/weights,mismatches:series.filter(r=>r.baseline!==r.modified).length,maxLogit:Math.max(...series.map(r=>r.logit))}}
}
