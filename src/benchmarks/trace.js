import {check,integer} from '../models/format.js'
export function trace(bytes,meta){
 const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength)
 let p=4
 const u=()=>{p+=4;return v.getUint32(p-4,true)}
 check(v.getUint32(0)===0x50545243,'Bad PTRC magic')
 const n=integer(u(),1,10000,'Episodes'), input=u(),output=u()
 check(input===meta.input&&output===meta.output,'PTRC dimensions mismatch')
 const vector=k=>{
   const a=new Float32Array(k)
   for(let i=0;i<k;i++){a[i]=v.getFloat32(p,true);p+=4;check(Number.isFinite(a[i]),'Non-finite PTRC value')}
   return a
 }
 const episodes=[]
 for(let i=0;i<n;i++){
  const seed=u(),count=integer(u(),1,100000),success=integer(u(),0,1)
  check((input+output+1)*count*4<=bytes.length-p,'Truncated trace')
  const steps=Array.from({length:count},()=>({obs:vector(input),logits:vector(output),action:integer(u(),0,output-1)}))
  episodes.push({seed,success,steps})
 }
 check(p===bytes.length,'Trailing trace data')
 return episodes
}
export function verify(engine,episodes){
 let steps=0,mismatches=0,maxError=0,sum=0,first=null
 for(const ep of episodes){
  engine.reset()
  for(const s of ep.steps){
   const {action,logits}=engine.step(s.obs)
   let err=0
   for(let i=0;i<logits.length;i++){const d=Math.abs(logits[i]-s.logits[i]);err=Math.max(err,d);sum+=d}
   if(action!==s.action)mismatches++
   if(!first&&(err>1e-5||action!==s.action))first={seed:ep.seed,step:steps,error:err,action,expected:s.action}
   maxError=Math.max(maxError,err);steps++
  }
 }
 return {steps,mismatches,maxError,meanError:sum/(steps*engine.info.output),pass:mismatches===0&&maxError<=1e-5,first}
}
