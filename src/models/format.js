export const MiB = 1048576
export function check(condition,message){if(!condition)throw Error(message)}
export function integer(x,min,max,label='Value'){check(Number.isSafeInteger(x)&&x>=min&&x<=max,label+' must be an integer in '+min+'–'+max);return x}
export const hex=bytes=>Array.from(bytes,x=>x.toString(16).padStart(2,'0')).join('')
export async function sha(data){
 const bytes=typeof data==='string'?new TextEncoder().encode(data):data
 return hex(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)))
}
export function base64(b){let s='';for(let i=0;i<b.length;i+=16384)s+=String.fromCharCode(...b.subarray(i,i+16384));return btoa(s)}
export function binary(str){check(typeof str==='string'&&str.length<=12*MiB,'Invalid binary field');const s=atob(str), b=new Uint8Array(s.length);for(let i=0;i<b.length;i++)b[i]=s.charCodeAt(i);return b}
export function half(v){
 const e=(v>>10)&31, m=v&1023
 return (v>>15?-1:1)*(e===31?NaN:e===0?m*2**-24:(1+m/1024)*2**(e-15))
}
export async function inspect(bytes,expected){
 check(bytes instanceof Uint8Array && bytes.length>=44 && bytes.length<=8*MiB,'Expected a .pico file between 44 bytes and 8 MiB')
 const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.length)
 check(v.getUint32(0)===0x5049434f && v.getUint16(4,true)===1 && !v.getUint16(6,true),'Only PICO v1 (flags 0) is supported')
 const size=integer(v.getUint32(8,true),2,65536,'Header size'), base=Math.ceil((12+size)/8)*8
 check(base<=bytes.length-32,'Truncated header')
 check(await sha(bytes.subarray(0,-32))===hex(bytes.subarray(-32)),'PICO checksum mismatch')
 const digest=await sha(bytes)
 check(!expected || digest===expected,'Whole-file SHA-256 mismatch')
 const header=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(12,12+size)))
 const {tensors,model:m}=header
 check(Array.isArray(tensors)&&tensors.length<=512&&['gru','connectome'].includes(m?.kind),'Invalid architecture or tensor count')
 const names=new Set(), ranges=[]
 let params=0
 function range(r,n){
  check(r?.nbytes===n&&Number.isSafeInteger(r.offset)&&r.offset>=0&&r.offset+n<=bytes.length-32-base,'Tensor out of bounds')
  check(ranges.every(([a,b])=>r.offset+n<=a||r.offset>=b),'Overlapping tensor storage')
  ranges.push([r.offset,r.offset+n])
 }
 for (const t of tensors){
  check(typeof t.name==='string'&&/^[A-Za-z_0-9]{1,31}$/.test(t.name)&&!names.has(t.name),'Invalid or duplicate tensor name')
  names.add(t.name)
  check(Array.isArray(t.shape)&&t.shape.length===2&&['f16','f32','i8','i4'].includes(t.dtype),'Invalid tensor descriptor')
  const [r,c]=t.shape.map(x=>integer(x,1,65536,'Dimension')), n=r*c
  params+=n
  check(params<=4*MiB,'Studio supports up to 4,194,304 parameters')
  range(t,Math.ceil(n*({f32:4,f16:2,i8:1,i4:.5})[t.dtype]))
  if(t.dtype[0]==='i')range(t.scale,r*2)
  else check(!t.scale,'Unexpected scale')
  for(const block of [t,t.scale]){
    if(!block)continue
    const dtype=block===t?t.dtype:'f16'
    if(dtype[0]==='f')for(let p=base+block.offset;p<base+block.offset+block.nbytes;p+=dtype==='f16'?2:4)
      check(dtype==='f16'?(v.getUint16(p,true)&0x7c00)!==0x7c00:Number.isFinite(v.getFloat32(p,true)),'Non-finite tensor data')
  }
 }
 const input=integer(m.in_dim,1,4096,'Input size'),output=integer(tensors.find(t=>t.name==='head_w')?.shape[0],1,1024,'Output size')
 const hidden=integer(m.kind==='gru'?m.hidden:m.regions*m.region_size,1,8192,'Recurrent width')
 if(m.kind==='connectome'){
  integer(m.regions,1,8192);integer(m.region_size,1,8192)
  check(Array.isArray(m.edges)&&m.edges.every(e=>Array.isArray(e)&&e.length===2&&e.every(i=>Number.isInteger(i)&&i>=0&&i<m.regions)),'Invalid connectome edges')
 }
 return {sha:digest,header,base,input,output,hidden,params,bytes:bytes.length,precision:[...new Set(tensors.map(t=>t.dtype))]}
}
export function reader(bytes,meta,name){
 const t=meta.header.tensors.find(t=>t.name===name)
 check(t,'Missing tensor '+name)
 const v=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),p=meta.base+t.offset
 const [rows,cols]=t.shape
 function value(i){
  integer(i,0,rows*cols-1,'Weight index')
  if(t.dtype==='f32')return v.getFloat32(p+4*i,true)
  if(t.dtype==='f16')return half(v.getUint16(p+2*i,true))
  const q=t.dtype==='i8'?v.getInt8(p+i):(((bytes[p+(i>>1)]>>(4*(i&1)))&15)^8)-8
  return q*half(v.getUint16(meta.base+t.scale.offset+2*Math.floor(i/cols),true))
 }
 return {t,rows,cols,value}
}
export function distribution(values){
 let min=Infinity,max=-Infinity,sum=0,zeros=0
 for(const x of values){min=Math.min(min,x);max=Math.max(max,x);sum+=x;if(!x)zeros++}
 const bins=Array(32).fill(0)
 for(const x of values)bins[Math.min(31,Math.floor(32*(x-min)/(max-min||1)))]++
 return {min,max,mean:sum/values.length,zeros:zeros/values.length,bins}
}
// Build an independent variant, retaining untouched packed tensors byte-for-byte.
export async function replace(bytes,meta,updates){
 const header=structuredClone(meta.header), parts=[]
 let offset=0
 function add(chunk){
  const part={offset,nbytes:chunk.length}
  parts.push(chunk);offset+=chunk.length;return part
 }
 for(const t of header.tensors){
  if(Object.hasOwn(updates,t.name)){
   const {data,dtype,scale}=updates[t.name]
   delete t.scale
   if(scale)t.scale=add(scale)
   Object.assign(t,add(data),{dtype})
  }else{
   const slice=a=>bytes.subarray(meta.base+a.offset,meta.base+a.offset+a.nbytes)
   if(t.scale)t.scale=add(slice(t.scale))
   Object.assign(t,add(slice(t)))
  }
 }
 const json=new TextEncoder().encode(JSON.stringify(header)), base=Math.ceil((12+json.length)/8)*8
 check(base+offset+32<=8*MiB,'Derived model exceeds 8 MiB')
 const out=new Uint8Array(base+offset+32)
 out.set([80,73,67,79,1]);new DataView(out.buffer).setUint32(8,json.length,true);out.set(json,12)
 let p=base
 for(const part of parts){out.set(part,p);p+=part.length}
 out.set(new Uint8Array(await crypto.subtle.digest('SHA-256',out.subarray(0,p))),p)
 await inspect(out)
 return out
}
export const floats=a=>({dtype:'f32',data:new Uint8Array(Float32Array.from(a).buffer)})
