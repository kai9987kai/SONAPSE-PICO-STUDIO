import {reader} from '../models/format.js'
const tau=2*Math.PI
const colors=['#45d8ca','#a78bfa','#f9b55e','#71adff','#ef87b8']
export function surface(canvas){
 const d=Math.min(2,devicePixelRatio),w=canvas.clientWidth,h=canvas.clientHeight
 if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){canvas.width=Math.round(w*d);canvas.height=Math.round(h*d)}
 const g=canvas.getContext('2d')
 g.setTransform(d,0,0,d,0,0);g.clearRect(0,0,w,h)
 return {g,w,h}
}
export function graph(canvas,bytes,meta,select){
 let nodes=[],zoom=1,dx=0,dy=0,drag,selected,frame,filter='',isolated=false
 const {model:m,tensors}=meta.header
 const matrices=Object.fromEntries(tensors.map(t=>[t.name,reader(bytes,meta,t.name)]))
 const isGRU=m.kind==='gru'
 function paint(data){
  if(data)frame=data
  const {g,w,h}=surface(canvas)
  if(!w||!h)return
  nodes=[]
  const light=document.documentElement.dataset.theme==='light'
  const palette=light?['#038880','#7450d1','#bb6504','#2872c3','#bf4575']:colors
  const col=i=>palette[i%5]
  g.translate(w/2+dx,h/2+dy);g.scale(zoom,zoom);g.translate(-w/2,-h/2)
  function label(x,y,name,ink,size=11){
   g.fillStyle=ink;g.textAlign='center';g.font='500 '+size+'px Mono,monospace';g.fillText(name,x,y)
  }
  const H=meta.hidden,narrow=w<510,top=45,span=h-92
  const xs=[.105,.365,.65,.89].map(x=>w*x)
  function column(idx,group,amount,count,color,height,values,offset=0){
   const a=[]
   const n=Math.min(amount,count)
   for(let k=0;k<n;k++){
    const i=Math.floor(k*amount/n)+offset
    const node={x:xs[idx],y:top+span*(.5+height*((k+.5)/n-.5)),group,i,color:col(color),value:values?.[i],links:[]}
    nodes.push(node);a.push(node)
   }
   return a
  }
  function link(a,b,value,ink,curve=0,concept=false){
   if(value===0)return
   const id=t=>t.group+' '+t.i
   a.links.push([id(b),value]);b.links.push([id(a),value])
   const focus=selected&&(id(a)===selected||id(b)===selected)
   if((isolated&&selected&&!focus)||(filter&&![a,b].some(t=>id(t).toLowerCase().includes(filter))))return
   g.beginPath();g.moveTo(a.x,a.y)
   const gap=(b.x-a.x)*.55
   g.bezierCurveTo(a.x+gap,a.y+curve,b.x-gap,b.y+curve,b.x,b.y)
   g.strokeStyle=ink;g.globalAlpha=focus?.97:selected?.075:concept?.22:Math.min(.68,.10+Math.abs(value)*.42)
   g.lineWidth=focus?1.9:concept?.9:Math.min(1.65,.65+Math.abs(value)*.7)
   g.stroke();g.globalAlpha=1
  }
  const a=column(0,'Input',meta.input,14,0,.9,frame?.obs)
  const d=column(3,'Output',meta.output,10,2,.65,frame?.logits)
  let captions
  if(isGRU){
   const b=column(1,'Gate',3*H,Math.min(H,6)*3,3,1)
   const c=column(2,'Hidden',H,16,1,.94,frame?.state)
   const blend=(a,b)=>{const ink=g.createLinearGradient(a.x,0,b.x,0);ink.addColorStop(0,a.color);ink.addColorStop(1,b.color);return ink}
   for(const u of a)for(const v of b)link(u,v,matrices.w_ih.value(v.i*meta.input+u.i),blend(u,v))
   for(const u of b)for(const v of c)link(v,u,matrices.w_hh.value(u.i*H+v.i),blend(u,v))
   for(const u of c)for(const v of d)link(u,v,matrices.head_w.value(v.i*H+u.i),blend(u,v))
   for(let i=0;i<3;i++){
    const y=top+span*(i+.5)/3
    if(!narrow)label(xs[1]-21,y+3,['r','z','n'][i],col(3),12)
   }
   // Dashed return indicates recurrent data flow, not a measured activation.
   g.setLineDash([4,5]);g.lineWidth=1.2;g.strokeStyle=col(1);g.globalAlpha=.72
   const u=c[0],v=b[0]
   g.beginPath();g.moveTo(u.x,u.y);g.bezierCurveTo(u.x,top-14,v.x,top-14,v.x,v.y);g.stroke();g.setLineDash([])
   g.beginPath();g.moveTo(v.x-2,v.y-11);g.lineTo(v.x,v.y-5);g.lineTo(v.x+6,v.y-9);g.stroke();g.globalAlpha=1
   captions=['Input','GRU gates','Hidden','Output']
  }else{
   const regions=Math.min(20,m.regions)
   const b=column(1,'Region',m.regions,regions,3,.92)
   const c=column(2,'Next',m.regions,regions,1,.92)
   for(const r of [...b,...c])r.value=frame?.state?.[r.i*m.region_size]
   for(const u of a)for(const v of c)link(u,v,matrices.w_in.value(v.i*m.region_size*meta.input+u.i),col(0))
   m.edges.forEach(([dst,src],k)=>{
    const l=b.find(u=>u.i===src),r=c.find(u=>u.i===dst)
    if(!l||!r)return
    const block=matrices['blk'+k]
    let sum=0
    const count=Math.min(512,block.cols*block.rows)
    for(let i=0;i<count;i++)sum+=Math.abs(block.value(i))
    link(l,r,sum/count,col(1))
   })
   for(const v of d)if(c.at(-1).i===m.regions-1)link(c.at(-1),v,matrices.head_w.value(v.i*m.region_size),col(2))
   captions=['Input','Regions','Next','Output']
  }
  const dims=[meta.input,isGRU?'3 × '+H:m.regions,isGRU?H:m.regions,meta.output]
  for(let i=0;i<4;i++){
   label(xs[i],22,captions[i],light?'#43546a':'#c5cfdd',narrow?9:11)
   label(xs[i],h-20,String(dims[i]),col([0,3,1,2][i]),11)
  }
  for(const n of nodes){
   const match=n.group+' '+n.i===selected
   const r=match?7:n.group==='Output'?6:n.group==='Region'||n.group==='Next'?8:3.55
   const power=n.value===undefined?.45:Math.min(1,Math.abs(n.value))
   g.globalAlpha=filter&&!(n.group+' '+n.i).toLowerCase().includes(filter)?.18:1
   g.beginPath();g.arc(n.x,n.y,r,0,tau)
   g.fillStyle=light?'#fff':'#101621';g.fill()
   g.strokeStyle=match?'#fff':n.color;g.shadowColor=n.color;g.shadowBlur=light?0:2+power*9;g.lineWidth=1.4;g.stroke()
   g.fillStyle=n.color;g.globalAlpha*=.18+.82*power;g.fill();g.globalAlpha=1;g.shadowBlur=0
   if(n.group==='Output'&&!narrow)label(n.x+21,n.y+3,String(n.i),n.color)
   if(match)select(n)
  }
 }
 function locate(e){
  const r=canvas.getBoundingClientRect()
  const x=(e.clientX-r.left-r.width/2-dx)/zoom+r.width/2,y=(e.clientY-r.top-r.height/2-dy)/zoom+r.height/2
  return nodes.find(n=>Math.hypot(n.x-x,n.y-y)<10/zoom)
 }
 canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,dx,dy}}
 canvas.onpointermove=e=>{
  if(drag){dx=drag.dx+e.clientX-drag.x;dy=drag.dy+e.clientY-drag.y;paint();return}
  const n=locate(e)
  canvas.title=n?n.group+' '+n.i+(n.value===undefined?' · topology':' · '+n.value.toFixed(5)):'Drag to pan · scroll to zoom'
 }
 canvas.onpointercancel=()=>drag=null
 canvas.onpointerup=e=>{
  if(drag&&Math.hypot(drag.x-e.clientX,drag.y-e.clientY)<4){
   const n=locate(e);selected=n?n.group+' '+n.i:null
   select(n);paint()
  }
  drag=null
 }
 function magnify(f){if(!f){zoom=1;dx=dy=0}else zoom=Math.min(5,Math.max(.5,zoom*f));paint()}
 canvas.onwheel=e=>{e.preventDefault();magnify(e.deltaY<0?1.1:1/1.1)}
 return {paint,magnify,filter:s=>{filter=s.toLowerCase();paint()},isolate:b=>{isolated=b;paint()}}
}
export function heat(canvas,state){
 const {g,w,h}=surface(canvas)
 const cols=Math.min(state.length,Math.max(8,Math.ceil(Math.sqrt(state.length*w/h))))
 const rows=Math.ceil(state.length/cols),cw=w/cols,ch=h/rows
 state.forEach((x,i)=>{
  g.fillStyle=x<0?'#9682fa':'#39d6bb';g.globalAlpha=.09+.91*Math.min(1,Math.abs(x))
  g.beginPath();g.roundRect(i%cols*cw,Math.floor(i/cols)*ch,Math.max(.7,cw-2),Math.max(.7,ch-2),Math.min(2,cw/5));g.fill()
 })
 g.globalAlpha=1
 canvas.onpointermove=e=>{const i=Math.floor(e.offsetX/cw)+cols*Math.floor(e.offsetY/ch);canvas.title=state[i]===undefined?'':'h['+i+'] = '+state[i].toFixed(6)}
}
export function mapWorld(canvas,v){
 const {g,w,h}=surface(canvas),s=Math.min(w,h)/v.size
 g.translate((w-s*v.size)/2,(h-s*v.size)/2)
 const rect=(i,c)=>{g.fillStyle=c;g.beginPath();g.roundRect(i%v.size*s+1,Math.floor(i/v.size)*s+1,s-2,s-2,Math.min(4,s/6));g.fill()}
 const dot=(x,y,r,ink)=>{g.beginPath();g.fillStyle=ink;g.arc((x+.5)*s,(y+.5)*s,s*r,0,tau);g.fill()}
 v.walls.forEach((a,i)=>rect(i,a?'#3a465d':'#172131'))
 v.hazards.forEach(i=>rect(i,'#9c4357'))
 v.food.forEach(i=>dot(i%v.size,Math.floor(i/v.size),.21,colors[0]))
 for(const a of v.agents.filter(a=>a.active)){
  const ink=colors[(a.id+2)%5]
  g.globalAlpha=.25
  for(const i of a.trail.slice(-20))dot(i%v.size,Math.floor(i/v.size),.12,ink)
  g.globalAlpha=1;dot(a.x,a.y,.37,ink)
  g.fillStyle='#172131';g.font='bold '+Math.max(8,s*.39)+'px Mono';g.textAlign='center';g.fillText(a.id,(a.x+.5)*s,(a.y+.64)*s)
 }
}
