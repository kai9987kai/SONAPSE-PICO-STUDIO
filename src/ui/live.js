
import {$,value,number,on,icon,button,panel,options,tools,sel,num,toggle,fields,esc,fmt,kib,pct,cell,table,bars,raw,note,notify,download} from './kit.js'
import {base64,binary,check,distribution} from '../models/format.js'
import {modes} from '../memory/planner.js'
import {graph,heat,mapWorld} from '../visualisation/graph.js'

const arrows=['Up','Down','Left','Right']
function topology(s,detail=false){
 const m=s.meta.header.model
 const dimensions=m.kind==='gru'?'GRU-'+s.meta.hidden:m.regions+' regions'
 return panel(icon('Network')+'Network topology',
  `<div class="plot"><canvas id="network" role="img" aria-label="Sampled ${m.kind} architecture and real weights"></canvas><div class="zoom">${button('shrink','','Minus','quiet','Zoom out')}${button('enlarge','','Plus','quiet','Zoom in')}${button('fit','','Focus','quiet','Fit graph')}</div></div>
  <div class="legend" id="legend"></div>`,
  `<span class="badge">${dimensions}</span>${detail?button('png','','Download','quiet','Export graph'):button('inspect','','Expand','quiet','Inspect architecture')}`,'graph'+(detail?' big':''))
}
function connectGraph(s){
 const hint=`<span>${icon('Layers',14)} Sampled weights</span><span>${fmt(s.meta.params)} params</span><span>${s.meta.precision.map(p=>p.toUpperCase().replace('I','INT').replace('F','FP')).join(' · ')}</span><span>${kib(s.meta.bytes)}</span>`
 $('legend').innerHTML=hint
 const network=graph($('network'),s.bytes,s.meta,n=>{
  if(!$('legend'))return
  $('legend').innerHTML=n?`<span>${n.group} ${n.i}</span><span>${n.value===undefined?'Topology only':fmt(n.value)}</span><span>${n.links.length} sampled links</span>`:hint
  if($('links'))$('links').innerHTML=n?table(['Endpoint','Weight'],n.links.sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).map(([a,b])=>[a,fmt(b)])):note('Select a visible node to trace its connections.')
 })
 on('shrink',()=>network.magnify(.8));on('enlarge',()=>network.magnify(1.25));on('fit',()=>network.magnify(0))
 on('inspect',()=>s.go('architecture'))
 on('png',()=>$('network').toBlob(blob=>download('topology.png',blob)))
 return network
}
function logits(s,frame){
 if(!frame)return note('Step the network to read the output logits.')
 const peak=Math.max(...frame.logits.map(Math.abs),1e-7)
 const name=i=>s.navigation?arrows[i]:'Class '+i
 return `<div class="action"><span>Selected action</span><strong>${s.navigation?icon('Arrow'+arrows[frame.action],22):''}${name(frame.action)}</strong></div>
 <div class="scores">${Array.from(frame.logits,(v,i)=>`<div class="score ${i===frame.action?'winner':''}"><div><span>${s.navigation?icon('Arrow'+arrows[i],14):''}${name(i)}</span><b>${v.toFixed(4)}</b></div><div class="track"><div style="left:${50+Math.min(v/peak,0)*50}%;width:${50*Math.abs(v/peak)}%"></div></div></div>`).join('')}</div>`
}
function controls(s){
 $('controls').innerHTML=s.toolbar()
}
export function sources(s){
 return [...(s.episode?[['Reference','Reference · '+s.episode.seed]]:[]),['Generated','Seeded values'],['Manual','Manual vector'],...s.project.datasets.filter(d=>d.cols===s.meta.input).map(d=>[d.sha,d.name])]
}
function memories(s){
 s.stop()
 const saves=s.project.saves.filter(v=>v.sha===s.meta.sha)
 s.dialog('State checkpoints',cell('Model',s.model.name)+cell('Native PST2',s.info.checkpointBytes+' bytes')+tools(button('saveState','Checkpoint','Save','primary'),button('downloadState','Export','Download'),button('importState','Import','Upload'))+'<div class="list">'+saves.map((v,i)=>button('cp'+i,'Restore step '+v.steps+' · '+v.time,'History')).join('')+'</div>'+note('PST2 contains recurrent state and model identity. Local snapshots also remember the stream position. File imports resume at input row zero.'))
 async function restore(data,cp){
  s.state=await s.worker.call('restore',data)
  s.frame=null;s.history=[];s.steps=cp?.steps||0
  if(cp&&sources(s).some(([k])=>k===cp.source)){
   s.source=cp.source
   if(cp.manual)s.manual=cp.manual
  }
  $('dialog').close();s.paint();notify('State restored')
 }
 saves.forEach((cp,i)=>on('cp'+i,()=>restore(binary(cp.data),cp)))
 on('saveState',async()=>{
  check(s.project.saves.length<128,'Checkpoint limit reached. Export this project and start a new one.')
  s.project.saves.unshift({sha:s.meta.sha,time:new Date().toLocaleString(),steps:s.steps,source:s.source,manual:s.manual,data:base64(await s.worker.call('checkpoint'))})
  await s.save();memories(s)
 })
 on('downloadState',async()=>download('state.pst2',await s.worker.call('checkpoint')))
 on('importState',()=>s.upload('.pst2,.bin',async f=>{check(f.size===s.info.checkpointBytes,'Wrong checkpoint size');await restore(new Uint8Array(await f.arrayBuffer()))}))
}
export function live(s){
 controls(s)
 const history=()=>panel(icon('SquareTerminal')+'Inference history','<div id="records"></div>',button('logExport','Export','Download','quiet'))
 const input=panel(icon('SlidersHorizontal')+'Observations',
  fields(sel('source','Input stream',sources(s),s.source),num('batchSize','Batch steps',16,1,256))+
  `<label>Input vector · ${s.meta.input} values<textarea id="vector" rows="3" spellcheck="false"></textarea></label>`+
  '<div id="sliders"></div>'+tools(button('manual','Use manual vector','Check'),button('batch','Run batch','Layers'))+note('Streams cycle from the beginning while retaining state. Reset clears both the cursor and recurrent memory. Batch history records the last output and mean latency.'))
 const graph=topology(s)
 const output=panel(icon('Activity')+'Output logits','<div id="logits"></div><small>Raw scores · argmax selection</small>','<span class="badge" id="outputCount">'+s.info.output+' outputs</span>','outputs')
 const memory=panel(icon('Grid3X3')+'Recurrent state',`<canvas id="heat" role="img" aria-label="Heatmap of recurrent activations"></canvas><div class="scale"><span>−1</span><b></b><span>+1</span><span id="range"></span></div><div class="timeline"><span id="cursor"></span><input id="timeline" type="range" min="0" value="0" max="0" aria-label="History frame"><span id="count"></span></div>`,button('checkpoints','Checkpoints','History','quiet'))
 const runtime=panel(icon('Cpu')+'Runtime',fields(sel('mode','Weights',modes,s.mode),sel('compact','Workspace',['Standard','Compact'],+s.compact))+'<div id="memory"></div>',button('openPlanner','','Expand','quiet','Memory planner'))
 $('view').innerHTML=`<div class="labgrid">${graph}${output}${memory}${runtime}${input}${history()}</div>`
 $('page').querySelector('h1').insertAdjacentHTML('beforeend','<span class="pill" id="playstatus">Paused</span>')
 const net=connectGraph(s)
 let displayed=s.frame,working=false
 function render(frame){
  if(!$('heat'))return
  displayed=frame
  const state=frame?.state||s.state
  net.paint(frame||{state});heat($('heat'),state)
  $('logits').innerHTML=logits(s,frame)
  $('range').textContent=state.length+' units · '+fmt(Math.min(...state))+' to '+fmt(Math.max(...state))
  $('cursor').textContent='Step '+(frame?.step??s.steps)
  $('count').textContent=frame&&frame!==s.frame?'Replay':'Latest'
  $('memory').innerHTML=cell('Last step',frame?(frame.us?fmt(frame.us)+' µs':'Below clock resolution'):'—')+cell('Weight RAM',kib(s.info.weightBytes))+cell('State + scratch',kib(s.info.stateBytes+s.info.scratchBytes))
  $('timeline').max=Math.max(0,s.history.length-1)
  $('timeline').value=Math.max(0,s.history.indexOf(frame))
  $('timeline').disabled=s.history.length<2
 }
 function update(){
  if(!$('records'))return
  render(s.frame)
  $('records').innerHTML=s.history.length?table(['Step','Action','Max logit','µs'],s.history.slice(-12).reverse().map(f=>[f.step,s.navigation?arrows[f.action]:f.action,fmt(f.logits[f.action]),fmt(f.us)])):note('No observations in the current history.')
 }
 s.resize=()=>{net.paint(displayed||{state:s.state});heat($('heat'),displayed?.state||s.state)}
 async function advance(n=1){
  if(working)return
  working=true
  try{
   const rows=s.rows
   const obs=Array.from({length:n},(_,j)=>rows[(s.steps+j)%rows.length])
   const r=await s.worker.call(n===1?'step':'batch',n===1?obs[0]:obs)
   s.steps+=n;s.state=r.state
   s.frame={...r,obs:obs.at(-1),step:s.steps}
   s.history.push(s.frame);if(s.history.length>256)s.history.shift()
   update()
  }finally{working=false}
 }
 async function reset(){
  s.stop();s.state=await s.worker.call('reset');s.frame=null;s.steps=0;s.history=[];update()
 }
 function editVector(){
  const x=s.rows[s.steps%s.rows.length]
  $('vector').value=x.join(', ')
  $('sliders').innerHTML='<details><summary>Feature sliders · first '+Math.min(12,x.length)+'</summary><div class="fields">'+Array.from(x).slice(0,12).map((v,i)=>`<label>Input ${i}<input type="range" id="v${i}" min="-2" max="2" step=".01" value="${v}"></label>`).join('')+'</div></details>'
  for(let i=0;i<Math.min(12,x.length);i++)on('v'+i,()=>{const a=value('vector').split(',');a[i]=value('v'+i);$('vector').value=a.join(', ')},'input')
 }
 const change=async()=>{
  s.stop()
  try{
   s.info=await s.worker.call('switch',{mode:+value('mode'),compact:!!+value('compact')})
   s.mode=s.info.mode;s.compact=s.info.compact;s.refresh();render(displayed)
  }finally{$('mode').value=s.mode;$('compact').value=+s.compact}
 }
 on('mode',change,'change');on('compact',change,'change')
 on('openPlanner',()=>s.go('planner'))
 on('source',async()=>{s.source=value('source');await reset();editVector()},'change')
 on('manual',async()=>{
  const a=value('vector').trim().split(/[\s,]+/).map(Number)
  check(a.length===s.info.input&&a.every(x=>Number.isFinite(Math.fround(x))),'Expected '+s.info.input+' finite values')
  s.stop();s.manual=a;s.source='Manual';$('source').value='Manual';editVector();notify('Manual input active. Step to execute.')
 })
 on('run',()=>s.run(advance));on('step',()=>{s.stop();return advance()});on('reset',reset)
 on('batch',()=>{s.stop();return advance(number('batchSize'))})
 on('checkpoints',()=>memories(s))
 on('timeline',()=>{s.stop();render(s.history[+value('timeline')])},'input')
 on('logExport',()=>download('inference.json',JSON.stringify({sha:s.meta.sha,info:s.info,history:s.history},(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v),'application/json'))
 editVector();update()
}
export async function architecture(s){
 const t=s.meta.header.tensors
 $('controls').innerHTML=tools(button('labLink','Open lab','Activity'))
 $('view').innerHTML=tools('<input type="search" id="filter" placeholder="Filter nodes, e.g. Hidden 16" aria-label="Filter nodes">',toggle('isolate','Isolate selection'))+
 topology(s,true)+`<div class="split">${panel('Tensor distribution',sel('tensor','Tensor',t.map(x=>[x.name,x.name+' · '+x.dtype+' · '+x.shape.join(' × ')]))+'<div id="summary"></div>')}${panel('Connection trace','<div id="links"></div>')}</div>`+
 panel('Model descriptors',table(['Tensor','Shape','Type','Data B','Scale B'],t.map(x=>[x.name,x.shape.join(' × '),x.dtype,x.nbytes,x.scale?.nbytes||0]))+raw(s.meta.header,'PICO v1 header'))
 const net=connectGraph(s)
 $('links').innerHTML=note('Select a node to inspect sampled edges. Drag to pan and scroll to zoom.')+note(s.info.kind==='gru'?'r, z and n denote reset, update and candidate rows. Gate positions show structure. Input, hidden and output intensity use the last frame. Lines sample actual input, recurrent and readout weights.':'Blocks connect source regions to destination regions. The block strength uses up to 512 absolute weights. The two columns show topology, with the current first state of each region overlaid.')
 const histogram=async()=>{
  const d=await s.worker.call('tensor',value('tensor'))
  if($('summary'))$('summary').innerHTML=bars(d.bins)+cell('Range',fmt(d.min)+' to '+fmt(d.max))+cell('Mean',fmt(d.mean))+cell('Exact zeros',pct(d.zeros))+raw(distribution(s.state),'Recurrent activation distribution')
 }
 on('labLink',()=>s.go('lab'));on('tensor',histogram,'change')
 on('isolate',()=>net.isolate($('isolate').checked),'change');on('filter',()=>net.filter(value('filter')),'input')
 s.resize=()=>net.paint(s.frame||{state:s.state})
 s.resize();await histogram()
}
export async function world(s){
 if(!s.navigation){
  const can=s.info.input===55&&s.info.output===4
  $('view').innerHTML=panel('GridWorld adapter',note('GridWorld requires 25 wall cells, 25 food cells, four previous-action flags, one reward bit and Up, Down, Left, Right logits. Select a bundled navigation controller or confirm the task contract of an imported model.')+(can?button('confirm','Confirm matching contract','Check'):button('pico','Load PICO-1','Box','primary')))
  on('confirm',()=>{s.confirmed=true;s.paint()});on('pico',()=>s.load('pico1'));return
 }
 controls(s)
 const o=s.worldConfig||{seed:42,count:1,size:13,food:5,limit:60,noise:0,hazards:0,drift:0,task:'team',motion:'grid'}
 const saved=s.project.worlds.filter(w=>w.sha===s.meta.sha)
 const controllers=PICO.manifest.models.filter(m=>m.navigation&&m.sha!==s.meta.sha)
 const choices=[['','Active model'],...controllers.map(m=>[m.sha,m.name])]
 function rosterFields(){
  $('roster').innerHTML=fields(...Array.from({length:number('count')},(_,i)=>sel('policy'+i,'Agent '+i,choices,$('policy'+i)?.value??o.roster?.[i]??'')))
 }
 const opt=fields(num('seed','Seed',o.seed,0,4294967295),num('count','Agents',o.count,1,128),num('size','Grid width',o.size,7,63),num('food','Food',o.food,1,64),num('limit','Ticks',o.limit,1,512),num('noise','Bit flips',o.noise,0,1,.01),num('hazards','Hazards',o.hazards,0,64),num('drift','Move food every N ticks',o.drift,0,512),sel('task','Goal',[['team','Cooperate'],['race','Compete']],o.task),sel('motion','Motion',[['grid','Grid'],['continuous','Continuous']],o.motion),toggle('stagger','Stagger agents',o.stagger),toggle('communication','Share nearby maps',o.communication))
 $('view').innerHTML=`<div class="worldgrid">${panel('GridWorld','<canvas id="arena" role="img" aria-label="GridWorld map"></canvas><div id="worldStatus"></div>',tools(button('spawn','Add','Plus','quiet'),button('remove','Remove last','Minus','quiet')))}${panel('Environment',opt+'<details><summary>Assign controllers</summary><div id="roster"></div></details>'+tools(button('apply','New episode','RefreshCw','primary'),button('worldSave','Save','Save'))+(saved.length?tools(sel('saved','Saved episodes',saved.map(w=>w.time)),button('worldRestore','Restore','History')):'')+note('Press Run to collect all teal food before time runs out. Gray tiles block motion. Red hazards delay agents. New episode applies settings. Only clean solo grid play matches the training task.'))}</div>`+panel('Agent histories','<div id="agents"></div>')+panel('Playground guide',note('Assign controllers before starting a new episode. Agents with the same model share weights. Added agents use the active model. Try seed 42, then set bit flips to 0.05. Compare routes and collected food. Quantization stores matrices in fewer bits. Change how the runtime reads them in Memory planner.')+tools(button('benchWorld','Measure populations','ChartSpline'),button('planWorld','Compare memory','Cpu')))
 rosterFields()
 on('count',rosterFields,'change')
 function render(){
  const v=s.world
  if(!v||!$('arena'))return
  mapWorld($('arena'),v)
  $('worldStatus').innerHTML=cell(v.done?(v.success?'Collected all food':'Episode ended'):'Tick '+v.t+' / '+v.limit,v.food.length+' remaining · '+v.calls+' inferences')
  $('agents').innerHTML=table(['Agent','Controller','Position','Food','Last 24 actions'],v.agents.map(a=>[a.id+(a.active?'':' · removed'),controllers.find(m=>m.sha===s.worldConfig?.roster?.[a.id])?.name||s.model.name,fmt(a.x)+', '+fmt(a.y),a.collected,a.actions.slice(-24).map(x=>'↑↓←→'[x]).join(' ')]))
 }
 async function command(type,arg){s.world=await s.worker.call(type,arg);render();return s.world.done}
 async function startWorld(type,data){
  const roster=data.roster||[]
  check(Array.isArray(roster)&&roster.length<=128&&roster.every(id=>choices.some(([key])=>key===id)),'Unrecognized controller')
  const assets=controllers.filter(m=>roster.includes(m.sha)).map(m=>({sha:m.sha,bytes:binary(PICO.models[m.id])}))
  const v=await s.worker.call(type,{data,assets,roster})
  s.worldConfig={...(data.options||data),roster};s.world=v;render()
 }
 async function reset(){
  s.stop();rosterFields()
  const next=Object.fromEntries(['seed','count','size','food','limit','noise','hazards','drift'].map(k=>[k,number(k)]))
  Object.assign(next,{task:value('task'),motion:value('motion'),stagger:$('stagger').checked,communication:$('communication').checked})
  next.roster=Array.from({length:next.count},(_,i)=>value('policy'+i))
  await startWorld('newWorld',next)
 }
 on('reset',reset);on('apply',reset);on('run',()=>s.run(()=>command('tick')));on('step',()=>{s.stop();return command('tick')})
 on('spawn',()=>command('spawn'));on('remove',()=>command('remove',s.world.agents.findLast(a=>a.active)?.id))
 on('worldSave',async()=>{
  s.stop();check(s.project.worlds.length<16,'Maximum 16 saved worlds per project')
  s.project.worlds.unshift({time:new Date().toLocaleString(),sha:s.meta.sha,state:await s.worker.call('saveWorld')})
  await s.save();s.paint();notify('World and sessions saved')
 })
 on('worldRestore',async()=>{
  s.stop();const data=saved[+value('saved')].state
  await startWorld('restoreWorld',data);s.paint()
 })
 on('benchWorld',()=>s.go('benchmark'));on('planWorld',()=>s.go('planner'))
 s.resize=render
 if(!s.world)await reset()
 else render()
}