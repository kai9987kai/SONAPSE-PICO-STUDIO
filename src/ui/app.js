import {$,icon,button,esc,options,notify,safe,on,download,value,tools,panel,cell,kib,note,number,num} from './kit.js'
import {client} from '../inference/client.js'
import {binary,base64,check,MiB} from '../models/format.js'
import {trace} from '../benchmarks/trace.js'
import {generated} from '../datasets/sequences.js'
import {modes} from '../memory/planner.js'
import * as db from '../storage/projects.js'
import {live,architecture,world} from './live.js'
import {library,datasets,deploy} from './library.js'
import {evidence} from './archive.js'
import {research} from './research.js'
const pages={
 lab:['Inference lab','Activity',live],architecture:['Architecture','Network',architecture],world:['Agent world','Compass',world],models:['Model library','Boxes',library],data:['Datasets','Database',datasets],
 benchmark:['Benchmarks','ChartNoAxesCombined',research],planner:['Memory planner','Cpu',research],intervene:['Interventions','Microscope',research],training:['Training','GraduationCap',research],plastic:['Plasticity','FlaskConical',research],
 evidence:['Evidence','Archive',evidence],deploy:['Deployment','PackageOpen',deploy],settings:['Settings','Settings',settings]
}
const sections=[['Workspace','lab','architecture','world','models','data'],['Research','benchmark','planner','intervene','training','plastic'],['Project','evidence','deploy']]
const s={page:'lab',tabs:['lab'],worker:client(),backend:localStorage.backend==='baseline'||!WebAssembly.validate(binary(PICO.simd))?'baseline':'simd',models:()=>[...PICO.manifest.models,...s.project.models],history:[],speed:5,mode:2,compact:true,get rows(){return s.source==='Manual'?[s.manual]:s.source==='Generated'?s.generated:s.source==='Reference'?s.episode.steps.map(x=>Array.from(x.obs)):s.project.datasets.find(d=>d.sha===s.source)?.rows||[]},get navigation(){return Boolean(PICO.manifest.models.find(m=>m.sha===s.model.sha)?.navigation||s.confirmed)},go,paint,save,load,addModel,importFile,stop,run,dialog,toolbar,upload,refresh,resize:null,quota:+localStorage.quota||24}
export {s}
let generation=0,ro,tick,busy=false,persistent=false
function stop(){
 clearTimeout(tick);s.playing=false
 if($('run'))$('run').innerHTML=icon('Play')+'Run'
 if($('playstatus'))$('playstatus').textContent='Paused'
}
async function run(fn){
 if(s.playing){stop();return}
 s.playing=true
 $('run').innerHTML=icon('Pause')+'Pause'
 if($('playstatus'))$('playstatus').textContent='Running'
 const page=s.page
 async function loop(){
  if(!s.playing||s.page!==page)return
  try{
   const done=await fn()
   if(done){stop();return}
   if(s.playing&&s.page===page)tick=setTimeout(loop,1000/s.speed)
  }catch(e){stop();notify(e.message,true)}
 }
 await loop()
}
function toolbar(){return tools(`<select id="speed" aria-label="Update speed">${options([1,2,5,10,20,30].map(n=>[n,n+' Hz']),s.speed)}</select>`,button('reset','','RotateCcw','','Reset'),button('step','Step','StepForward'),button('run','Run','Play','primary'))}
function dialog(title,html){
 const d=$('dialog')
 d.innerHTML=`<header><h2>${esc(title)}</h2>${button('close','','X','quiet','Close')}</header><div class="body">${html}</div>`
 on('close',()=>d.close());if(!d.open)d.showModal()
}
function go(page){
 if(!Object.hasOwn(pages,page)||s.job)return
 stop();s.page=page;document.body.classList.remove('drawer')
 s.tabs=s.tabs.filter(k=>k!==page);s.tabs.push(page);if(s.tabs.length>5)s.tabs.shift()
 paint()
}
function refresh(){
 $('projectName').textContent=s.project.name
 $('active').innerHTML=options(s.models().map(m=>[m.id,m.name]),s.model.id)
 $('status').innerHTML=`<span><i></i>${persistent?'Local workspace':'Memory only'}</span><span>${icon('Cpu',14)} C99 v1.9.0 · WASM ${s.info.backend.toUpperCase()}</span><span>${modes[s.info.mode]} / ${s.info.compact?'Compact':'Standard'}</span><span class="push">${icon('ShieldCheck',14)} SHA-256 ${s.meta.sha.slice(0,10)}</span><span>${kib(s.info.linearBytes)} linear</span>`
 $('storage').textContent=persistent?kib(s.usage||0)+' / '+s.quota+' MiB':'Session only'
 $('used').style.width=Math.min(100,100*(s.usage||0)/(s.quota*MiB))+'%'
}
async function save(){
 if(persistent)s.usage=await db.save(s.project,s.quota)
 if($('status')&&s.info)refresh()
}
async function addModel(bytes,name,parent,recipe){
 check(s.project.models.length<64,'Project model limit reached')
 const test=client()
 try{
  const {meta}=await test.init(bytes,null,s.backend,{mode:3,compact:true})
  const model={name:String(name).slice(0,88),sha:meta.sha,id:crypto.randomUUID(),data:base64(bytes),parent,recipe,added:new Date().toISOString(),note:parent?'Derived model':'Local import',meta}
  s.project.models.push(model)
  try{await save()}catch(e){s.project.models.pop();throw e}
  return model
 }finally{test.close()}
}
async function load(id,restore=false){
 stop()
 const model=s.models().find(m=>m.id===id)||s.models()[0]
 check(!s.job&&!busy,'Wait for the active operation')
 busy=true
 try{
  const bytes=binary(model.data||PICO.models[model.id]),known=PICO.manifest.models.find(m=>m.sha===model.sha)
  const res=await s.worker.init(bytes,model.sha,s.backend,{mode:s.mode,compact:s.compact})
  const ep=known&&trace(binary(PICO.traces[known.trace]),res.meta)[0]
  Object.assign(s,res,{bytes,model,episode:ep,known,generated:generated(res.meta.input,64,42),source:ep?'Reference':'Generated',manual:Array(res.meta.input).fill(0),frame:null,history:[],steps:0,world:null,confirmed:false,plans:null,selectedReceipt:null})
  s.project.active=model.id
  if(restore&&s.project.current?.sha===model.sha){
   try{
    const {source,steps,data,manual}=s.project.current
    s.state=await s.worker.call('restore',binary(data))
    if(Number.isSafeInteger(steps)&&steps>=0)s.steps=steps
    if(Array.isArray(manual)&&manual.length===s.meta.input&&manual.every(Number.isFinite))s.manual=manual
    if(['Generated','Manual'].includes(source)||source==='Reference'&&ep||s.project.datasets.some(d=>d.sha===source&&d.cols===s.meta.input))s.source=source
   }catch{notify('Saved state failed validation. Started from zero.',true)}
  }else{
   const obs=s.rows[0],out=await s.worker.call('step',obs)
   s.state=out.state;s.frame={...out,obs,step:1};s.steps=1;s.history.push(s.frame)
   s.project.current=null
  }
  if(!restore||!s.project.revision)await save()
  else s.usage=new Blob([JSON.stringify(s.project)]).size
  paint()
 }finally{busy=false}
}
async function switchProject(project){
 const previous=s.project
 s.project=project
 try{await load(project.active,true);localStorage.project=project.id;go('lab')}catch(e){s.project=previous;throw e}
}
async function projects(){
 const list=persistent?await db.all():[s.project]
 dialog('Project explorer',`<div class="list">${list.map((p,i)=>`<button id="proj${i}">${icon('FolderOpen')}${esc(p.name)} <small>${p.evidence.length} records</small></button>`).join('')}</div><label>Project name<input id="newname" maxlength="70" value="New experiment"></label>`+tools(button('new','Create','Plus','primary'),button('backup','Export project','Download'),button('importProject','Restore','Upload'))+note('Export includes the current recurrent state, imported models, recorded data, saved worlds and all research records. Bundled models are referenced by this build. Restore always creates a separate project.'))
 list.forEach((p,i)=>on('proj'+i,async()=>{$('dialog').close();if(s.project.id!==p.id)await switchProject(p)}))
 on('new',async()=>{check(persistent,'Export before leaving a memory-only workspace');check(value('newname').trim(),'Enter a name');$('dialog').close();await switchProject(db.fresh(value('newname').trim()))})
 on('backup',async()=>{await current(false);download('pico-project.json',JSON.stringify(await db.seal(s.project)),'application/json')})
 on('importProject',()=>upload('.json',async file=>{
  check(file.size<65*MiB,'Maximum archive size is 64 MiB')
  const test=client()
  try{
   const project=await db.unpack(await file.text(),async(b,d)=>(await test.init(b,d,s.backend,{mode:3})).meta)
   check(persistent,'Local storage required to keep both projects')
   await db.save(project,s.quota)
   $('dialog').close();await switchProject(project);notify('Restored in a separate project')
  }finally{test.close()}
 }))
}
async function current(persist=true){
 stop();s.project.current={sha:s.meta.sha,steps:s.steps,source:s.source,manual:s.manual,data:base64(await s.worker.call('checkpoint'))}
 if(persist)await save()
}
function upload(accept,fn,folder=false){
 const i=document.createElement('input');i.type='file';i.accept=accept;i.webkitdirectory=folder
 i.onchange=safe(async()=>{if(i.files.length)await fn(folder?[...i.files]:i.files[0])})
 i.click()
}
async function importFile(file){
 check(file.size<=8*MiB,'8 MiB model limit')
 const item=await addModel(new Uint8Array(await file.arrayBuffer()),file.name)
 await load(item.id);notify('Validated and imported '+item.name)
}
function palette(){
 dialog('Commands','<input id="query" type="search" placeholder="Find a workspace…" aria-label="Search workspaces"><div class="list" id="actions"></div>')
 function update(){
  const items=Object.entries(pages).filter(([,p])=>p[0].toLowerCase().includes(value('query').toLowerCase()))
  $('actions').innerHTML=items.map(([k,[n,i]])=>button('cmd'+k,n,i,'quiet')).join('')
  for(const [k] of items)on('cmd'+k,()=>{$('dialog').close();go(k)})
 }
 update();on('query',update,'input');on('query',e=>{if(e.key==='Enter')$('actions').firstElementChild?.click()},'keydown');$('query').focus()
}
function settings(){
 $('view').innerHTML=panel('Runtime preferences',tools(button('theme2','Toggle theme','Sun'),button('backend','Use '+(s.backend==='simd'?'baseline':'SIMD'),'Cpu'),button('clear','Clear offline cache','Trash2'))+note('Changing builds reloads the model with the current state. Browser sessions run in a dedicated worker. The native worker count in Memory planner is a deployment estimate.')+num('quota','Project quota · MiB',s.quota,1,64)+button('quotaSave','Update quota','Save'))+
 panel('Build & shortcuts',cell('Studio build',PICO.revision.slice(0,14))+cell('C99 runtime',PICO.pin.commit.slice(0,14))+cell('Command search','Ctrl / ⌘ K')+cell('Run or pause','Space')+cell('Step','S')+cell('Fullscreen','F')+cell('Sidebar','Ctrl / ⌘ B')+note('All model and sensory data stay on this device. No telemetry or automatic model downloads. Session state is captured on explicit save or project export.')+'<details><summary>Third-party notices</summary><pre>'+esc(PICO.notices)+'</pre></details>')
 on('theme2',theme)
 on('backend',async()=>{
  const backend=s.backend==='simd'?'baseline':'simd'
  check(WebAssembly.validate(binary(PICO[backend])),'This browser does not support the selected build')
  const r=await s.worker.init(s.bytes,s.meta.sha,backend,{mode:s.mode,compact:s.compact},await s.worker.call('checkpoint'))
  Object.assign(s,r,{backend,world:null,plans:null});localStorage.backend=backend;paint();notify('Running '+backend)
 })
 on('quotaSave',async()=>{const q=number('quota');check(q*MiB>=(s.usage||0),'Quota below current size');s.quota=q;localStorage.quota=q;refresh();notify('Quota saved')})
 on('clear',async()=>{if('caches'in window)for(const key of await caches.keys())if(key.startsWith('pico-'))await caches.delete(key);if('serviceWorker'in navigator)await (await navigator.serviceWorker.getRegistration())?.unregister();notify('Offline page cache cleared. Projects retained.')})
}
function theme(){
 document.documentElement.dataset.theme=localStorage.theme=document.documentElement.dataset.theme==='light'?'dark':'light'
 $('theme').innerHTML=icon(localStorage.theme==='light'?'Moon':'Sun')
 s.resize?.()
}
function paint(){
 if(!s.info)return
 const token=++generation
 s.resize=null;ro?.disconnect();stop();refresh()
 document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('chosen',b.id==='nav'+s.page))
 $('tabs').innerHTML=s.tabs.slice().reverse().map(k=>button('tab'+k,pages[k][0],pages[k][1],k===s.page?'tab selected':'tab')).join('')
 $('tabs').scrollLeft=0; s.tabs.forEach(k=>on('tab'+k,()=>go(k)))
 $('page').innerHTML=`<div class="heading"><h1>${pages[s.page][0]}</h1><div id="controls"></div></div><div id="view"></div>`
 $('page').scrollTop=0
 safe(async()=>{
  await pages[s.page][2](s)
  if(token!==generation)return
  on('speed',()=>s.speed=+value('speed'),'change')
  ro=new ResizeObserver(()=>requestAnimationFrame(()=>s.resize?.()))
  ro.observe($('view'))
 })()
}
function shell(){
 const logo=`<svg width="30" height="32" viewBox="0 0 32 34" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"><path d="M16 2 29 9.5 29 24.5 16 32 3 24.5 3 9.5Z M3 9.5 16 17 29 9.5 M16 17V32 M10 6 23 13.5V21L16 25 M9 14v7l7 4"/><circle cx="16" cy="17" r="3" fill="currentColor"/></svg>`
 $('root').innerHTML=`<div class="top"><div class="brand">${logo}<div>SONAPSE<span>PICO STUDIO</span></div></div>${button('collapse','','PanelLeft','quiet','Toggle sidebar')}<button class="quiet" id="project" aria-label="Project explorer">${icon('FolderOpen')}<span id="projectName"></span>${icon('ChevronDown',13)}</button><button id="search" aria-label="Search commands">${icon('Search')}<span>Search commands</span><kbd>Ctrl K</kbd></button>${button('theme','','Sun','quiet','Change theme')}${button('full','','Maximize','quiet','Fullscreen')}${button('saveAll','Save','Save','outline','Save workspace')}</div>
 <aside><nav>${sections.map(([name,...keys])=>'<h3>'+name+'</h3>'+keys.map(k=>button('nav'+k,pages[k][0],pages[k][1],'nav')).join('')).join('')}</nav><div class="asideEnd">${button('navsettings','Settings','Settings','nav')}<div id="space">${icon('HardDrive',14)}<span id="storage"></span></div><div class="meter"><b id="used"></b></div></div><div id="resize"></div></aside>
 <main><div class="workspace"><div id="tabs"></div><div class="modelpick">${icon('Box')}<select id="active" aria-label="Active model"></select></div></div><div id="page"><p>Verifying local model…</p></div></main><footer id="status"></footer>`
 for(const k of Object.keys(pages))on('nav'+k,()=>go(k))
 on('project',()=>{stop();return projects()});on('search',palette);on('theme',theme)
 on('full',()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen())
 on('collapse',()=>document.body.classList.toggle(innerWidth<=850?'drawer':'collapsed'))
 on('saveAll',async()=>{await current();notify(persistent?'Workspace saved on this device':'Session only. Export to keep your work.')})
 on('active',async()=>{try{await load(value('active'))}finally{refresh()}},'change')
 $('resize').onpointerdown=e=>{$('resize').setPointerCapture(e.pointerId);$('resize').onpointermove=ev=>document.documentElement.style.setProperty('--side',Math.min(310,Math.max(177,ev.clientX))+'px')}
 $('resize').onlostpointercapture=()=>$('resize').onpointermove=null
 window.ondragover=e=>e.preventDefault()
 window.ondrop=safe(async e=>{e.preventDefault();if(e.dataTransfer.files.length)await importFile(e.dataTransfer.files[0])})
 window.onkeydown=e=>{
  const key=e.key.toLowerCase()
  if($('dialog').open)return
  if(e.ctrlKey||e.metaKey){const id={k:'search',b:'collapse',s:'saveAll'}[key];if(id){e.preventDefault();$(id).click()}return}
  if($('dialog').open||['SELECT','TEXTAREA','INPUT'].includes(e.target.tagName))return
  if(e.target.tagName==='BUTTON'&&key===' ')return
  if(key==='Escape')document.body.classList.remove('drawer')
  const t={' ':'run',s:'step',f:'full'}[key]
  if(t&&$(t)){e.preventDefault();$(t).click()}
 }
}
async function start(){
 document.documentElement.dataset.theme=localStorage.theme||'dark'
 shell()
 try{await db.connect();persistent=true;s.project=localStorage.project&&await db.get(localStorage.project)}catch{notify('IndexedDB unavailable. Export before closing.',true)}
 if(!s.project)s.project=db.fresh('Navigation Lab')
 localStorage.project=s.project.id
 await load(s.project.active,true)
 if(location.protocol!=='file:'&&'serviceWorker'in navigator)navigator.serviceWorker.register('./sw.js').catch(()=>notify('Page cache unavailable. Use the portable file offline.'))
}
start().catch(e=>{console.error(e);$('page').textContent='Startup failed · '+e.message})
