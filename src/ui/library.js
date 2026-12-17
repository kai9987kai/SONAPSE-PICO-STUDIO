import {zipSync,strToU8} from 'fflate'
import {$,on,esc,button,tools,fields,sel,toggle,num,cell,table,raw,panel,note,fmt,kib,notify,download,json,number,value} from './kit.js'
import {binary,check,MiB,sha} from '../models/format.js'
import {dataset,generated,parseRows} from '../datasets/sequences.js'
import {header} from '../deployment/export.js'
import {client} from '../inference/client.js'
import {modes} from '../memory/planner.js'

const saveJSON=(name,data)=>download(name,json(data)+'\n','application/json')
const digest=str=>`<div><small>SHA-256</small><code style="display:block;overflow-wrap:anywhere;user-select:all">${esc(str)}</code></div>`
const split=(...panels)=>'<div class="split">'+panels.join('')+'</div>'
const family=m=>m.header.model.kind==='gru'?'GRU-'+m.hidden:`Connectome · ${m.header.model.regions} × ${m.header.model.region_size}`
const precision=m=>m.precision.map(d=>({i4:'INT4',i8:'INT8',f16:'FP16',f32:'FP32'}[d])).join(' / ')

function manifest(s){
 const {model,meta,known}=s
 const source=known&&PICO.manifest.repositories[known.origin]
 return {name:model.name,id:model.id,format:'PICO v1',sha256:meta.sha,fileBytes:meta.bytes,
  input:meta.input,hidden:meta.hidden,output:meta.output,parameters:meta.params,precision:meta.precision,
  source:source?{repository:source[0],revision:source[1],path:known.path,license:known.license,description:known.note}:null,
  parent:model.parent||null,recipe:model.recipe||null,added:model.added||null,
  reference:known?{path:known.tracePath,sha256:known.traceSha,repository:PICO.manifest.repositories[known.traceOrigin]}:null,
  header:meta.header}
}

function benchmarkHistory(s){
 const records=s.project.evidence.filter(e=>e.modelSha===s.meta.sha&&e.kind==='Benchmark')
 if(!records.length)return note('No benchmark for these exact bytes in this project.')
 const rows=records.slice(-12).reverse().map(e=>{
  const valid=Array.isArray(e.result.rows)?e.result.rows.filter(r=>Number.isFinite(r?.median)&&Number.isInteger(r.info?.mode)&&modes[r.info.mode]):[]
  const best=valid.sort((a,b)=>a.median-b.median)[0]
  return [String(e.timestamp).slice(0,16).replace('T',' '),e.status,e.dataset||'—',e.config?.backend||'—',best?modes[best.info.mode]+' · '+(best.info.compact?'compact':'standard'):'—',best?fmt(best.median):'—']
 })
 return table(['UTC','Status','Observations','WASM','Fastest mode','Median µs'],rows)+
  note('Fastest sample median within each run. Check the complete protocol in Evidence before comparing runs.')
}

function comparison(a,b){
 const row=(key,fn)=>[key,fn(a),fn(b)]
 const result=table(['Metric',a.name,b.name],[
  row('Architecture',m=>family(m.meta)),row('File bytes',m=>fmt(m.meta.bytes)),
  row('Parameters',m=>fmt(m.meta.params)),row('Storage',m=>precision(m.meta)),
  row('Input → output',m=>m.meta.input+' → '+m.meta.output),
  row('State RAM',m=>kib(m.meta.hidden*4)),row('SHA-256',m=>m.sha.slice(0,12))
 ])
 if(a.sha===b.sha)return result+note('Same model bytes. The entries share reference results.')
 if(a.meta.input!==b.meta.input||a.meta.output!==b.meta.output)return result+note('Different input or output widths. Direct action comparisons require a validated adapter.')
 const variants=[a,b].map(m=>PICO.manifest.models.find(x=>x.sha===m.sha)?.id)
 if(variants.includes('aion')&&variants.includes('ascent'))return result+note('These files encode the same Core28 weights. They are one controller.')
 return result+note('State RAM counts one float32 vector. Matching shapes alone do not establish task compatibility.')
}

async function importFolder(s,files){
 const selected=files.filter(f=>/\.pico$/i.test(f.name))
 check(selected.length,'No .pico files in this folder')
 check(selected.length<=64-s.project.models.length,'Folder exceeds the remaining project slots')
 check(selected.reduce((sum,f)=>sum+f.size,0)<=s.quota*MiB,'Folder exceeds the project quota')
 const project=s.project,summary=[]
 let last
 for(const f of selected){
  if(project!==s.project)break
  try{
   check(f.size<=8*MiB,'Exceeds 8 MiB')
   const bytes=new Uint8Array(await f.arrayBuffer())
   if(project!==s.project)break
   last=await s.addModel(bytes,f.name)
   summary.push([f.name,'Imported',last.sha.slice(0,12)])
  }catch(e){summary.push([f.name,'Rejected',e.message])}
 }
 if(project!==s.project)return
 if(last)await s.load(last.id)
 s.dialog('Folder import',table(['File','Result','Checksum or error'],summary))
}

export function library(s){
 const models=s.models(),{model,meta,known}=s
 const alternatives=models.filter(m=>m.id!==model.id)
 $('controls').innerHTML=tools(button('importFolder','Folder','FolderOpen'),button('importModel','Import model','Upload','primary'))
 $('view').innerHTML=split(
  panel('Active model',cell('Model',model.name)+cell('Architecture',family(meta))+cell('Storage',precision(meta))+
   cell('File size',fmt(meta.bytes)+' B')+cell('Source',known?.origin||'Local')+
   note(known?.note||model.note||'External provenance unverified')+digest(meta.sha)+
   raw(manifest(s),'Manifest and lineage')+
   tools(button('duplicate','Duplicate','Copy'),button('exportModel','.pico','Download'),button('manifest','Manifest','FileText')),
   button('openLab','Open lab','Activity')),
  panel('Compare models',sel('compare','Compare with',alternatives.map(m=>[m.id,m.name]),alternatives[0].id)+'<div id="comparison" style="display:grid;gap:10px"></div>',button('switchCompare','Activate','ArrowRight'))
 )+
 panel('Registry','<div id="catalog">'+table(['Name','Origin','Architecture','Parameters','Stored size','SHA-256'],models.map(m=>[
  (m.id===model.id?'● ':'')+m.name,m.data?'Project':m.origin,family(m.meta),fmt(m.meta.params),kib(m.meta.bytes),m.sha.slice(0,12)
 ]))+'</div>'+note('Select a model name to activate it. Drop a .pico file here or choose a folder. The loader accepts PICO v1, including compatible SUPERMIX exports. Each file must pass checksum and C99 validation.'))+
 panel('Recent benchmarks',benchmarkHistory(s),button('bench','Benchmark','ChartNoAxesCombined'))
 const update=()=>$('comparison').innerHTML=comparison(model,alternatives.find(m=>m.id===value('compare')))
 $('catalog').querySelectorAll('tbody tr').forEach((tr,i)=>{
  const candidate=models[i]
  if(candidate.id===model.id)return
  tr.cells[0].innerHTML=button('loadModel'+i,candidate.name,'Box','quiet','Activate '+candidate.name)
  on('loadModel'+i,()=>s.load(candidate.id))
 })
 update()
 on('compare',update,'change')
 on('switchCompare',()=>s.load(value('compare')))
 on('openLab',()=>s.go('lab'))
 on('bench',()=>s.go('benchmark'))
 on('importModel',()=>s.upload('.pico',s.importFile))
 on('importFolder',()=>s.upload('.pico',files=>importFolder(s,files),true))
 on('duplicate',async()=>{
  const index=models.filter(m=>m.sha===meta.sha).length
  const item=await s.addModel(s.bytes,`${model.name.slice(0,70)} · copy ${index}`,meta.sha,{operation:'copy',sourceId:model.id})
  await s.load(item.id);notify('Copied model bytes with parent lineage')
 })
 on('exportModel',()=>download('model.pico',s.bytes))
 on('manifest',()=>saveJSON('manifest.json',manifest(s)))
}

function inspectData(s,d){
 const [train,end]=d.split
 const valid=end-train,test=d.rows.length-end
 const warnings=[]
 if(d.leaks)warnings.push('Possible leakage. Duplicate observations cross split boundaries.')
 if(!train||!valid||!test)warnings.push('At least one split is empty. Reduce the segment length or add observations.')
 if(d.cols!==s.meta.input)warnings.push(`The active model expects ${s.meta.input} inputs. This dataset has ${d.cols}.`)
 if(d.normalize&&s.navigation)warnings.push('The navigation adapter expects binary observations. Normalization changes their meaning.')
 $('dataSummary').innerHTML=cell('Rows × features',`${fmt(d.rows.length)} × ${fmt(d.cols)}`)+
  cell('Train / validation / test',`${train} / ${valid} / ${test}`)+cell('Rows per segment',d.segment)+
  cell('Duplicates / across splits',`${d.duplicates} / ${d.leaks}`)+
  cell('Normalization',d.normalize?'Training z-score':'None')+digest(d.sha)+
  warnings.map(note).join('')+tools(button('useData','Use in lab','Activity','primary'),button('exportData','Rows','Download'),button('dataManifest','Manifest','FileText'))
 $('useData').disabled=d.cols!==s.meta.input
 $('preview').innerHTML=panel('Feature inspector',
  note('Min and max use all raw rows. Mean and standard deviation use the training rows only.')+
  fields(num('feature','First feature · zero based',0,0,d.cols-1),num('row','First row · zero based',0,0,d.rows.length-1))+
  '<div id="featureStats"></div><h3>Processed values</h3><div id="sampleRows"></div>')
 function update(){
  const first=number('feature'),start=number('row')
  const features=d.features.slice(first,first+8)
  $('featureStats').innerHTML=table(['Feature','Min','Max','Train mean','Train SD'],features.map((f,i)=>[first+i,fmt(f.min),fmt(f.max),train?fmt(f.mean):'—',train?fmt(f.sd):'—']))
  $('sampleRows').innerHTML=table(['Row',...features.map((_,i)=>'x'+(first+i))],d.rows.slice(start,start+6).map((r,i)=>[start+i,...r.slice(first,first+8).map(fmt)]))
 }
 update()
 on('feature',update,'change');on('row',update,'change')
 on('useData',async()=>{
  check(d.cols===s.meta.input,'Input dimension mismatch')
  const state=await s.worker.call('reset')
  Object.assign(s,{source:d.sha,history:[],frame:null,steps:0,state})
  s.go('lab');notify('All rows loaded in sequence. State reset.')
 })
 on('exportData',()=>download('observations.json',JSON.stringify(d.rows),'application/json'))
 on('dataManifest',()=>saveJSON('dataset.json',{format:'pico-observations-v1',...d}))
}

// Capture only relative pointer coordinates, button state and two direction axes.
// Listen on the focused pad alone. No typed characters or raw events are saved.
function sensors(s,save){
 const rows=[],arrows=new Set()
 let x=0,y=0,pressed=false,timer
 s.dialog('Pointer and arrow sensors',
  note('Start recording, then drag or use the arrow keys in the pad. Each row contains x and y from −1 to 1, a pressed flag, and horizontal and vertical arrow axes. Down is positive.')+
  '<div id="pad" tabindex="0" role="group" aria-label="Sensor area. Press the arrow keys or move the pointer here." style="height:180px;position:relative;border:1px dashed currentColor;border-radius:8px;touch-action:none;overflow:hidden;cursor:crosshair"><b id="pointer" style="position:absolute;border-radius:50%;width:14px;height:14px;background:var(--teal);transform:translate(-50%,-50%);left:50%;top:50%"></b></div>'+
  '<div id="sensorState"></div>'+
  tools(button('record','Record','Radio','primary'),button('saveSensors','Save rows','Save'))+
  note('Local capture targets 10 samples per second, up to 300 rows. The device clock can vary. Use only with models trained for these five channels.'))
 const pad=$('pad'),counter=$('sensorState'),record=$('record'),saveButton=$('saveSensors')
 function read(){
  const axis=(a,b)=>Number(arrows.has(a))-Number(arrows.has(b))
  return [x,y,+pressed,axis('ArrowRight','ArrowLeft'),axis('ArrowDown','ArrowUp')]
 }
 function update(){
  counter.innerHTML=cell(rows.length+' / 300 rows',read().map(fmt).join(' · '))
  saveButton.disabled=!rows.length||!!timer
  record.disabled=rows.length>=300
 }
 function stop(){
  clearInterval(timer);timer=null
  arrows.clear();pressed=false
  record.textContent=rows.length?'Resume':'Record'
  update()
 }
 function point(e){
  if(!timer)return
  const rect=pad.getBoundingClientRect()
  const relative=f=>Math.max(-1,Math.min(1,2*f-1))
  x=relative((e.clientX-rect.left)/rect.width)
  y=relative((e.clientY-rect.top)/rect.height)
  $('pointer').style.left=(x+1)*50+'%'
  $('pointer').style.top=(y+1)*50+'%'
  pressed=!!e.buttons
  update()
 }
 pad.onpointerdown=e=>{pad.focus();pad.setPointerCapture(e.pointerId);point(e)}
 pad.onpointermove=pad.onpointerup=point
 pad.onpointercancel=()=>{pressed=false;update()}
 pad.onkeydown=pad.onkeyup=e=>{
  if(!timer||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return
  e.preventDefault()
  if(e.type==='keydown')arrows.add(e.key)
  else arrows.delete(e.key)
  update()
 }
 pad.onblur=()=>{arrows.clear();pressed=false;update()}
 $('dialog').addEventListener('close',stop,{once:true})
 on('record',()=>{
  if(timer)return stop()
  record.textContent='Stop'
  pad.focus()
  timer=setInterval(()=>{
   if(!pad.isConnected||!$('dialog').open||document.hidden)return stop()
   rows.push(read());update()
   if(rows.length>=300)stop()
  },100)
  update()
 })
 on('saveSensors',async()=>{
  stop();$('dialog').close()
  await save(rows,'Pointer · x, y, pressed, horizontal, vertical · nominal 10 Hz')
 })
 update()
}

export function datasets(s){
 const list=s.project.datasets
 $('controls').innerHTML=tools(button('capture','Capture history','History'),button('importData','Import CSV / JSON','Upload','primary'))
 $('view').innerHTML=split(
  panel('Prepare observations',
   fields(num('segment','Segment length',1,1,10000),toggle('normalize','Normalize from training rows'))+
   note('These settings apply to the next import, capture or generated stream. Supply a JSON matrix or numeric CSV without a header. Splits follow row order, rounded down to segment boundaries at 70% and 85%.')+
   fields(num('dataSeed','Seed',42,0,4294967295),num('rowCount','Rows',64,1,10000))+
   note(`Seeded uniform noise in [−1, 1] over ${s.meta.input} features. Use this synthetic input for diagnostics.`)+
   tools(button('generate','Generate','Plus'),button('sensors','Record sensors','Radio'),s.episode?button('recordTrace','Copy reference episode','Layers'):'')
  ),
  panel('Project sequences',list.length?sel('datasetList','Dataset',list.map(d=>[d.sha,d.name]),list.some(d=>d.sha===s.datasetId)?s.datasetId:list.at(-1).sha)+'<div id="dataSummary" style="display:grid;gap:5px"></div>':
   note('Import observations, capture the current lab history or generate a sequence. The first dataset will appear here.')+
   cell('Active input width',s.meta.input)+cell('History frames',s.history.length))
 )+'<div id="preview"></div>'
 const target=$('view').firstElementChild
 const settings=()=>[$('normalize').checked,number('segment')]
 async function store(rows,name,options,expected){
  const d=await dataset(rows,name,...options)
  check(target.isConnected,'Dataset view changed. Retry here.')
  check(!expected||expected===d.sha,'Dataset digest mismatch')
  const duplicate=list.find(x=>x.sha===d.sha)
  if(!duplicate){
   check(list.length<100,'Dataset limit reached')
   list.push(d)
   try{await s.save()}catch(e){list.splice(list.indexOf(d),1);throw e}
  }
  if(!target.isConnected)return
  s.datasetId=d.sha;s.paint()
  notify(duplicate?'Existing sequence selected':'Saved '+d.rows.length+' observations')
 }
 function select(){
  s.datasetId=value('datasetList')
  inspectData(s,list.find(d=>d.sha===s.datasetId))
 }
 if(list.length){select();on('datasetList',select,'change')}
 $('capture').disabled=!s.history.length
 on('sensors',()=>sensors(s,(rows,name)=>store(rows,name,settings())))
 on('generate',()=>{
  const seed=number('dataSeed'),count=number('rowCount')
  return store(generated(s.meta.input,count,seed),`Uniform · ${count} rows · seed ${seed}`,settings())
 })
 on('importData',()=>{
  const options=settings()
  s.upload('.csv,.json',async file=>{
   check(file.size<=16*MiB,'Dataset files must be under 16 MiB')
   const text=await file.text()
   if(text.trimStart().startsWith('{')){
    const d=JSON.parse(text)
    check(d.format==='pico-observations-v1'&&typeof d.normalize==='boolean'&&typeof d.name==='string'&&/^[0-9a-f]{64}$/.test(d.sha),'Expected a Studio dataset manifest or numeric matrix')
    return store(d.normalize?d.raw:d.rows,d.name,[d.normalize,d.segment],d.sha)
   }
   return store(parseRows(text),file.name,options)
  })
 })
 on('capture',()=>{
  check(s.history.length,'Step in the lab first')
  return store(s.history.map(f=>Array.from(f.obs)),`${s.model.name} · lab history · step ${s.steps}`,settings())
 })
 on('recordTrace',()=>store(s.episode.steps.map(x=>Array.from(x.obs)),`${s.model.name} · reference · seed ${s.episode.seed}`,settings()))
}

// Only build-time sources enter executable files. Imported data remain in model.pico,
// checked C hex arrays and JSON, with no imported strings interpolated into code.
const runner=`import { open } from './engine.js'
const browser = typeof document !== 'undefined'
async function read(file) {
  const path = new URL(file, import.meta.url)
  if (!browser) return (await import('node:fs/promises')).readFile(path)
  const response = await fetch(path)
  if (!response.ok) throw Error('Missing ' + file)
  return new Uint8Array(await response.arrayBuffer())
}
async function main() {
  const [model, wasm] = await Promise.all([read('model.pico'), read('pico.wasm')])
  const net = await open(wasm, model, {mode:3, compact:true})
  const trace = [0, 1].map(value => {
    const {action, logits} = net.step(new Float32Array(net.info.input).fill(value))
    return {action, logits:Array.from(logits)}
  })
  return JSON.stringify({info:net.info, trace}, null, 2)
}
if (browser) {
  const log = document.getElementById('log')
  main().then(result => { log.textContent = result }).catch(e => { log.textContent = e.message })
} else console.log(await main())
`
const web=`<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SONAPSE · deployment check</title><h1>PICO v1 · ROM compact</h1>
<p>Diagnostic inputs are all zeros, then all ones. Each step shares the same recurrent state.</p>
<pre id="log">Run this example over localhost.</pre><script type="module" src="run.mjs"></script></html>
`
const commands=`# Node 22+ or a local browser. Open http://127.0.0.1:8872/ for the browser example.
node run.mjs
python -m http.server 8872 --bind 127.0.0.1

# Native C99 diagnostic, with the model compiled in.
cc -std=c99 -O2 -DSTUDIO_NO_HEAP main.c pico_plugin.c pico_runtime.c -lm -o demo

# Python and C# shared library on Windows with ziglang.
python -m ziglang cc -std=c99 -O2 -DSTUDIO_BUILD_DLL -shared pico_plugin.c pico_runtime.c -lm -o studio_pico.dll
python run.py studio_pico.dll

# Python and C# shared library on Linux.
cc -std=c99 -O2 -DSTUDIO_BUILD_DLL -shared -fPIC pico_plugin.c pico_runtime.c -lm -o libstudio_pico.so
python run.py ./libstudio_pico.so
`

export async function deploymentZip(bytes,description,memory){
 check(await sha(bytes)===description.sha256,'Deployment model checksum mismatch')
 const payload={
  ...PICO.files,
  'model.pico':bytes,'model.h':await header(bytes),
  'manifest.json':json(description)+'\n','memory.json':json(memory)+'\n',
  'package.json':'{"type":"module","private":true}\n','run.mjs':runner,'index.html':web,
  'pico.wasm':binary(PICO.baseline),'pico-simd.wasm':binary(PICO.simd),
  'THIRD-PARTY.txt':PICO.notices,'BUILD.txt':commands
 }
 const files={},checks=[]
 for(const name of Object.keys(payload).sort()){
  check(/^[a-z0-9_-][a-z0-9_.-]*$/i.test(name),'Unsafe output file name')
  const data=payload[name]
  files[name]=typeof data==='string'?strToU8(data):data
  checks.push(await sha(files[name])+'  '+name)
 }
 files.SHA256SUMS=strToU8(checks.join('\n')+'\n')
 return zipSync(files,{level:bytes.length>MiB/2?0:1,mtime:new Date(2000,0,1)})
}

export async function deploy(s){
 const {meta,bytes,known,model}=s
 const description={...manifest(s),runtime:{commit:PICO.pin.commit,version:s.info.runtime,repository:PICO.pin.repository,
  wasmSHA256:PICO.hashes,wasmCompiler:PICO.compiler,studio:PICO.revision},profile:{mode:'rom',workspace:'compact',sessions:1,workers:1},
  validation:'Format, integrity and C99 load checked in Studio. Validate task accuracy and platform compatibility independently.'}
 $('controls').innerHTML=tools(button('header','C header','FileCode'),button('bundle','Export ZIP','PackageOpen','primary'))
 $('view').innerHTML=split(
  panel('Deployment profile',cell('Model',model.name)+cell('Format','PICO v1')+cell('Target','C99 · ROM · compact')+
   cell('Input → output',meta.input+' → '+meta.output)+cell('File bytes',fmt(meta.bytes))+digest(meta.sha)+
   note(known?'Licensed demo · '+known.license:'Local model. Check redistribution rights before sharing.')+raw(description,'Model manifest')),
  panel('Memory requirements','<div id="requirements" style="display:grid;gap:7px">Reading the C99 static plan…</div>')
 )+panel('Integration kit',table(['Path','Contents'],[
  ['Native C99','Runtime, static ROM header and example'],
  ['JavaScript','Baseline and SIMD WASM, Node and browser examples'],
  ['Python / Unity','ctypes and C# clients for the native plugin'],
  ['Reproduction','Build commands, notices, SHA-256 and memory report']
 ])+note('The example runs two diagnostic steps. Check the resulting logits on your target. Unity Editor, Raspberry Pi and embedded boards require device validation.')+
  '<details><summary>Build commands</summary><pre>'+esc(commands)+'</pre></details>')
 const target=$('requirements'),bundle=$('bundle')
 bundle.disabled=true
 on('header',async()=>download('model.h',await header(bytes),'text/plain'))
 // A fresh worker measures the export profile independently of the live session.
 const runtime=client()
 try{
  const {info}=await runtime.init(bytes,meta.sha,s.backend,{mode:3,compact:true})
  if(!target.isConnected)return
  const memory={
   abi:'wasm32',modelBytes:bytes.length,plan:info,exampleInputOutputBytes:(meta.input+meta.output)*4,
   exclusions:'C99 static plan excludes file, I/O, checkpoint, padding, stack, host and application. Linear memory is the measured WebAssembly allocation. Recompute on target.'
  }
  target.innerHTML=cell('Model in flash',kib(bytes.length))+cell('C99 static RAM · wasm32',fmt(info.staticBytes)+' B')+
   cell('State / scratch',fmt(info.stateBytes)+' / '+fmt(info.scratchBytes)+' B')+
   cell('Example I/O',fmt(memory.exampleInputOutputBytes)+' B')+cell('WASM linear memory',kib(info.linearBytes))+
   note(memory.exclusions)+raw(memory,'Complete requirement report')
  bundle.disabled=false
  on('bundle',async()=>{
   bundle.disabled=true
   try{
    const archive=await deploymentZip(bytes,description,memory)
    download('pico-deployment.zip',archive,'application/zip')
    notify('Deployment kit ready · '+kib(archive.length))
   }finally{bundle.disabled=false}
  })
 }finally{runtime.close()}
}
