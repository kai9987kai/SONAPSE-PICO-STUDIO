import {$,value,number,on,button,panel,tools,sel,num,toggle,fields,esc,fmt,kib,pct,cell,table,bars,raw,note,notify,download,json} from './kit.js'
import {binary,check,sha,integer,MiB} from '../models/format.js'
import {generated} from '../datasets/sequences.js'
import {client} from '../inference/client.js'
import {modes,plan,optimize} from '../memory/planner.js'
import {receipt,csv,protocols} from '../experiments/records.js'
import {verifySeal} from '../storage/projects.js'
import {sources} from './live.js'
const label=i=>modes[i.mode]+(i.compact?' · compact':' · standard')
const scientific=x=>Number(x).toExponential(2)
const split=(a,b)=>'<div class="split">'+a+b+'</div>'
function stream(s){
 return fields(sel('inputSource','Sequence',sources(s),s.source),num('length','Steps · cycle shorter sequences',64,1,256),num('seed','Seed',42,0,4294967295))
}
function setup(s,kind,options={},useRows=true){
 const seed=$('seed')?number('seed'):42
 const config={kind,options:{mode:s.mode,compact:s.compact,seed,...options},backend:s.backend}
 if(useRows){
  const name=value('inputSource'),n=number('length')
  const data=s.project.datasets.find(d=>d.sha===name)
  const src=name==='Generated'?generated(s.info.input,n,seed):name==='Manual'?[s.manual]:name==='Reference'?s.episode.steps.map(r=>[...r.obs]):data.rows
  config.dataset=data?.name||name;config.sourceSha=data?.sha||(name==='Reference'?s.known.traceSha:null)
  config.rows=Array.from({length:n},(_,k)=>src[k%src.length])
 }else config.dataset=kind==='Parity'?'PTRC · '+s.known.name:kind==='Adaptation'?'Synthetic target shift':'GridWorld'
 if(kind==='Parity')config.fixtureSha=s.known.traceSha
 return config
}
function validate(s,c){
 check(c&&Object.hasOwn(protocols,c.kind)&&['simd','baseline'].includes(c.backend),'Unrecognized experiment')
 const o=c.options
 check(o&&typeof o.compact==='boolean','Invalid configuration')
 integer(o.mode,0,3);integer(o.seed,0,4294967295)
 if(['Intervention','Compression','Benchmark'].includes(c.kind)){
  check(Array.isArray(c.rows)&&c.rows.length>0&&c.rows.length<=256&&c.rows.every(r=>Array.isArray(r)&&r.length===s.info.input&&r.every(x=>Number.isFinite(x)&&Number.isFinite(Math.fround(x)))),'Invalid or incompatible observation sequence')
 }
 if(c.kind==='Parity')check(s.known&&s.known.traceSha===c.fixtureSha,'Missing matching trace')
 if(['Noise','Population'].includes(c.kind)||o.navigation)check(s.navigation,'Confirm the GridWorld contract first')
 if(o.sessions!==undefined)integer(o.sessions,1,128)
}
export async function execute(s,config,original){
 check(!s.job,'A worker is already running')
 check(s.project.evidence.length<256,'Archive full. Export this project and start another.')
 validate(s,config)
 const task=client(),target=s.project,model=s.model
 s.job=task
 const dialog=$('dialog')
 s.dialog(config.kind,'<div id="progress">Opening isolated runtime…</div><progress id="meter" max="8" style="width:100%"></progress>'+button('cancel','Cancel run','X'))
 const cancel=()=>task.close()
 dialog.oncancel=e=>{e.preventDefault();cancel()}
 on('cancel',cancel);on('close',cancel)
 let result={},variant,error,info
 try{
  const p=await task.init(s.bytes,s.meta.sha,config.backend,{mode:config.options.mode,compact:config.options.compact,sessions:config.kind==='Population'?config.options.count:1})
  info={...p.info,coldMs:p.coldMs}
  $('progress').textContent='Executing '+config.kind
  const out=await task.call('experiment',{...config,fixture:config.fixtureSha?binary(PICO.traces[s.known.trace]):undefined},(k,n)=>{
   $('progress').textContent='Strategy '+(k+1)+' of '+n;$('meter').value=k+1
  })
  result=out.result;variant=out.variant
 }catch(e){error=e.message}
 finally{task.close();s.job=null;dialog.oncancel=null;dialog.close()}
 const e=await receipt(model,config,result,info,error,original?.id)
 target.evidence.push(e)
 s.selectedReceipt=e.id
 if(variant){
  try{await s.addModel(variant,model.name+' · INT'+config.options.bits,model.sha,{operation:'Compression',evidence:e.id})}
  catch(ex){download('variant.pico',variant);notify(ex.message,true)}
 }
 try{await s.save()}catch(ex){download('unsaved-'+e.id+'.json',json(e));throw ex}
 if(original){
  const fixed=(r)=>r.rows?.map(x=>[x.checksum,x.logitError,x.stateError,x.mismatches])|| (r.elapsedMs!==undefined?[r.calls,r.ticks]:r)
  const same=JSON.stringify(fixed(original.result))===JSON.stringify(fixed(result))
  notify(error||('Replay '+(same?'matches':'differs')+' on non-timing outputs'),!!error||!same)
 }
 if(s.page==='evidence')s.paint()
 else if($('result')){showResult(s,e);$('result').scrollIntoView({block:'nearest'})}
 if(error)notify(error,true)
}
function showResult(s,e){
 const r=e.result
 $('result').innerHTML=panel(esc(e.kind)+' · '+esc(e.status),summary(e)+note(e.protocol),button('details','Open record','Archive'))
 on('details',()=>{s.selectedReceipt=e.id;s.go('evidence')})
}
export function summary(e){
 const r=e.result
 if(r.error)return note(r.error)
 if(e.kind==='Benchmark')return note('Median µs per step across repeated samples. Shorter bars indicate faster runs.')+bars(r.rows.map(x=>x.median))+table(['Strategy','Median µs','P95 mean µs','P95 step µs','Steps/s','Load ms','First µs','PST2 µs','Δ logits','Δ state','Action Δ','WASM bytes'],r.rows.map(x=>[label(x.info),fmt(x.median),fmt(x.p95),fmt(x.singleP95),fmt(Math.round(x.stepsPerSecond)),fmt(x.loadMs),fmt(x.firstUs),fmt(x.checkpointUs),scientific(x.logitError),scientific(x.stateError),x.mismatches,fmt(x.info.linearBytes)]))+note('Zero timings are below clock resolution. P95 of sample means equals the slowest sample when there are fewer than 20. Sessions run round-robin.')
 if(e.kind==='Parity')return table(['Mode','Steps','Action errors','Max |Δ|','Result'],r.results.map(x=>[label(x),x.steps,x.mismatches,scientific(x.maxError),x.pass?'Pass':'Fail']))
 if(e.kind==='Noise')return table(['Arm','Success','Mean food','Mean ticks'],['baseline','modified'].map(k=>[k,pct(r[k].successRate),fmt(r[k].meanFood),fmt(r[k].meanSteps)]))
 if(e.kind==='Population')return cell('Completed updates',r.calls)+cell('Throughput',fmt(r.callsPerSecond)+' calls/s')+cell('World ticks',r.ticks)+cell('Elapsed',fmt(r.elapsedMs)+' ms')
 if(e.kind==='Adaptation')return note(r.limitations)+cell('Frozen accuracy',pct(r.after.frozen))+cell('Adapted accuracy',pct(r.after.adaptive))+cell('Loss of original agreement',pct(r.forgetting))+cell('Adapter / checkpoint',r.memoryBytes+' / '+r.checkpointBytes+' B')+bars(r.curve.map(v=>v.correct/v.count))
 return (e.kind==='Compression'?cell('Original → variant',r.original+' → '+r.bytes+' bytes')+cell('Matrix sparsity',pct(r.sparsity))+note('A separate validated copy is stored in the model library.'):cell('First recovery after intervention',r.recoveryStep??'Not observed'))+
 cell('Changed actions',r.mismatches+' / '+r.series.length)+cell('Maximum logit deviation',scientific(r.maxLogit))+(r.episodes?cell('Paired episode success',pct(r.episodes.baseline.successRate)+' → '+pct(r.episodes.modified.successRate)):'')+note('Maximum absolute state difference at each step')+bars(r.series.map(x=>x.state),'var(--violet)')+table(['Step','Original','Variant','Logit Δ','State Δ'],r.series.map((x,k)=>[k,x.baseline,x.modified,scientific(x.logit),scientific(x.state)]))
}
function benchmark(s){
 $('controls').innerHTML=tools(...(s.known?[button('verify','Verify trace','ShieldCheck')]:[]),button('measure','Run benchmark','Play','primary'))
 $('view').innerHTML=panel('Eight execution strategies',stream(s)+fields(num('iterations','Steps per sample',128,8,2048),num('warmup','Warmup steps',10,0,500),num('samples','Samples',20,3,100),num('sessions','Round-robin sessions',1,1,128))+note('Each mode runs with standard and compact workspaces. The first pass compares states, logits and actions to FP32. Benchmarks reset before each sample and include JS calls. The reference verifier uses complete episodes.'))+
 (s.navigation?panel('Population & robustness',fields(num('agents','Population',8,1,128),num('episodes','Paired episodes',8,1,128),num('noise','Sensory bit flips',.05,0,1,.01))+tools(button('population','Measure population','ChartSpline'),button('noiseTest','Compare noise','Workflow'))+note('Uses the seed above and 13 × 13 GridWorld layouts. Population timings include simulation. Noise trials compare clean and perturbed solo agents.')):'')+'<div id="result"></div>'
 on('verify',()=>execute(s,setup(s,'Parity',{},false)))
 on('measure',()=>execute(s,setup(s,'Benchmark',{samples:number('samples'),iters:number('iterations'),warmup:number('warmup'),sessions:number('sessions')})))
 on('population',()=>execute(s,setup(s,'Population',{count:number('agents'),noise:number('noise')},false)))
 on('noiseTest',()=>execute(s,setup(s,'Noise',{noise:number('noise'),episodes:number('episodes')},false)))
}
async function planner(s){
 $('controls').innerHTML=button('recommend','Measure & optimize','ChartSpline','primary')
 $('view').innerHTML=panel('Deployment budget · bytes',fields(num('ram','Available RAM',65536,1,2**40),num('flash','Model flash',262144,0,2**40),num('sessions','Sessions',4,1,128),num('workers','Workers',1,1,4096),num('io','I/O steps per worker',1,1,65536),num('checkpoints','PST2 slots',1,0,10000),num('reserve','App + stack reserve',4096,0,2**40))+
 fields(sel('strategy','Inspect strategy',Array.from({length:8},(_,i)=>label({mode:i>>1,compact:i%2})),s.mode*2+Number(s.compact)),num('latency','Max median µs',5000,0,1e8,'any'),num('tolerance','Max numerical error',.00001,0,1,'any'),num('memoryWeight','RAM weight',1,0,100,'any'),num('latencyWeight','Latency weight',1,0,100,'any'),num('errorWeight','Error weight',0,0,100,'any'))+note('Wasm32 C layout. Stream and ROM use the upstream static plan. Packed and FP32 count C allocation payloads. I/O includes a 32-bit action. Excludes allocator overhead, alignment, file bytes in RAM and temporary load buffers.'))+
 '<div id="plans"></div><div id="result"></div>'+panel('Search protocol',stream(s)+note('Only fitting strategies with unchanged actions enter the Pareto search. Scores weight normalized RAM, median latency and maximum observed state or logit error. Energy is unmeasured. The worker count sizes deployment scratch space. Latency uses a single scheduler.'))
 s.plans??=await s.worker.call('plans')
 if(!$('plans'))return
 const keys=['ram','flash','sessions','workers','io','checkpoints','reserve','latency','tolerance','memoryWeight','latencyWeight','errorWeight']
 const config=()=>Object.fromEntries(keys.map(k=>[k,number(k)]))
 function update(e){
  const o=config(),index=+value('strategy'),i=s.plans[index],memory=plan(i,s.meta.bytes,o)
  const best=e?optimize(e.result.rows,s.meta.bytes,o):null
  const rows=s.plans.map((a,k)=>{
   const p=plan(a,s.meta.bytes,o),r=best?.items[k]
   return [label(a),fmt(p.total),fmt(p.remaining),p.fits?'Yes':'No',fmt(p.maxSessions),fmt(p.maxWorkers),r?fmt(r.median):'—',r?.front?'Yes':'—',fmt(r?.score)]
  })
  $('plans').innerHTML=panel('Strategy comparison',table(['Strategy','RAM B','Free B','Fits','Max sessions','Max workers','µs','Pareto','Score'],rows)+
   (best?note(best.best?'Recommended · '+label(best.best.info):'No eligible strategy under these constraints. Current mode unchanged.'):'')+tools(button('applyPlan','Use inspected strategy','Check'),...(best?.best?[button('applyBest','Apply recommendation','Check','primary')]:[])))+
   split(panel('Planned RAM · '+label(i),Object.entries(memory).slice(1,9).map(([k,v])=>cell(k,fmt(v)+' B')).join('')),panel('Allocation boundaries',cell('Immutable model',fmt(memory.storage)+' B')+cell('Live WASM linear memory',kib(s.info.linearBytes))+cell('JS heap · approximate',performance.memory?kib(performance.memory.usedJSHeapSize):'Unavailable')+cell('Browser process','Unavailable')+note('Native pointer sizes can change metadata costs. Run the C99 CLI plan on the destination. Memory maxima vary one count while holding the other fixed.')))
  async function apply(info){
   const next=await s.worker.call('switch',{mode:info.mode,compact:info.compact})
   s.info=next;s.mode=next.mode;s.compact=next.compact;s.refresh();notify('Preserved PST2 state · '+label(next))
  }
  on('applyPlan',()=>apply(i));on('applyBest',()=>apply(best.best.info))
 }
 for(const k of [...keys,'strategy'])on(k,()=>update(),'change')
 on('recommend',async()=>{
  const settings=config()
  const c=setup(s,'Benchmark',{sessions:settings.sessions,planner:settings,samples:20,iters:128,warmup:10})
  await execute(s,c)
  const e=s.project.evidence.at(-1)
  if(e.result.rows)update(e)
 })
 update()
}
function interventions(s){
 $('controls').innerHTML=button('pair','Compare runs','Play','primary')
 $('view').innerHTML=panel('Counterfactual replay',stream(s)+fields(sel('edit','Intervention',[['suppress','Silence state'],['replace','Replace state'],['input','Add to input'],['noise','Uniform noise'],['mask','Mask weights'],['weight','Add to weights']]),num('index','First index',0),num('width','Group width',1,1),num('value','Value / magnitude',.5,-100,100,'any'),num('start','Start step',4,0,255),num('duration','Duration',8,1,256),sel('tensor','Weight tensor',s.meta.header.tensors.map(t=>[t.name,t.name])))+note('Indices start at zero. State edits are applied before each step in the window. Weights use flat row-major indices and a separate FP32 copy of the selected tensor. The original model resumes with the modified state. Input edits affect one feature and uniform noise affects all.')+note('Recovery is the first subsequent step with maximum state error ≤ 1e-5. Navigation also compares closed-loop episodes for state and input edits. Weight edits are fixed-input only. These comparisons describe this artificial model.'))+'<div id="result"></div>'
 on('pair',()=>execute(s,setup(s,'Intervention',{type:value('edit'),index:number('index'),count:number('width'),value:number('value'),start:number('start'),duration:number('duration'),tensor:value('tensor'),navigation:s.navigation})))
}
function training(s){
 $('controls').innerHTML=button('compress','Compress & compare','Layers','primary')
 $('view').innerHTML=panel('Post-training compression',stream(s)+fields(sel('bits','Matrix storage',[[4,'INT4'],[8,'INT8']]),num('threshold','Zero below magnitude',0,0,100,'any'))+note('Uses symmetric scaling per matrix row and preserves single-row tensors. Zeroing small values changes sparsity without reducing dense storage. Each run saves a separate model and its paired observations.'))+
 panel('Local GRU distillation',note('The Python companion trains on CPU, saves resumable checkpoints and exports a PICO v1 student. Run from the source directory with a fresh output folder. Import report.json to inspect progress and student.pico to run the result.')+'<pre>python -m pip install -r python/requirements.txt\npython python/train.py --teacher models/ascent.pico --out runs/student --hidden 12 --epochs 8 --train 64 --eval 24 --bits 4 --prune 0.1 --qat --noise 0.05 --seed 42\nnode python/verify-export.mjs runs/student</pre>'+tools(button('reportFile','Read training report','Upload'),button('student','Import student','Box'))+'<div id="loss"></div>')+'<div id="result"></div>'
 function report(r,source){
  check(Array.isArray(r.losses)&&r.losses.length<=1000&&r.losses.every(Number.isFinite),'Expected a training report with finite losses')
  const results=Object.entries(r.validationByNoise).map(([noise,models])=>[noise,...['teacher','projected','student-fp32','pruned-fp32','student'].map(k=>models[k].successes)])
  $('loss').innerHTML=note(source+' · loss by epoch · '+fmt(r.losses[0])+' → '+fmt(r.losses.at(-1)))+bars(r.losses)+cell('Student',r.models.student.bytes+' B')+note('Successes out of '+r.config.eval+' layouts per condition')+table(['Noise','Teacher','Projected','FP32','Pruned','Student'],results)+raw(r.studentUnderBytes,'Size targets · bytes')+note(r.limitations)
 }
 report(PICO.training,'Bundled Core28 study')
 on('reportFile',()=>s.upload('.json',async f=>{check(f.size<=4*MiB,'Limit 4 MiB');report(JSON.parse(await f.text()),'Local report · unverified')}))
 on('student',()=>s.upload('.pico',s.importFile))
 on('compress',()=>execute(s,setup(s,'Compression',{bits:+value('bits'),threshold:number('threshold')})))
}
function plastic(s){
 const records=s.project.evidence.filter(e=>e.modelSha===s.meta.sha&&e.kind==='Adaptation'&&e.result.checkpoint).reverse()
 $('controls').innerHTML=button('adapt','Run experiment','FlaskConical','primary')
 $('view').innerHTML=panel('Experimental readout adaptation',note('Disabled for live inference. An isolated worker learns a bounded correction per output against a synthetic teacher with a +1.5 logit shift. The control keeps all outputs frozen. Retention measures agreement with the original controller. No model weights change.')+fields(num('seed','Target seed',42,0,4294967295),num('steps','Learning steps',128,0,2048),num('rate','Learning rate',.02,0,1,'any'),num('clip','Update clip',.1,.0001,1,'any'))+sel('adapter','Start from',[[-1,'Reset · zero offsets'],...records.map((e,i)=>[i,e.timestamp+' · '+e.result.checkpoint.seen+' updates'])],-1)+note('Every run keeps a rollback checkpoint. Match its seed and set zero steps to evaluate without learning.'))+'<div id="result"></div>'
 on('adapt',()=>execute(s,setup(s,'Adaptation',{checkpoint:records[+value('adapter')]?.result.checkpoint??null,rate:number('rate'),clip:number('clip'),steps:number('steps')},false)))
}
export async function research(s){
 const key=s.page
 await ({benchmark,planner,intervene:interventions,training,plastic})[key](s)
}
