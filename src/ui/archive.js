import {$,value,on,button,panel,tools,sel,esc,cell,raw,note,notify,download,json} from './kit.js'
import {check,sha} from '../models/format.js'
import {csv} from '../experiments/records.js'
import {verifySeal} from '../storage/projects.js'
import {execute,summary} from './research.js'

export async function evidence(s){
 const records=s.project.evidence.slice().reverse()
 if(!records.length){
  $('view').innerHTML=panel('Evidence archive',note('Benchmark a model, verify its trace or run a paired experiment. Every completed or failed run is saved here with its configuration, inputs and runtime version.')+button('first','Open benchmarks','ChartSpline','primary'))
  on('first',()=>s.go('benchmark'));return
 }
 const selected=records.find(e=>e.id===s.selectedReceipt)||records[0]
 $('view').innerHTML=sel('receipt','Experiments · newest first',records.map(e=>[e.id,[e.kind,e.model,e.status,String(e.timestamp).slice(0,19)].join(' · ')]),selected.id)+'<div id="record"></div>'
 on('receipt',()=>{s.selectedReceipt=value('receipt');s.paint()},'change')
 await verifySeal(selected)
 const e=selected,c=e.config
 const valid=s.meta.sha===e.modelSha&&PICO.pin.commit===e.runtime&&PICO.hashes[c.backend]===e.wasmSha&&e.studio===PICO.revision
 const same=records.filter(r=>r!==e&&r.kind===e.kind&&r.modelSha===e.modelSha&&r.studio===e.studio&&r.datasetSha===e.datasetSha&&JSON.stringify(r.config)===JSON.stringify(c))
 const content=panel(esc(e.kind)+' · '+esc(e.status),cell('Model',e.model)+cell('UTC',e.timestamp)+cell('Experiment',e.id)+cell('SHA-256',e.modelSha)+cell('Input',e.dataset)+cell('Baseline',e.baseline)+note(e.protocol)+summary(e)+note(e.limitations)+note(e.reproduce)+cell('Other records with identical configuration',same.length)+raw(e,'Manifest and raw observations'))
 if(!$('record'))return
 $('record').innerHTML=(s.project.imported?note('Restored claims are untrusted until replayed. Checksums detect corruption and do not authenticate a source.'):'')+(!valid?note('To replay, select the exact original model and studio build.'): '')+content
 $('controls').innerHTML=tools(button('report','Report','FileText'),button('csv','CSV','Download'),button('json','JSON','Download'),button('replay','Replay','RefreshCw','primary'))
 $('replay').disabled=!valid
 on('replay',async()=>{
  check(valid,'Select the matching model and runtime')
  check((c.fixtureSha||await sha(JSON.stringify(c.rows||c.options)))===e.datasetSha,'Input checksum mismatch')
  await execute(s,c,e)
 })
 on('json',()=>download('receipt.json',json(e),'application/json'))
 on('csv',()=>download('results.csv',csv(e),'text/csv'))
 on('report',()=>{
  const style='body{font:15px/1.6 system-ui;max-width:1000px;margin:45px auto;padding:16px;color:#172235}h1,h2{letter-spacing:-.5px}.pair{display:flex;gap:20px;justify-content:space-between;border-bottom:1px solid #dee6e9;padding:6px}strong,pre{overflow-wrap:anywhere}pre{white-space:pre-wrap;font-size:11px}table{border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #ddd;text-align:left;padding:7px}.scroll{overflow:auto}.bars{height:100px;display:flex;align-items:flex-end;gap:2px;--teal:#11796e;--violet:#6b55b0}.bars div{flex:1}'
  download('study.html','<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src '+String.fromCharCode(39)+'none'+String.fromCharCode(39)+';style-src '+String.fromCharCode(39)+'unsafe-inline'+String.fromCharCode(39)+'"><title>PICO Studio study</title><style>'+style+'</style><body><h1>SONAPSE · PICO Studio</h1>'+content+'</body></html>','text/html')
  notify('Standalone research report exported')
 })
}
