import {seal} from '../storage/projects.js'
import {modes} from '../memory/planner.js'
import {sha} from '../models/format.js'
export const protocols={
 Parity:['PTRC reference logits and actions','Reset per episode. All eight strategies. Zero action errors, max absolute logit error ≤ 1e-5.'],
 Benchmark:['FP32 standard','Round-robin sessions, reset before warmup. Median and nearest-rank p95 of sample means in µs. Single-step p95 measured separately.'],
 Intervention:['Frozen, identical input','Compare the same observations from zero state. If available, also run eight paired, closed-loop GridWorld layouts.'],
 Compression:['Original model','Rowwise signed quantization and magnitude pruning. Paired fixed-input comparison from zero state.'],
 Noise:['Clean observations','Paired GridWorld layouts, hidden state reset between episodes.'],
 Population:['Shared weights','One scheduler, independent recurrent sessions, environment included, display excluded.'],
 Adaptation:['Frozen readout','Synthetic adaptation target. Compare fixed and adapted readouts on held-out observations.']
}
export async function receipt(model,config,result,info,error,replayOf){
 const {kind,options,dataset}=config
 let status='Preliminary'
 if(error||result.pass===false)status='Failed'
 else if(kind==='Parity')status='Verified'
 else if(result.successDelta<0||kind==='Compression'&&result.bytes>=result.original||kind==='Adaptation'&&result.after?.adaptive<=result.after?.frozen)status='Negative result'
 return seal({id:crypto.randomUUID(),timestamp:new Date().toISOString(),kind,status,model:model.name,modelSha:model.sha,runtime:PICO.pin.commit,studio:PICO.revision,wasmSha:PICO.hashes[config.backend],compiler:PICO.compiler,info,environment:{browser:navigator.userAgent,platform:navigator.platform,threads:navigator.hardwareConcurrency},seed:options.seed,dataset,datasetSha:config.fixtureSha||await sha(JSON.stringify(config.rows||options)),baseline:protocols[kind][0],protocol:protocols[kind][1],config,result:error?{error}:result,replayOf,limitations:'Local execution. Timings include JS calls and clock quantization. Fixed-input agreement does not establish task accuracy. Synthetic interventions do not establish biological causation.',reproduce:'Restore the project, select this receipt in Evidence and choose Replay. Raw data are embedded in config and result.'})
}
export function csv(e){
 const rows=e.kind==='Benchmark'?e.result.rows?.map(r=>({mode:modes[r.info.mode],compact:r.info.compact,medianUs:r.median,p95Us:r.p95,singleP95:r.singleP95,stepsPerSecond:r.stepsPerSecond,stateError:r.stateError,logitError:r.logitError,mismatches:r.mismatches})):e.result.series||e.result.results
 if(!rows?.length)return 'experiment,status\n'+JSON.stringify(e.id)+','+JSON.stringify(e.status)
 const keys=Object.keys(rows[0]).filter(k=>typeof rows[0][k]!=='object')
 return [keys,...rows.map(r=>keys.map(k=>r[k]))].map(row=>row.map(v=>'"'+String(v).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"').join(',')).join('\n')
}
