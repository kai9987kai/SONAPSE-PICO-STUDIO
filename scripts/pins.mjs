import fs from 'node:fs'
import {createHash} from 'node:crypto'
const pin=JSON.parse(fs.readFileSync('native/pin.json'))
const pico='fce93a2b2f1f2720658cb821a4a08e1d03bb2ace', ascent='81e0e51669c0667c80bf7016ff7dccf004269fb9'
function sha(path){return createHash('sha256').update(fs.readFileSync(path)).digest('hex')}
const entries=[
 ['pico1','PICO-1','PICO','exports/pico-1/model.pico','pico1_teacher_test0_50.ptrc','GRU-256 teacher · QAT'],
 ['ascent','ASCENT Core28','ASCENT','models/finalists/ascent_core28_5k.pico','ascent_core28_5k_test0_50.ptrc','Distilled navigation student'],
 ['micro','ASCENT Micro14','ASCENT','models/finalists/ascent_micro14_2k5.pico','ascent_micro14_2k5_test0_50.ptrc','Distilled navigation student'],
 ['connectome','Connectome','C99','fixtures/connectome_mixed.pico','connectome_ref_trace.bin','Synthetic mixed-precision fixture'],
 ['bias','Quantized GRU','C99','fixtures/gru_quant_bias.pico','gru_quant_bias_trace.bin','Synthetic bias fixture'],
 ['aion','AION Nano','AION','exports/family_scale_floor/AION-NANO.pico','ascent_core28_5k_test0_50.ptrc','SUPERMIX · Re-encoded Core28 weights']
]
const repositories={PICO:['https://github.com/kai9987kai/SONAPSE-PICO',pico],ASCENT:['https://github.com/kai9987kai/SONAPSE-PICO-ASCENT',ascent],C99:[pin.repository,pin.commit],AION:['https://huggingface.co/Kai9987kai/SONAPSE-SUPERMIX-AION','220daa9eceffee99db083f8a4c3c7e3819ae3634']}
const models=entries.map(([id,name,origin,path,tr,note])=>{
 const trace=id==='aion'?'ascent':id
 return {id,name,origin,path,note,license:'MIT',sha:sha('models/'+id+'.pico'),navigation:origin!=='C99',trace,traceOrigin:origin==='C99'?'C99':'ASCENT',tracePath:origin==='C99'?'fixtures/'+tr:'evidence/traces/'+tr,traceSha:sha('fixtures/'+trace+'.ptrc')}
})
fs.writeFileSync('models/manifest.json',JSON.stringify({repositories,models},null,2)+'\n')
