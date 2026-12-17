import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync,writeFileSync,mkdtempSync,unlinkSync,rmdirSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {execFileSync} from 'node:child_process'
import {unzipSync,strFromU8} from 'fflate'
import {deploymentZip} from '../src/ui/library.js'
import {open} from '../src/runtime/engine.js'
import {sha} from '../src/models/format.js'

test('deployment kit keeps model metadata out of code, checks every file and executes the exported engine',async t=>{
 const read=path=>new Uint8Array(readFileSync(path))
 const bytes=read('models/ascent.pico'),wasm=read('wasm/pico.wasm')
 const desc={sha256:await sha(bytes),name:'../<script>never-run</script>'}
 const net=await open(wasm,bytes,{mode:3,compact:true})
 globalThis.PICO={
  baseline:Buffer.from(wasm).toString('base64'),
  simd:readFileSync('wasm/pico-simd.wasm','base64'),
  files:{'engine.js':readFileSync('src/runtime/engine.js','utf8')},
  notices:readFileSync('models/LICENSE-ASCENT','utf8')
 }
 t.after(()=>{delete globalThis.PICO})
 const archive=await deploymentZip(bytes,desc,net.info)
 const output=unzipSync(archive)
 assert.deepEqual(output['model.pico'],bytes)
 assert.deepEqual(output['pico.wasm'],wasm)
 assert.deepEqual(output['pico-simd.wasm'],read('wasm/pico-simd.wasm'))
 assert.deepEqual(JSON.parse(strFromU8(output['manifest.json'])),desc)
 assert.deepEqual(JSON.parse(strFromU8(output['memory.json'])),net.info)
 assert.equal(strFromU8(output['THIRD-PARTY.txt']),PICO.notices)
 const entries=strFromU8(output.SHA256SUMS).trim().split('\n')
 assert.equal(entries.length,Object.keys(output).length-1)
 const unique=new Set()
 for(const line of entries){
  const [digest,file]=line.split('  ')
  assert.match(file,/^[a-z0-9_-][a-z0-9_.-]*$/i)
  assert.equal(digest,await sha(output[file]))
  if(file!=='manifest.json')assert.equal(strFromU8(output[file]).includes('never-run'),false)
  unique.add(file)
 }
 assert.equal(unique.size,entries.length)
 const dir=mkdtempSync(join(tmpdir(),'pico-bundle-'))
 const files=['run.mjs','package.json','engine.js','pico.wasm','model.pico']
 t.after(()=>{
  for(const file of files)unlinkSync(join(dir,file))
  rmdirSync(dir)
 })
 for(const file of files)writeFileSync(join(dir,file),output[file])
 const result=JSON.parse(execFileSync(process.execPath,['run.mjs'],{cwd:dir,encoding:'utf8'}))
 assert.deepEqual(result.info,net.info)
 assert.equal(result.trace.length,2)
 for(const [i,frame] of result.trace.entries()){
  const expected=net.step(new Float32Array(net.info.input).fill(i))
  assert.equal(frame.action,expected.action)
  assert.deepEqual(frame.logits,[...expected.logits])
 }
 await assert.rejects(deploymentZip(bytes,{...desc,sha256:'0'.repeat(64)},net.info),/checksum/)
 PICO.files['../outside']='blocked'
 await assert.rejects(deploymentZip(bytes,desc,net.info),/Unsafe output/)
})
