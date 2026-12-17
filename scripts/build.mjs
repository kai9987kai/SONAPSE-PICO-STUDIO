import {build} from 'esbuild'
import {createHash} from 'node:crypto'
import {readFileSync as read,writeFileSync as write,mkdirSync,readdirSync,existsSync} from 'node:fs'
import {inspect,sha} from '../src/models/format.js'
const txt=f=>read(f,'utf8'), b64=f=>read(f).toString('base64')
const bundle=async entry=>(await build({entryPoints:[entry],write:false,bundle:true,format:'iife',minify:true,target:'es2022',legalComments:'none'})).outputFiles[0].text
const manifest=JSON.parse(txt('models/manifest.json'))
const payload={manifest,worker:await bundle('src/inference/worker.js'),baseline:b64('wasm/pico.wasm'),simd:b64('wasm/pico-simd.wasm'),models:{},traces:{},pin:JSON.parse(txt('native/pin.json')),files:{},hashes:{baseline:await sha(read('wasm/pico.wasm')),simd:await sha(read('wasm/pico-simd.wasm'))},compiler:txt('scripts/compile.py').split('FLAGS = ')[1].split('RUNTIME =')[0].trim()}
for(const m of manifest.models){
 const f='models/'+m.id+'.pico',tr='fixtures/'+m.trace+'.ptrc'
 m.meta=await inspect(read(f),m.sha)
 if(await sha(read(tr))!==m.traceSha)throw Error(tr)
 payload.models[m.id]=b64(f);payload.traces[m.trace]=b64(tr)
}
const licenses=['LICENSE','native/upstream/LICENSE','models/LICENSE-PICO','models/LICENSE-ASCENT','models/LICENSE-AION','models/NOTICE-AION','node_modules/lucide/LICENSE','node_modules/@fontsource-variable/inter/LICENSE','node_modules/@fontsource/ibm-plex-mono/LICENSE','node_modules/fflate/LICENSE']
payload.training=JSON.parse(txt('benchmarks/training/extended/report.json'))
payload.notices=txt('src/simulation/pcg.js').split('*/')[0]+'*/\n'+licenses.map(f=>f+'\n'+txt(f)).join('\n\n')
for(const f of ['native/upstream/src/pico_runtime.c','native/upstream/src/pico_runtime.h','src/runtime/engine.js',...readdirSync('examples').map(n=>'examples/'+n),'docs/DEPLOY.md','docs/TRAINING.md','docs/API.md']){
 if(existsSync(f))payload.files[f.split('/').at(-1)]=txt(f)
}
const css=txt('src/ui/theme.css').replace('INTER64',b64('node_modules/@fontsource-variable/inter/files/inter-latin-wght-normal.woff2')).replace('MONO64',b64('node_modules/@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-500-normal.woff2'))
const js=await bundle('src/ui/app.js')
payload.revision=createHash('sha256').update(js+css+JSON.stringify(payload)).digest('hex')
const html=`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="#101319"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:; style-src 'unsafe-inline'; font-src data:; img-src data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'"><title>SONAPSE · PICO Studio</title><style>${css}</style></head><body><div id="root">Loading PICO Studio…</div><div id="toast" hidden role="status"></div><dialog id="dialog"></dialog><script>globalThis.PICO=${JSON.stringify(payload).replaceAll('<','\\u003c')};${js.replace(/<\x2fscript/gi,'<\\/script')}</script></body></html>`
mkdirSync('dist',{recursive:true})
write('dist/index.html',html);write('dist/SONAPSE-PICO-STUDIO.html',html)
write('dist/sw.js',`const name="pico-${payload.revision}",home=new URL('./index.html',location.href).href
self.oninstall=e=>e.waitUntil(caches.open(name).then(c=>c.add(home)).then(()=>self.skipWaiting()))
self.onactivate=e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith("pico-")&&k!==name).map(k=>caches.delete(k)))).then(()=>clients.claim()))
self.onfetch=e=>{if(e.request.mode==='navigate'&&[home,new URL('./',location.href).href].includes(e.request.url))e.respondWith(caches.open(name).then(c=>c.match(home)).then(r=>r||fetch(e.request)))}`)
write('dist/THIRD-PARTY.txt',payload.notices)
write('dist/SHA256SUMS',['index.html','SONAPSE-PICO-STUDIO.html','sw.js','THIRD-PARTY.txt'].map(f=>createHash('sha256').update(read('dist/'+f)).digest('hex')+'  '+f).join('\n')+'\n')
console.log(payload.revision,Buffer.byteLength(html),'bytes')
