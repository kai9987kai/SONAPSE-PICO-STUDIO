// Run at the repository root. Build outputs stay outside source and dist.
import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { spawnSync } from 'node:child_process'
import { join, resolve } from 'node:path'
import { header } from '../src/deployment/export.js'
import { open } from '../src/runtime/engine.js'
import { sha } from '../src/models/format.js'

const windows = process.platform === 'win32'
const mac = process.platform === 'darwin'
const executable = windows ? 'example.exe' : 'example'
const library = windows ? 'studio_pico.dll' : mac ? 'libstudio_pico.dylib' : 'libstudio_pico.so'
const python = process.env.PYTHON || (windows ? 'python' : 'python3')
const csc = windows && join(process.env.SystemRoot, 'Microsoft.NET/Framework64/v4.0.30319/csc.exe')
const manifest = JSON.parse(readFileSync('models/manifest.json'))
const output = resolve('native/build/examples')
mkdirSync(output, { recursive: true })
const wasm = readFileSync('wasm/pico.wasm')
function run(exe, args = []) {
  const result = spawnSync(exe, args, { encoding: 'utf8' })
  if (result.status !== 0) throw new Error(result.stderr || result.stdout || String(result.error))
  return result
}
const flags = ['-std=c99', '-O2', '-Inative/upstream/src']
const cc = (...args) => run(python, ['-m', 'ziglang', 'cc', ...flags, ...args])
const object = join(output, 'runtime.o')
const pic = windows ? [] : ['-fPIC']
cc(...pic, '-c', 'native/upstream/src/pico_runtime.c', '-o', object)
const report = {
  timestamp: new Date().toISOString(), runtime: manifest.repositories.C99[1], wasm: await sha(wasm),
  host: process.platform + '-' + process.arch, node: process.version,
  zig: run(python, ['-m', 'ziglang', 'version']).stdout.trim(),
  python: run(python, ['--version']).stdout.trim(), models: [],
  protocol: 'Two recurrent steps (zeros then ones) against ROM compact Wasm. Exact actions, maximum absolute logit error <= 1e-5. Compiler -std=c99 -O2.',
  limitations: 'Host ABI smoke only. Unity, mobile and embedded hardware unverified.',
}
for (const m of manifest.models) {
  const bytes = readFileSync(`models/${m.id}.pico`)
  assert.equal(await sha(bytes), m.sha)
  const dir = join(output, m.id)
  mkdirSync(dir, { recursive: true })
  const source = await header(bytes)
  writeFileSync(join(dir, 'model.h'), source)
  const common = ['-I' + dir, 'examples/pico_plugin.c', object, '-lm']
  cc(...common, '-DSTUDIO_NO_HEAP', 'examples/main.c', '-o', join(dir, executable))
  cc(...common, ...pic, '-DSTUDIO_BUILD_DLL', mac ? '-dynamiclib' : '-shared', '-o', join(dir, library))
  const engine = await open(wasm, bytes, { mode: 3, compact: true })
  const expected = [0, 1].map(t => engine.step(new Float32Array(engine.info.input).fill(t)))
  const verify = raw => {
    const lines = raw.trim().split(/\r?\n/)
    assert.equal(lines.length, expected.length)
    let maxError = 0
    for (const [i, line] of lines.entries()) {
      const [action, ...logits] = line.trim().split(/\s+/).map(Number)
      assert.equal(action, expected[i].action)
      assert.equal(logits.length, engine.info.output)
      for (const [j, y] of logits.entries()) maxError = Math.max(maxError, Math.abs(y - expected[i].logits[j]))
    }
    assert.ok(maxError <= 1e-5, `Unexpected logit difference ${maxError}`)
    return { maxError, raw: lines }
  }
  const native = run(join(dir, executable))
  const result = {
    id: m.id, sha256: m.sha, headerSHA256: await sha(source), memory: native.stderr.trim(),
    C99: verify(native.stdout), ctypes: verify(run(python, ['examples/run.py', join(dir, library)]).stdout),
  }
  if (csc && existsSync(csc)) {
    const app = join(dir, 'smoke.exe')
    run(csc, ['/nologo', '/platform:x64', '/define:STUDIO_TEST', '/out:' + app, resolve('examples/PicoController.cs')])
    result.csharp = verify(run(app).stdout)
  }
  report.models.push(result)
  console.log(m.id, result.memory, 'passed C99, ctypes' + (result.csharp ? ', C#' : ''))
}
writeFileSync('benchmarks/deploy.json', JSON.stringify(report, null, 2) + '\n')
