// Offline cross-runtime check for a training job's final, decoded student.
import { readFileSync as read } from 'node:fs'
import { join } from 'node:path'
import { spawnSync } from 'node:child_process'
import { inspect, sha, check } from '../src/models/format.js'
import { open } from '../src/runtime/engine.js'
import { trace, verify } from '../src/benchmarks/trace.js'

const folder = process.argv[2]
if (!folder) throw Error('Usage: node python/verify-export.mjs runs/student')
const job = JSON.parse(read(join(folder, 'report.json')))
const modelPath = join(folder, 'student.pico')
const tracePath = join(folder, 'student.ptrc')
const bytes = new Uint8Array(read(modelPath))
const meta = await inspect(bytes, job.models.student.sha256)
const fixture = read(tracePath)
check(await sha(fixture) === job.studentTraceSha256, 'Student PTRC integrity failure')
const episodes = trace(fixture, meta)
const cli = 'native/build/pico_cli' + (process.platform === 'win32' ? '.exe' : '')
const binaries = [cli, 'wasm/pico.wasm', 'wasm/pico-simd.wasm']
const runtime = JSON.parse(read('native/pin.json')).commit
check(runtime === job.nativeTargetRevision, 'Runtime revision differs from training target')
const report = {
  id: job.id,
  runtime,
  model: meta.sha,
  trace: job.studentTraceSha256,
  tolerance: 1e-5,
  binaries: {},
  rows: []
}
for (const path of binaries) report.binaries[path] = await sha(read(path))
const modules = await Promise.all(binaries.slice(1).map(path => WebAssembly.compile(read(path))))
for (const [mode, flags] of [[], ['--packed'], ['--mmap'], ['--rom']].entries()) {
  for (const compact of [false, true]) {
    const result = spawnSync(cli, [
      'verify', modelPath, tracePath, ...flags, ...(compact ? ['--compact'] : []), '--json'
    ], { encoding: 'utf8' })
    if (!result.stdout) throw result.error || Error(result.stderr)
    const native = JSON.parse(result.stdout)
    const row = { mode, compact, native }
    for (const module of modules) {
      const engine = await open(module, bytes, { mode, compact })
      row[engine.info.backend] = verify(engine, episodes)
    }
    row.pass = result.status === 0 && native.status === 'PASS' && native.max_logit_err <= 1e-5 &&
      native.steps === native.action_matches &&
      [row.baseline, row.simd].every(r => r.pass && r.steps === native.steps)
    report.rows.push(row)
  }
}
console.log(JSON.stringify(report, null, 2))
if (!report.rows.every(r => r.pass)) process.exitCode = 1
