import { readFileSync as read, writeFileSync as write, mkdirSync } from 'node:fs'
import { spawnSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { basename } from 'node:path'
import os from 'node:os'
import { open } from '../src/runtime/engine.js'
import { inspect, sha, check, hex } from '../src/models/format.js'
import { trace, verify } from '../src/benchmarks/trace.js'
import { statistics, delta } from '../src/benchmarks/measure.js'

const arm64 = process.argv.includes('--arm64')
check(
  process.argv.slice(2).every((arg) => arg === '--arm64'),
  'Usage: node scripts/verify.mjs [--arm64]',
)
check(!arm64 || process.platform === 'win32', '--arm64 tests the Windows ARM64 CLI on Windows')
const manifest = JSON.parse(read('models/manifest.json'))
const pin = JSON.parse(read('native/pin.json'))
for (const [name, digest] of Object.entries(pin.sha256))
  check((await sha(read('native/upstream/' + name))) === digest, 'Vendored change ' + name)
const cli = 'native/build/pico_cli' + (arm64 ? '_arm64' : '') + (process.platform === 'win32' ? '.exe' : '')
function run(args, input) {
  const r = spawnSync(cli, args, { encoding: 'utf8', input })
  if (r.status !== 0 && !(args[0] === 'verify' && r.status === 2))
    throw Error(r.stderr || r.error || 'CLI failed')
  return r.stdout
}
function nativeStep(line, output) {
  const [action, ...logits] = line.trim().split(/\s+/).map(Number)
  check(
    Number.isInteger(action) &&
      action >= 0 &&
      action < output &&
      logits.length === output &&
      logits.every(Number.isFinite),
    'Invalid native step',
  )
  return { action, logits: Float32Array.from(logits) }
}
const files = ['wasm/pico.wasm', 'wasm/pico-simd.wasm']
const builds = await Promise.all(files.map((f) => WebAssembly.compile(read(f))))
const binaries = {},
  compiler = {}
for (const f of [...files, cli]) {
  const metadata = 'native/build/' + basename(f) + '.json'
  const record = JSON.parse(read(metadata))
  binaries[f] = await sha(read(f))
  check(
    record.sha256 === binaries[f] && record.scriptSHA256 === (await sha(read('scripts/compile.py'))),
    'Stale compiler receipt for ' + f + '. Rerun scripts/compile.py',
  )
  for (const [name, digest] of Object.entries(record.sources))
    check((await sha(read(name))) === digest, 'Recompile after changing ' + name)
  compiler[f] = record
}
const target = compiler[cli].target.split('-')[0]
const hostArch = (
  process.platform === 'win32'
    ? process.env.PROCESSOR_ARCHITEW6432 || process.env.PROCESSOR_ARCHITECTURE || process.arch
    : os.machine()
).toLowerCase()
const windowsArm = ['arm64', 'aarch64'].includes(hostArch) && process.platform === 'win32'
let peMachine = null
if (process.platform === 'win32') {
  const exe = read(cli),
    offset = exe.readUInt32LE(0x3c)
  check(exe.readUInt32LE(offset) === 0x4550, 'Invalid PE signature')
  peMachine = '0x' + exe.readUInt16LE(offset + 4).toString(16)
  if (target === 'x86_64' || target === 'aarch64')
    check(
      peMachine === (target === 'aarch64' ? '0xaa64' : '0x8664'),
      'Compiler target and PE machine disagree',
    )
}
const emulated = windowsArm && target === 'x86_64'
const report = {
  id: randomUUID(),
  date: new Date().toISOString(),
  node: process.version,
  os: os.platform() + ' ' + os.release(),
  cpu: os.cpus()[0].model,
  arch: process.arch,
  hostArch,
  runtime: pin.commit,
  compiler,
  binaries,
  cli: { path: cli, target, peMachine, version: run(['--version']).trim(), windowsX64Emulation: emulated },
  protocol:
    'Compare all PTRC steps to native C99 and each WASM module, resetting every episode. Compare each WASM module directly with the native first episode. Test PST2 transfer in both directions. Require zero action mismatches and maximum absolute logit and checkpoint state error <= 1e-5.',
  benchmark:
    'Upstream CLI synthetic fixed observation, warmup 10, 20 samples of 64 timed steps. Median and nearest-rank p95 over sample means in microseconds per step.',
  limitations:
    'One host. Node WASM uses a separate execution engine from the native CLI. Native file loading on Windows uses a copied buffer. ' +
    (emulated ? 'The x64 CLI ran under Windows emulation on ARM64.' : ''),
  reproduce: [
    'python scripts/compile.py',
    ...(arm64 ? ['python scripts/compile.py --arm64'] : []),
    'node scripts/verify.mjs' + (arm64 ? ' --arm64' : ''),
  ],
  models: manifest.models,
  rows: [],
  nativeBench: [],
  nativePlans: [],
}
check(report.cli.version === 'pico_runtime ' + pin.version, 'Unexpected CLI version')
mkdirSync('.work', { recursive: true })
const cp = '.work/' + basename(cli) + '.pst2'
const wasmCp = cp + '.wasm.pst2'
for (const m of manifest.models) {
  const model = 'models/' + m.id + '.pico',
    fixture = 'fixtures/' + m.trace + '.ptrc',
    b = new Uint8Array(read(model))
  const meta = await inspect(b, m.sha),
    tr = read(fixture)
  check((await sha(tr)) === m.traceSha, 'Trace digest')
  const ep = trace(tr, meta)
  for (const extra of [[], ['--rom']]) {
    report.nativePlans.push({ id: m.id, ...JSON.parse(run(['plan', model, ...extra, '--json'])) })
  }
  for (const mode of [0, 1, 2, 3])
    for (const compact of [false, true]) {
      const flags = [...[[], ['--packed'], ['--mmap'], ['--rom']][mode], ...(compact ? ['--compact'] : [])]
      const native = JSON.parse(run(['verify', model, fixture, ...flags, '--json']))
      check(
        native.model_sha256 === hex(b.subarray(-32)) &&
          native.steps === ep.reduce((n, s) => n + s.steps.length, 0) &&
          native.tolerance === 1e-5,
        'Native verification provenance',
      )
      const nativeFirst = run(
        ['run', model, ...flags, '--save-checkpoint', cp],
        ep[0].steps.map((s) => s.obs.join(' ')).join('\n') + '\n',
      )
        .trim()
        .split(/\r?\n/)
        .map((line, i) => {
          return { ...nativeStep(line, meta.output), obs: ep[0].steps[i].obs }
        })
      check(nativeFirst.length === ep[0].steps.length, 'Native episode length')
      const row = { id: m.id, mode, compact, native }
      for (const build of builds) {
        const e = await open(build, b, { mode, compact })
        const result = verify(e, ep),
          direct = verify(e, [{ seed: ep[0].seed, steps: nativeFirst }])
        const end = e.state(),
          first = ep[0].steps[0].obs
        write(wasmCp, e.checkpoint())
        const resumed = nativeStep(
          run(['run', model, ...flags, '--load-state', wasmCp], first.join(' ') + '\n'),
          meta.output,
        )
        const next = e.step(first)
        const resume = {
          actionMatch: resumed.action === next.action,
          maxError: delta(resumed.logits, next.logits),
        }
        e.restore(new Uint8Array(read(cp)))
        row[e.info.backend] = {
          ...result,
          directFirstEpisode: direct,
          nativeCheckpointMaxDelta: delta(end, e.state()),
          wasmToNative: resume,
          info: e.info,
        }
      }
      row.pass =
        native.status === 'PASS' &&
        [row.baseline, row.simd].every(
          (r) =>
            r.pass &&
            r.directFirstEpisode.pass &&
            r.nativeCheckpointMaxDelta <= 1e-5 &&
            r.wasmToNative.actionMatch &&
            r.wasmToNative.maxError <= 1e-5,
        )
      report.rows.push(row)
      if (['ascent', 'pico1'].includes(m.id)) {
        const bench = JSON.parse(
          run(['bench', model, ...flags, '--warmup', '10', '--iters', '64', '--samples', '20', '--json']),
        )
        const stats = statistics(bench.sorted_sample_us)
        check(
          bench.model_sha256 === native.model_sha256 &&
            bench.sorted_sample_us.length === 20 &&
            stats.median === bench.median_us &&
            stats.p95 === bench.p95_us,
          'Native timing summary does not match samples',
        )
        report.nativeBench.push({ id: m.id, ...bench })
      }
      console.log(m.id, mode, compact, row.pass, row.baseline.maxError, row.simd.maxError)
    }
}
report.passed = report.rows.filter((r) => r.pass).length
report.status = report.passed === manifest.models.length * 8 ? 'Verified' : 'Failed'
const out = arm64 ? 'benchmarks/parity-arm64.json' : 'benchmarks/parity.json'
write(out, JSON.stringify(report, null, 2) + '\n')
console.log(out, report.cli, report.passed + '/' + report.rows.length)
if (report.status === 'Failed') process.exitCode = 1
