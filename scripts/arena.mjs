import { readFileSync as file, writeFileSync } from 'node:fs'
import { cpus, platform, release, arch } from 'node:os'
import { createHash, randomUUID } from 'node:crypto'
import { open } from '../src/runtime/engine.js'
import { paired, benchmarkPopulation } from '../src/simulation/navigation.js'

const wasm = file('wasm/pico.wasm')
const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const manifest = JSON.parse(file('models/manifest.json'))
const dataset = {
  id: 'PICO-grid-validation-v1', size: 13, food: 5, wall: .18, limit: 60, motion: 'grid',
  task: 'solo', seed: 1500000, episodes: 64, noise: .05,
  adapterSHA256: sha(file('src/simulation/navigation.js')), pcgSHA256: sha(file('src/simulation/pcg.js')),
}
const output = {
  id: randomUUID(), timestamp: new Date().toISOString(), status: 'Preliminary',
  environment: { node: process.version, os: platform(), release: release(), arch: arch(), cpu: cpus()[0]?.model },
  runtime: { commit: manifest.repositories.C99[1], wasmSHA256: sha(wasm), engineSHA256: sha(file('src/runtime/engine.js')) },
  reproduce: 'node scripts/arena.mjs', dataset, datasetRecipeSHA256: sha(JSON.stringify(dataset)),
  protocol: 'Paired closed-loop seeds, clean baseline vs independent 5% bit flips on each of 50 sensors. Each episode starts from zero state. Raw actions per arm below.',
  population: { size: 41, seed: 1500000, food: 64, limit: 32, task: 'team', noise: 0, warmups: 1, repeats: 5 },
  limitations: 'Synthetic validation layouts, single checkpoint per policy, no confidence bounds on generalization. Team timings include sensing, inference and physics on one worker thread, excluding layout creation, rendering and messaging. Overlapping agents allowed. Timing varies by host load.',
  runs: [],
}
for (const id of ['pico1', 'ascent', 'micro']) {
  const model = file(`models/${id}.pico`)
  const sha256 = sha(model)
  if (manifest.models.find(m => m.id === id).sha !== sha256) throw Error('Unexpected model checksum')
  const engine = await open(wasm, model, { mode: 0, compact: true, sessions: 32 })
  const result = paired(engine, dataset)
  const population = []
  for (const count of [1, 8, 32]) {
    const measure = () => benchmarkPopulation(engine, { ...output.population, count })
    measure()
    const samples = Array.from({ length: output.population.repeats }, measure)
    const median = samples.map(s => s.callsPerSecond).sort((a, b) => a - b)[2]
    population.push({ count, median, samples })
  }
  console.log(id, result.baseline.successRate, result.modified.successRate, population.map(p => Math.round(p.median)))
  output.runs.push({ id, sha256, info: engine.info, result, population })
}
writeFileSync('benchmarks/navigation.json', JSON.stringify(output, (key, value) =>
  key === 'actions' ? value.join('') : value, 2) + '\n')
