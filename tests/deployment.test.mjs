import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync as read } from 'node:fs'
import { header } from '../src/deployment/export.js'
import { open } from '../src/runtime/engine.js'

test('C headers preserve every byte and match ROM compact workspace sizes', async () => {
  const wasm = read('wasm/pico.wasm')
  for (const { id, sha } of JSON.parse(read('models/manifest.json')).models) {
    const bytes = read('models/' + id + '.pico')
    const source = await header(bytes)
    assert.ok(source.includes(sha))
    assert.deepEqual(Buffer.from(source.match(/0x[0-9a-f]{2}/g).map(Number)), bytes)
    const { info } = await open(wasm, bytes, { mode: 3, compact: true })
    const get = name => Number(source.match(new RegExp('#define STUDIO_' + name + ' ([0-9]+)'))[1])
    assert.equal(get('INPUT'), info.input)
    assert.equal(get('OUTPUT'), info.output)
    assert.equal(get('STATE'), info.hidden)
    assert.equal(get('SCRATCH') * 4, info.scratchBytes)
    bytes[bytes.length - 1] ^= 1
    await assert.rejects(() => header(bytes), /checksum/)
  }
})
