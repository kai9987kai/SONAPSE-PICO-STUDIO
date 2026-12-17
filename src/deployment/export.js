import { inspect } from '../models/format.js'

// ROM and compact workspace counts for runtime 1.9.0. studio_init() compares
// these against the upstream static planner before opening even one session.
export async function header(bytes) {
  const { header: { tensors, model }, input, output, hidden, sha } = await inspect(bytes)
  const biases = new Set(['b_ih', 'b_hh', 'b_in', 'head_b'])
  const vectors = tensors.reduce((n, t) => n + (t.shape[0] === 1 && !biases.has(t.name) ? t.shape[1] : 0), 0)
  const tile = Math.max(1, Math.min(8, Math.floor(hidden / 8)))
  const scratch = Math.max(output, model.kind === 'gru' ? hidden + 6 * tile : 2 * hidden + 2 * tile)
  // No names, metadata, paths or other text from the imported artifact.
  const lines = [`/* SONAPSE-PICO v1. File SHA-256 ${sha} */
#ifndef STUDIO_MODEL_H
#define STUDIO_MODEL_H
#include <stdint.h>
#define STUDIO_INPUT ${input}
#define STUDIO_OUTPUT ${output}
#define STUDIO_STATE ${hidden}
#define STUDIO_SCRATCH ${scratch}
#define STUDIO_TENSORS ${tensors.length}
#define STUDIO_EDGES ${model.kind === 'gru' ? 0 : model.edges.length}
#define STUDIO_VECTORS ${vectors}
#define STUDIO_FILE_BYTES ${bytes.length}
#ifdef STUDIO_DEFINE_MODEL
static const uint8_t studio_file[STUDIO_FILE_BYTES] = {`]
  const code = Array.from({ length: 256 }, (_, i) => '0x' + i.toString(16).padStart(2, '0') + ',')
  for (let i = 0; i < bytes.length; i += 24) {
    let line = '  '
    for (let j = i; j < Math.min(i + 24, bytes.length); ++j) line += code[bytes[j]]
    lines.push(line)
  }
  lines.push('};', '#endif', '#endif', '')
  return lines.join('\n')
}
