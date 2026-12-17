/*!
 * SeedSequence and PCG64 algorithm references
 * Copyright 2014 Melissa O'Neill <oneill@pcg-random.org>
 * Copyright (c) 2015 Melissa E. O'Neill
 * Copyright (c) 2019 NumPy Developers
 *
 * The MIT License (MIT)
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
// Single uint32 seed, four-word pool, PCG XSL RR 128/64. See docs/NAVIGATION.md
// for the exact NumPy variant and reference trajectory tests.
const u64 = value => BigInt.asUintN(64, value)
const u128 = value => BigInt.asUintN(128, value)
const multiplier = 47026247687942121848144207491837523525n

function seedWords(seed) {
  let factor = 0x43b0d7e5
  const mix = (v, m) => {
    v ^= factor
    factor = Math.imul(factor, m)
    const x = Math.imul(v, factor)
    return (x ^ (x >>> 16)) >>> 0
  }
  const absorb = v => mix(v, 0x931e8875)
  const pool = [seed, 0, 0, 0].map(absorb)
  for (let i = 0; i < 4; ++i) {
    for (let j = 0; j < 4; ++j) {
      if (i === j) continue
      const v = Math.imul(0xca01f9dd, pool[j]) - Math.imul(0x4973f715, absorb(pool[i]))
      pool[j] = v ^ (v >>> 16)
    }
  }
  factor = 0x8b51f9dd
  const words = [...pool, ...pool].map(v => BigInt(mix(v, 0x58f38ded)))
  const pair = i => words[i] | (words[i + 1] << 32n)
  return [(pair(0) << 64n) | pair(2), (pair(4) << 64n) | pair(6)]
}

export class PCG {
  constructor(seed) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw Error('Expected a uint32 seed')
    const [initial, stream] = seedWords(seed)
    this.increment = u128(2n * stream + 1n)
    this.state = u128((initial + this.increment) * multiplier + this.increment)
    this.pending = null
  }

  raw() {
    this.state = u128(this.state * multiplier + this.increment)
    const word = u64(this.state ^ (this.state >> 64n))
    const shift = this.state >> 122n
    return u64((word >> shift) | (word << (64n - shift)))
  }

  random() {
    return Number(this.raw() >> 11n) / 2 ** 53
  }

  next32() {
    if (this.pending !== null) {
      const value = this.pending
      this.pending = null
      return value
    }
    const value = this.raw()
    this.pending = Number(value >> 32n)
    return Number(value & 0xffffffffn)
  }

  // Lemire's bounded integer sampler. At most 4096 cells, so product fits
  // exactly within the JavaScript number mantissa.
  below(n) {
    if (n === 1) return 0
    let product
    do product = this.next32() * n
    while ((product >>> 0) < 2 ** 32 % n)
    return Math.floor(product / 2 ** 32)
  }

  // Floyd sampling followed by a Fisher-Yates shuffle (replace=false).
  choose(n, k) {
    const chosen = new Set()
    for (let i = n - k; i < n; ++i) {
      const pick = this.below(i + 1)
      chosen.add(chosen.has(pick) ? i : pick)
    }
    const order = [...chosen]
    for (let i = k - 1; i > 0; --i) {
      const j = this.below(i + 1)
      ;[order[i], order[j]] = [order[j], order[i]]
    }
    return order
  }
}
