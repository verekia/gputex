// EAC R11 (unsigned) reference encoder + decoder. CPU implementation.
//
// EAC R11 compresses 16 single-channel values into 8 bytes (big-endian bit
// order):
//   • byte 0     : base codeword
//   • byte 1     : multiplier (high nibble) | modifier table (low nibble)
//   • bytes 2..7 : 16 × 3-bit modifier indices, pixel 0 in the top 3 bits
//
// Decode, in 11-bit units:
//   value = clamp(base·8 + 4 + modifier·M, 0, 2047)
// with M = multiplier·8, or 1 when the multiplier is 0 (an eighth of the
// multiplier-1 step: fine precision for nearly flat blocks). The sampler
// returns value / 2047.
//
// Texel order on the wire is COLUMN-major: texel (x, y) is pixel x·4 + y.
// This module's public API uses the same ROW-major [0, 1] layout as the
// other `_ref` modules; the wire mapping is internal.
//
// QUALITY LEVELS
//   'fast' (default): the CPU mirror of eac_r11.wgsl, in the same exact
//     integer arithmetic — the GPU output matches it byte for byte.
//     Targets T = round(v·2047); the block's 8-bit span and its shape (mean
//     distance from the mid-range) pick three (table, multiplier rule,
//     phase) candidates from a fitted table; each is scored, and its signed
//     residual sum gives the base step that zeroes the mean residual and the
//     error that step leaves. The best prediction wins, at its stepped base.
//     eac_r11_fast_f16.wgsl documents the details.
//   'high': exhaustive — every table × every multiplier × a window of base
//     codewords around the mid-range, decode-exact errors — and finally the
//     'fast' result, keeping whichever decodes with lower error. That makes
//     'high' ≤ 'fast' per block by construction, so it bounds what a wider
//     search buys.

/** 16-value input, row-major, each in [0, 1]. */
export type EACR11Values = Readonly<ArrayLike<number>>

/** Exactly 8 bytes of EAC R11 block data. */
export type EACR11Block = Uint8Array

export type EACR11Quality = 'fast' | 'high'

// Modifier tables (Khronos Data Format Specification, ETC2/EAC section).
// Every table is symmetric about −½: entries 0..3 are −(p + 1) for the
// positive entries p at 4..7.
const MODIFIERS: readonly (readonly number[])[] = [
  [-3, -6, -9, -15, 2, 5, 8, 14],
  [-3, -7, -10, -13, 2, 6, 9, 12],
  [-2, -5, -8, -13, 1, 4, 7, 12],
  [-2, -4, -6, -13, 1, 3, 5, 12],
  [-3, -6, -8, -12, 2, 5, 7, 11],
  [-3, -7, -9, -11, 2, 6, 8, 10],
  [-4, -7, -8, -11, 3, 6, 7, 10],
  [-3, -5, -8, -11, 2, 4, 7, 10],
  [-2, -6, -8, -10, 1, 5, 7, 9],
  [-2, -5, -8, -10, 1, 4, 7, 9],
  [-2, -4, -8, -10, 1, 3, 7, 9],
  [-2, -5, -7, -10, 1, 4, 6, 9],
  [-3, -4, -7, -10, 2, 3, 6, 9],
  [-1, -2, -3, -10, 0, 1, 2, 9],
  [-4, -6, -8, -9, 3, 5, 7, 8],
  [-3, -5, -7, -9, 2, 4, 6, 8],
]

// (Span, shape) → three picks of 9 bits, low first: table in bits 0..3, rule
// in bits 4..5 (0..2 = covering multiplier − 1, + 0, + 1; 3 = multiplier 0),
// phase code k in bits 6..8 (the centre starts (3k − 9) / 2 half-multipliers
// off the mid-range). Index = span bucket · 4 + shape bucket. Span bucket:
// the exponent and top three mantissa bits of span + 8, i.e. every span below
// 8, then 8 buckets per octave, the last one for 248 and up. Shape bucket:
// floor(4 · Σ|2T − (min + max)| / (16 · span + 1)) — 0..1 for blocks that sit
// near their mid-range, 3 for two-level ones. Must stay identical to the
// copies in eac_r11.wgsl, eac_r11_fast_f16.wgsl and
// webgl/glsl/eac_r11.frag.glsl.
const SHAPE_BUCKETS = 4
const CANDIDATES: readonly number[] = [
  0x301e6fd, 0x301e6fd, 0x4c39839, 0x4c39839, 0x3356f3b, 0x3d19b3b, 0x335f6f4, 0x5c19a39, 0x3c59b3b, 0x3c59afb,
  0x4ed9ab2, 0x0e19ab1, 0x4c19abb, 0x3c59b30, 0x3c59b30, 0x4c59ab0, 0x4c59af0, 0x5cd9ab0, 0x0c3e0cd, 0x4c560cd,
  0x23660cd, 0x23660cd, 0x23660cd, 0x23560cd, 0x3c11acd, 0x3b51acd, 0x4351acd, 0x30ddacd, 0x4b55acd, 0x2b65acd,
  0x30ddacd, 0x2b59b83, 0x4b59aed, 0x2b65aed, 0x4b55a83, 0x62586ed, 0x2b586ed, 0x10d86ed, 0x10d86ed, 0x32d86ed,
  0x3b696cb, 0x3b716c3, 0x22d96c3, 0x3b51ecb, 0x62d864b, 0x32c978b, 0x43d978b, 0x32d9f4b, 0x22c174b, 0x32a164b,
  0x02d9f4b, 0x3259f4b, 0x335964b, 0x22e92c9, 0x32d9509, 0x32a10c9, 0x0099acb, 0x60804c9, 0x3318ec9, 0x21404c9,
  0x2099702, 0x6098402, 0x00882c7, 0x31d8a81, 0x50980c2, 0x30d82c2, 0x31184c1, 0x30b00c1, 0x16d84c0, 0x56d84c0,
  0x47d82c0, 0x47d825e, 0x5a536c0, 0x055805b, 0x301bf5b, 0x364b6df, 0x1a6369b, 0x1a532db, 0x36cb2d9, 0x461bcd9,
  0x269a8db, 0x369aadb, 0x355aed9, 0x35db2d5, 0x36da8d2, 0x34b24d4, 0x354a2d7, 0x545aa9f, 0x165a8d2, 0x16da2d2,
  0x351a35b, 0x351bcd1, 0x26632d2, 0x46532d2, 0x465a299, 0x379a319, 0x34a3299, 0x265a0d9, 0x265a0d9, 0x369aad8,
  0x269a4db, 0x3513319, 0x35132d7, 0x351ab51, 0x37632d2, 0x351b2d2, 0x37da4d9, 0x461bcd1, 0x341bad2, 0x341b2d2,
  0x37cd2d9, 0x341bcd5, 0x341bad2, 0x269a0db, 0x35d32d8, 0x341bd18, 0x341bad2, 0x361aed2, 0x245a6d9, 0x345b4de,
  0x465bad2, 0x34db2d2, 0x35da4d9, 0x365bcd7, 0x36dbad2, 0x375a4d9, 0x25ed6d9, 0x255bcd9, 0x365bad2, 0x375b2d2,
  0x349b2d1, 0x379b2d1, 0x365bad2, 0x375b2d2, 0x5ad92d9, 0x355aed9, 0x365bad2, 0x309b6d2, 0x34996d9, 0x355a8d9,
  0x365bad2, 0x375b2d2, 0x465b691, 0x364ccd2, 0x36dbad2, 0x375b2d2, 0x329a2d9, 0x4b9b261, 0x4a5bad2, 0x375b2d2,
  0x325a4d9, 0x349aad9, 0x309bad2, 0x375b2d2, 0x24992d9, 0x455bcd9, 0x309bad2, 0x375b2d2, 0x341a4d9, 0x349b2df,
  0x549bad2, 0x3b5b2d2, 0x37da4d9, 0x349a0d1,
]

function clampInt(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v
}

/** Decoded 11-bit value of one modifier index. */
function decode11(base: number, multiplier: number, table: number, index: number): number {
  const m = MODIFIERS[table]![index]!
  return clampInt(base * 8 + 4 + (multiplier ? m * multiplier * 8 : m), 0, 2047)
}

function spanBucket(s8: number): number {
  const octave = 31 - Math.clz32(s8 + 8) // 3..8
  return (octave - 3) * 8 + (((s8 + 8) >> (octave - 3)) & 7)
}

/** One 9-bit pick of a CANDIDATES entry. */
function decodePick(entry: number, i: number): { table: number; rule: number; phase: number } {
  const c = (entry >> (9 * i)) & 511
  return { table: c & 15, rule: (c >> 4) & 3, phase: c >> 6 }
}

/** Palette geometry in doubled 11-bit units (so multiplier 0 stays integral). */
function palette(table: number, multiplier: number, base: number) {
  const halfM2 = multiplier ? 8 * multiplier : 1 // 2 · (M / 2)
  const centre2 = 16 * base + 8 - halfM2 // 2 · centre
  const mods = MODIFIERS[table]!
  const m = [0, 1, 2, 3].map(i => (2 * mods[4 + i]! + 1) * halfM2)
  return { centre2, m, limitPos: 2 * 2047 - centre2, limitNeg: centre2 }
}

interface Score {
  /** Squared error ×4 with the nearest magnitude per texel. */
  error: number
  /** Signed residual sum ×2. */
  residual: number
}

/**
 * Score one (table, multiplier, base) against 11-bit targets. Mirrors the
 * shader: each texel takes the magnitude whose threshold interval holds its
 * distance from the palette centre — thresholds are the midpoints of
 * neighbouring magnitudes. The decoder's clamp to [0, 2047] is ignored.
 */
function scoreCandidate(targets: ArrayLike<number>, table: number, multiplier: number, base: number): Score {
  const { centre2, m } = palette(table, multiplier, base)
  let error = 0
  let residual = 0
  for (let p = 0; p < 16; p++) {
    const d = 2 * targets[p]! - centre2
    const pos = d >= 0
    const a = Math.abs(d)
    let level = m[0]!
    if (a > (m[0]! + m[1]!) / 2) level = m[1]!
    if (a > (m[1]! + m[2]!) / 2) level = m[2]!
    if (a > (m[2]! + m[3]!) / 2) level = m[3]!
    const r = a - level
    error += r * r
    residual += pos ? r : -r
  }
  return { error, residual }
}

/**
 * Wire indices of the nearest palette entry per texel: the number of
 * thresholds below the texel's distance, with the outermost magnitude clamped
 * to the [0, 2047] range on the texel's side. Mirrors the shader's index pass.
 */
function nearestIndices(
  targets: ArrayLike<number>,
  table: number,
  multiplier: number,
  base: number,
  indices: Uint8Array,
): void {
  const { centre2, m, limitPos, limitNeg } = palette(table, multiplier, base)
  for (let p = 0; p < 16; p++) {
    const d = 2 * targets[p]! - centre2
    const pos = d >= 0
    const a = Math.abs(d)
    const outer = Math.min(m[3]!, pos ? limitPos : limitNeg)
    let index = pos ? 4 : 0
    if (a > (m[0]! + m[1]!) / 2) index++
    if (a > (m[1]! + m[2]!) / 2) index++
    if (a > (m[2]! + outer) / 2) index++
    indices[p] = index
  }
}

/** Decode-exact squared error (11-bit units) with free nearest-index choice. */
function exactError(
  targets: ArrayLike<number>,
  table: number,
  multiplier: number,
  base: number,
  limit: number,
): number {
  let err = 0
  for (let p = 0; p < 16 && err < limit; p++) {
    let best = Infinity
    for (let i = 0; i < 8; i++) {
      const d = decode11(base, multiplier, table, i) - targets[p]!
      if (d * d < best) best = d * d
    }
    err += best
  }
  return err
}

interface Choice {
  table: number
  multiplier: number
  base: number
}

/** The shader's search: three (span, shape)-picked candidates, base stepped analytically. */
function searchFast(targets: ArrayLike<number>, tmin: number, tmax: number): Choice {
  const h2 = tmax - tmin
  const mid2 = tmin + tmax
  const s8 = Math.floor((h2 * 255) / 2047 + 0.5)
  let spread = 0
  for (let p = 0; p < 16; p++) spread += Math.abs(2 * targets[p]! - mid2)
  const shape = Math.floor((SHAPE_BUCKETS * spread) / (16 * h2 + 1))
  const entry = CANDIDATES[spanBucket(s8) * SHAPE_BUCKETS + shape]!
  let best = Infinity
  let choice: Choice = { table: 0, multiplier: 0, base: 0 }
  for (let i = 0; i < 3; i++) {
    const { table, rule, phase } = decodePick(entry, i)
    const divisor = 8 * (2 * MODIFIERS[table]![7]! + 1)
    const cover = Math.max(Math.floor((h2 + divisor / 2) / divisor), 1)
    const multiplier = rule === 3 ? 0 : clampInt(cover + rule - 1, 1, 15)
    const halfM2 = multiplier ? 8 * multiplier : 1 // 2 · (M / 2)
    const base = clampInt((2 * mid2 + halfM2 * (3 * phase - 7)) >> 5, 0, 255)
    const { error, residual } = scoreCandidate(targets, table, multiplier, base)
    // Base step round(mean residual / 8) and the error it leaves with the
    // texels' magnitudes unchanged (×4, like `error`).
    const stepped = clampInt(base + Math.floor((residual + 128) / 256), 0, 255)
    const step = stepped - base
    const predicted = error - 32 * step * residual + 4096 * step * step
    if (predicted < best) {
      best = predicted
      choice = { table, multiplier, base: stepped }
    }
  }
  return choice
}

/** Exhaustive search, seeded with the fast result so it can only improve. */
function searchHigh(targets: ArrayLike<number>, tmin: number, tmax: number): Choice {
  let choice = searchFast(targets, tmin, tmax)
  let best = exactError(targets, choice.table, choice.multiplier, choice.base, Infinity)
  const mid = (tmin + tmax) / 2
  for (let table = 0; table < 16; table++) {
    for (let multiplier = 0; multiplier < 16; multiplier++) {
      const step = multiplier ? multiplier * 8 : 1
      const b0 = Math.floor((mid - 4 + step / 2) / 8 + 0.5)
      const window = 3 + multiplier
      for (let base = Math.max(0, b0 - window); base <= Math.min(255, b0 + window); base++) {
        const e = exactError(targets, table, multiplier, base, best)
        if (e < best) {
          best = e
          choice = { table, multiplier, base }
        }
      }
    }
  }
  return choice
}

/**
 * Encode 16 single-channel values in [0, 1] (row-major) into an 8-byte EAC
 * R11 block.
 */
export function encodeEACR11Block(
  values: EACR11Values,
  { quality = 'fast' }: { quality?: EACR11Quality } = {},
): EACR11Block {
  if (values.length !== 16) {
    throw new Error(`encodeEACR11Block: expected 16 values, got ${values.length}`)
  }
  // 11-bit targets in WIRE (column-major) order.
  const targets = new Int32Array(16)
  let tmin = 2047
  let tmax = 0
  for (let x = 0; x < 4; x++) {
    for (let y = 0; y < 4; y++) {
      const t = clampInt(Math.floor(values[y * 4 + x]! * 2047 + 0.5), 0, 2047)
      targets[x * 4 + y] = t
      if (t < tmin) tmin = t
      if (t > tmax) tmax = t
    }
  }

  const { table, multiplier, base } =
    quality === 'high' ? searchHigh(targets, tmin, tmax) : searchFast(targets, tmin, tmax)

  const indices = new Uint8Array(16)
  if (quality === 'high') {
    // Free nearest-index choice against the decoded palette.
    for (let p = 0; p < 16; p++) {
      let best = Infinity
      for (let i = 0; i < 8; i++) {
        const d = Math.abs(decode11(base, multiplier, table, i) - targets[p]!)
        if (d < best) {
          best = d
          indices[p] = i
        }
      }
    }
  } else {
    nearestIndices(targets, table, multiplier, base, indices)
  }

  const out = new Uint8Array(8)
  out[0] = base
  out[1] = (multiplier << 4) | table
  let bits = 0n
  for (let p = 0; p < 16; p++) bits |= BigInt(indices[p]!) << BigInt(45 - 3 * p)
  for (let i = 0; i < 6; i++) out[2 + i] = Number((bits >> BigInt(40 - 8 * i)) & 0xffn)
  return out
}

/** Decode an 8-byte EAC R11 block to 16 normalized [0, 1] values, row-major. */
export function decodeEACR11Block(block: EACR11Block): Float32Array {
  if (block.length !== 8) {
    throw new Error(`decodeEACR11Block: expected 8 bytes, got ${block.length}`)
  }
  const base = block[0]!
  const multiplier = block[1]! >> 4
  const table = block[1]! & 15
  let bits = 0n
  for (let i = 0; i < 6; i++) bits |= BigInt(block[2 + i]!) << BigInt(40 - 8 * i)
  const out = new Float32Array(16)
  for (let p = 0; p < 16; p++) {
    const index = Number((bits >> BigInt(45 - 3 * p)) & 7n)
    // Wire pixel p = x·4 + y → row-major y·4 + x.
    out[(p & 3) * 4 + (p >> 2)] = decode11(base, multiplier, table, index) / 2047
  }
  return out
}

// Exposed for tests.
export const _internal = {
  MODIFIERS,
  CANDIDATES,
  SHAPE_BUCKETS,
  decode11,
  decodePick,
  spanBucket,
}
