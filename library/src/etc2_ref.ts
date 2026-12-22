// ETC2 RGB8 reference encoder + decoder. CPU implementation.
//
// ETC2 RGB8 compresses a 4×4 RGB block into 8 bytes (big-endian bit order:
// byte 0 holds bits 63..56). Five block modes share the 64 bits:
//
//   • individual (ETC1, diffbit=0): two subblocks (2×4 or 4×2, per the flip
//     bit), each with a 4-bit-per-channel base colour and a 3-bit modifier
//     table; every texel adds one of the table's 4 scalar modifiers to its
//     subblock base (a luma shift), selected by a 2-bit index.
//   • differential (ETC1, diffbit=1): same, but base 1 is 5 bits/channel and
//     base 2 is base 1 + a 3-bit two's-complement delta per channel.
//   • T / H (ETC2): 4-colour paint palettes for blocks with two distinct
//     colours, signalled by driving the differential R (T) or G (H) sum out
//     of [0, 31].
//   • planar (ETC2): three RGB corner colours (O, H, V) define a colour
//     gradient over the block, signalled by driving the differential B sum
//     out of range. The mode that makes ETC2 usable on smooth content.
//
// Texel order on the wire is COLUMN-major: texel (x, y) — x = column — is
// index x·4+y, its 2-bit modifier index split across the low word's halves
// (LSB at bit x·4+y, MSB at bit 16+x·4+y). This module's public API uses the
// same channel-interleaved ROW-major [0, 1] layout as the other `_ref`
// modules; the wire mapping is internal.
//
// QUALITY LEVELS
//   'fast' (default): the CPU mirror of etc2.wgsl — closed-form error
//     estimates in the luma-deviation domain for a planar fit and for one
//     flip of ETC1 (two bases and three tables per subblock), then T and H
//     mode for the blocks neither fits. etc2_fast_f16.wgsl documents the
//     derivations.
//   'high': exhaustive for the ETC1 modes — both flips, BOTH differential
//     (delta clamped into range) and individual bases, full 8-table ×
//     4-modifier search with decode-exact clamped errors, up to 4
//     exact-accepted refit rounds — plus a planar fit polished by ±1
//     coordinate descent, and finally the 'fast' result, keeping whichever
//     decodes with lower error. That last step is where its T and H blocks
//     come from, and it makes 'high' ≤ 'fast' per block BY CONSTRUCTION,
//     which is what lets the GPU suite gate the shader against it.
//
// The decoder handles all five modes.
//
// Rounding differs between the f16, f32 and f64 versions of the estimates,
// so near-ties can resolve differently and the blocks are not byte for byte
// the shader's; the error over an image agrees to ~0.02 dB.

/** 48-value input: 16 RGB triplets, channel-interleaved, row-major, each in [0, 1]. */
export type ETC2Pixels = Readonly<ArrayLike<number>>

/** Exactly 8 bytes of ETC2 RGB8 block data. */
export type ETC2Block = Uint8Array

export type ETC2Quality = 'fast' | 'high'

export type ETC2Mode = 'individual' | 'differential' | 'T' | 'H' | 'planar'

// The 8 ETC1 modifier tables in WIRE index order: index 0 = small positive,
// 1 = large positive, 2 = small negative, 3 = large negative.
const MODIFIERS: readonly (readonly [number, number, number, number])[] = [
  [2, 8, -2, -8],
  [5, 17, -5, -17],
  [9, 29, -9, -29],
  [13, 42, -13, -42],
  [18, 60, -18, -60],
  [24, 80, -24, -80],
  [33, 106, -33, -106],
  [47, 183, -47, -183],
]

// T/H paint-colour distance table (3-bit index).
const TH_DISTANCES: readonly number[] = [3, 6, 11, 16, 23, 32, 41, 64]

const clamp255 = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : v)

// Bit-replication extensions to 8 bits — what the hardware decoder applies.
const extend4 = (x: number): number => (x << 4) | x
const extend5 = (x: number): number => (x << 3) | (x >> 2)
const extend6 = (x: number): number => (x << 2) | (x >> 4)
const extend7 = (x: number): number => (x << 1) | (x >> 6)

// Round-to-nearest quantisation of a 0..255 value into an n-bit code.
const quant = (v: number, maxCode: number): number => {
  const q = Math.floor((v * maxCode) / 255 + 0.5)
  return q < 0 ? 0 : q > maxCode ? maxCode : q
}

/** 3-bit two's complement → signed. */
const signed3 = (bits: number): number => (bits > 3 ? bits - 8 : bits)

// -------------------------------------------------------------------------
// Subblock geometry
// -------------------------------------------------------------------------
//
// Row-major texel indices (k = y·4+x) of subblock `sb` for a flip value.
// flip=0 splits into left/right 2×4 halves (by column), flip=1 into
// top/bottom 4×2 halves (by row). Table/base 1 always covers subblock 0.
function subblockTexels(flip: number, sb: number): number[] {
  const out: number[] = []
  for (let k = 0; k < 16; k++) {
    const x = k & 3
    const y = k >> 2
    const inSb1 = flip === 0 ? x >= 2 : y >= 2
    if ((inSb1 ? 1 : 0) === sb) out.push(k)
  }
  return out
}

const SUBBLOCKS: readonly (readonly number[])[][] = [
  [subblockTexels(0, 0), subblockTexels(0, 1)],
  [subblockTexels(1, 0), subblockTexels(1, 1)],
]

// -------------------------------------------------------------------------
// ETC1-family search (individual + differential)
// -------------------------------------------------------------------------

interface SubblockFit {
  table: number
  /** Wire 2-bit index per texel of the subblock, in `texels` order. */
  indices: Uint8Array
  err: number
  /** Sum of the chosen scalar modifiers — feeds the base-colour refit. */
  modSum: number
}

/**
 * For one subblock and a decoded (8-bit) base colour, pick the modifier
 * table and per-texel indices minimising squared error. Exhaustive over the
 * 8 tables × 4 modifiers; error accumulated with decode-exact clamping.
 */
function fitSubblock(px: Int32Array, texels: readonly number[], base: readonly number[]): SubblockFit {
  const best: SubblockFit = {
    table: 0,
    indices: new Uint8Array(8),
    err: Infinity,
    modSum: 0,
  }
  const idx = new Uint8Array(8)
  for (let t = 0; t < 8; t++) {
    const mods = MODIFIERS[t]!
    let err = 0
    let modSum = 0
    for (let i = 0; i < texels.length; i++) {
      const k = texels[i]!
      const r = px[k * 3]!
      const g = px[k * 3 + 1]!
      const b = px[k * 3 + 2]!
      let bestJ = 0
      let bestD = Infinity
      let bestM = 0
      for (let j = 0; j < 4; j++) {
        const m = mods[j]!
        const dr = clamp255(base[0]! + m) - r
        const dg = clamp255(base[1]! + m) - g
        const db = clamp255(base[2]! + m) - b
        const d = dr * dr + dg * dg + db * db
        if (d < bestD) {
          bestD = d
          bestJ = j
          bestM = m
        }
      }
      idx[i] = bestJ
      err += bestD
      modSum += bestM
    }
    if (err < best.err) {
      best.table = t
      best.indices.set(idx)
      best.err = err
      best.modSum = modSum
    }
  }
  return best
}

interface Etc1Candidate {
  diff: boolean
  flip: number
  /** Quantised base codes (4- or 5-bit per channel). */
  codes0: number[]
  codes1: number[]
  fit0: SubblockFit
  fit1: SubblockFit
  err: number
}

/** Quantise two subblock-average colours as a differential pair (5-bit base +
 *  clamped delta) or as independent 4-bit individual bases. Returns the codes,
 *  or null when `diff` is requested and the delta doesn't fit (no clamping). */
function quantiseBases(
  avg0: readonly number[],
  avg1: readonly number[],
  diff: boolean,
  clampDelta: boolean,
): { codes0: number[]; codes1: number[] } | null {
  if (!diff) {
    return {
      codes0: avg0.map(v => quant(v, 15)),
      codes1: avg1.map(v => quant(v, 15)),
    }
  }
  const codes0 = avg0.map(v => quant(v, 31))
  const codes1: number[] = []
  for (let c = 0; c < 3; c++) {
    let d = quant(avg1[c]!, 31) - codes0[c]!
    if (d < -4 || d > 3) {
      if (!clampDelta) return null
      d = d < -4 ? -4 : 3
    }
    codes1.push(codes0[c]! + d)
  }
  return { codes0, codes1 }
}

const decodeBases = (codes: readonly number[], diff: boolean): number[] => codes.map(diff ? extend5 : extend4)

/**
 * Evaluate one ETC1-family candidate: fit both subblocks from the given base
 * codes, then run `refits` rounds of base-colour refinement (base ← subblock
 * mean − mean chosen modifier, requantised), each accepted only on strictly
 * lower total error.
 */
function fitEtc1(
  px: Int32Array,
  flip: number,
  diff: boolean,
  clampDelta: boolean,
  avg0: number[],
  avg1: number[],
  refits: number,
): Etc1Candidate | null {
  const texels0 = SUBBLOCKS[flip]![0]!
  const texels1 = SUBBLOCKS[flip]![1]!
  const q = quantiseBases(avg0, avg1, diff, clampDelta)
  if (!q) return null

  let { codes0, codes1 } = q
  let fit0 = fitSubblock(px, texels0, decodeBases(codes0, diff))
  let fit1 = fitSubblock(px, texels1, decodeBases(codes1, diff))
  let err = fit0.err + fit1.err

  for (let round = 0; round < refits; round++) {
    // Optimal (unquantised) base for the chosen modifiers: the modifier is a
    // scalar luma shift, so per channel base' = mean(texel) − mean(modifier).
    const shift0 = fit0.modSum / texels0.length
    const shift1 = fit1.modSum / texels1.length
    const nAvg0 = avg0.map(v => v - shift0)
    const nAvg1 = avg1.map(v => v - shift1)
    const nq = quantiseBases(nAvg0, nAvg1, diff, true)
    if (!nq) break
    if (nq.codes0.every((v, c) => v === codes0[c]) && nq.codes1.every((v, c) => v === codes1[c])) break
    const nFit0 = fitSubblock(px, texels0, decodeBases(nq.codes0, diff))
    const nFit1 = fitSubblock(px, texels1, decodeBases(nq.codes1, diff))
    if (nFit0.err + nFit1.err >= err) break
    codes0 = nq.codes0
    codes1 = nq.codes1
    fit0 = nFit0
    fit1 = nFit1
    err = fit0.err + fit1.err
  }

  return { diff, flip, codes0, codes1, fit0, fit1, err }
}

// -------------------------------------------------------------------------
// Planar fit
// -------------------------------------------------------------------------

// Least-squares plane fit. The decode is linear in the three corner colours:
// value(x, y) = O·(1 − x/4 − y/4) + H·(x/4) + V·(y/4). The 16 sample
// positions are fixed, so the 3×3 Gram matrix of those basis functions is a
// constant; this is its exact inverse (det = 25).
const PLANAR_GINV: readonly (readonly number[])[] = [
  [0.2875, -0.0125, -0.0125],
  [-0.0125, 0.4875, -0.3125],
  [-0.0125, -0.3125, 0.4875],
]

interface PlanarCandidate {
  /** Quantised codes per corner: [R6, G7, B6]. */
  o: number[]
  h: number[]
  v: number[]
  err: number
}

/** Decode-exact planar error for a set of quantised corner codes. */
function planarError(px: Int32Array, o: readonly number[], h: readonly number[], v: readonly number[]): number {
  const ext = (codes: readonly number[]): number[] => [extend6(codes[0]!), extend7(codes[1]!), extend6(codes[2]!)]
  const eo = ext(o)
  const eh = ext(h)
  const ev = ext(v)
  let err = 0
  for (let k = 0; k < 16; k++) {
    const x = k & 3
    const y = k >> 2
    for (let c = 0; c < 3; c++) {
      const val = clamp255((x * (eh[c]! - eo[c]!) + y * (ev[c]! - eo[c]!) + 4 * eo[c]! + 2) >> 2)
      const d = val - px[k * 3 + c]!
      err += d * d
    }
  }
  return err
}

function fitPlanar(px: Int32Array, polish: boolean): PlanarCandidate {
  // Per channel: accumulate the three basis-weighted sums, then solve with
  // the hardcoded inverse Gram matrix.
  const o: number[] = []
  const h: number[] = []
  const v: number[] = []
  const maxCode = [63, 127, 63]
  for (let c = 0; c < 3; c++) {
    let sA = 0
    let sB = 0
    let sC = 0
    for (let k = 0; k < 16; k++) {
      const x = (k & 3) / 4
      const y = (k >> 2) / 4
      const p = px[k * 3 + c]!
      sA += (1 - x - y) * p
      sB += x * p
      sC += y * p
    }
    const oc = PLANAR_GINV[0]![0]! * sA + PLANAR_GINV[0]![1]! * sB + PLANAR_GINV[0]![2]! * sC
    const hc = PLANAR_GINV[1]![0]! * sA + PLANAR_GINV[1]![1]! * sB + PLANAR_GINV[1]![2]! * sC
    const vc = PLANAR_GINV[2]![0]! * sA + PLANAR_GINV[2]![1]! * sB + PLANAR_GINV[2]![2]! * sC
    o.push(quant(clamp255(oc), maxCode[c]!))
    h.push(quant(clamp255(hc), maxCode[c]!))
    v.push(quant(clamp255(vc), maxCode[c]!))
  }
  let err = planarError(px, o, h, v)

  if (polish) {
    // One round of ±1 coordinate descent over the 9 quantised parameters.
    const params: number[][] = [o, h, v]
    for (let p = 0; p < 3; p++) {
      for (let c = 0; c < 3; c++) {
        const cur = params[p]![c]!
        for (const cand of [cur - 1, cur + 1]) {
          if (cand < 0 || cand > maxCode[c]!) continue
          params[p]![c] = cand
          const e = planarError(px, o, h, v)
          if (e < err) {
            err = e
          } else {
            params[p]![c] = cur
          }
        }
      }
    }
  }

  return { o, h, v, err }
}

// -------------------------------------------------------------------------
// Packing
// -------------------------------------------------------------------------

/** Write logical big-endian words (hi = bits 63..32, lo = bits 31..0) to bytes. */
function wordsToBlock(hi: number, lo: number): ETC2Block {
  const out = new Uint8Array(8)
  out[0] = (hi >>> 24) & 0xff
  out[1] = (hi >>> 16) & 0xff
  out[2] = (hi >>> 8) & 0xff
  out[3] = hi & 0xff
  out[4] = (lo >>> 24) & 0xff
  out[5] = (lo >>> 16) & 0xff
  out[6] = (lo >>> 8) & 0xff
  out[7] = lo & 0xff
  return out
}

/** Pack per-subblock wire indices into the low word (LSB half + MSB half). */
function packIndices(cand: Etc1Candidate): number {
  let lo = 0
  for (let sb = 0; sb < 2; sb++) {
    const texels = SUBBLOCKS[cand.flip]![sb]!
    const fit = sb === 0 ? cand.fit0 : cand.fit1
    for (let i = 0; i < texels.length; i++) {
      const k = texels[i]!
      const wire = (k & 3) * 4 + (k >> 2) // column-major texel number
      const idx = fit.indices[i]!
      lo |= (idx & 1) << wire
      lo |= ((idx >> 1) & 1) << (16 + wire)
    }
  }
  return lo >>> 0
}

function packEtc1(cand: Etc1Candidate): ETC2Block {
  const { codes0: c0, codes1: c1 } = cand
  let hi: number
  if (cand.diff) {
    const d = [c1[0]! - c0[0]!, c1[1]! - c0[1]!, c1[2]! - c0[2]!]
    hi =
      (c0[0]! << 27) |
      ((d[0]! & 7) << 24) |
      (c0[1]! << 19) |
      ((d[1]! & 7) << 16) |
      (c0[2]! << 11) |
      ((d[2]! & 7) << 8) |
      (cand.fit0.table << 5) |
      (cand.fit1.table << 2) |
      2 |
      cand.flip
  } else {
    hi =
      (c0[0]! << 28) |
      (c1[0]! << 24) |
      (c0[1]! << 20) |
      (c1[1]! << 16) |
      (c0[2]! << 12) |
      (c1[2]! << 8) |
      (cand.fit0.table << 5) |
      (cand.fit1.table << 2) |
      0 |
      cand.flip
  }
  return wordsToBlock(hi >>> 0, packIndices(cand))
}

/**
 * Pack a planar block. The planar fields are scattered across the ETC1
 * differential fields; the leftover "opacity" bits must be chosen so the
 * ETC1-decoder view keeps R and G sums IN [0, 31] (else the block would
 * read as T or H) while the B sum overflows (which is what signals planar).
 */
function packPlanar(cand: PlanarCandidate): ETC2Block {
  const ro = cand.o[0]!
  const go = cand.o[1]!
  const bo = cand.o[2]!
  const rh = cand.h[0]!
  const gh = cand.h[1]!
  const bh = cand.h[2]!
  const rv = cand.v[0]!
  const gv = cand.v[1]!
  const bv = cand.v[2]!

  // Free bit 63: the ETC1 view reads R1 = bits 63..59, dR = bits 58..56.
  // With bit 63 clear, R1 = RO >> 2 and dR = signed((RO & 3) << 1 | GO >> 6);
  // if the sum would go negative, setting bit 63 adds 16 and lands it back
  // in [12, 15] — always representable.
  const rSum = (ro >> 2) + signed3(((ro & 3) << 1) | (go >> 6))
  const rFix = rSum < 0 ? 1 : 0
  // Free bit 55: same construction for G1 = bits 55..51, dG = bits 50..48.
  // Only GO's low 6 bits (GO2) sit in the G1/dG fields — bit 6 lives at 56.
  const gSum = ((go >> 2) & 15) + signed3(((go & 3) << 1) | (bo >> 5))
  const gFix = gSum < 0 ? 1 : 0
  // Free bits 47..45 and 42: force the B sum OUT of [0, 31]. With p = the
  // BO bits at 44..43 and q = the BO bits at 41..40, either 111/+q pushes
  // the sum to 28+p+q > 31 (needs p+q ≥ 4) or 000/−(4−q) pulls it to
  // p+q−4 < 0 (needs p+q ≤ 3). Exactly one applies for every p, q.
  const p = (bo >> 3) & 3
  const q = (bo >> 1) & 3
  const bFix3 = p + q >= 4 ? 7 : 0
  const bFix1 = p + q >= 4 ? 0 : 1

  const hi =
    (rFix << 31) |
    (ro << 25) |
    ((go >> 6) << 24) |
    (gFix << 23) |
    ((go & 63) << 17) |
    ((bo >> 5) << 16) |
    (bFix3 << 13) |
    (((bo >> 3) & 3) << 11) |
    (bFix1 << 10) |
    ((bo & 7) << 7) |
    ((rh >> 1) << 2) |
    2 | // diffbit
    (rh & 1)
  const lo = (gh << 25) | (bh << 19) | (rv << 13) | (gv << 6) | bv
  return wordsToBlock(hi >>> 0, lo >>> 0)
}

// -------------------------------------------------------------------------
// 'fast' — the CPU mirror of the GPU kernels (see etc2_fast_f16.wgsl for the
// derivations and the measurements). Units are 8-bit levels, and colours are
// relative to the block mean.
// -------------------------------------------------------------------------

// Planar error left by the rounding of the interpolated samples.
const PLANAR_FUDGE = 8
// Fraction of the luma variance the flip choice treats as absorbed.
const KAPPA = 0.9
// Squared error (per block) above which T and H mode are tried.
const TH_GATE = 1000

type RGB = readonly [number, number, number]

const dot3 = (a: RGB, b: RGB): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const sum3 = (a: RGB): number => a[0] + a[1] + a[2]
const map3 = (f: (c: 0 | 1 | 2) => number): RGB => [f(0), f(1), f(2)]
const sumOf = (texels: readonly number[], f: (k: number) => number): number => texels.reduce((s, k) => s + f(k), 0)
const ALL = Array.from({ length: 16 }, (_, k) => k)

/** Index of the first of seven ascending thresholds that is ≥ x (7 if none). */
const rank7 = (x: number, thresholds: readonly number[]): number => thresholds.filter(t => x > t).length

// 3× the large modifiers of tables 0..6; 24× the midpoints between the small ones.
const FAR = MODIFIERS.slice(0, 7).map(m => 3 * m[1])
const MID = MODIFIERS.slice(0, 7).map((m, t) => 12 * (m[0] + MODIFIERS[t + 1]![0]))
const TH_MID = TH_DISTANCES.slice(0, 7).map((d, t) => (d + TH_DISTANCES[t + 1]!) / 2)

/** Error change of one half (8 lumas `l`, base luma `o`) under table t. */
function tableEstimate(l: readonly number[], o: number, t: number): number {
  const [a, b] = MODIFIERS[t]!
  let est = 12 * (a * a + b * b)
  for (const v of l) {
    const u = Math.abs(v - o)
    est -= (a + b) * u + (b - a) * Math.abs(u - 1.5 * (a + b))
  }
  return est
}

/** The best of three tables; the first one wins ties. */
function bestTable(l: readonly number[], o: number): { est: number; t: number } {
  const u = l.map(v => Math.abs(v - o))
  const far = rank7(Math.max(...u), FAR)
  const mid = rank7(
    u.reduce((s, v) => s + v, 0),
    MID,
  )
  let best = { est: Infinity, t: far }
  for (const t of [far, Math.max(far, 1) - 1, mid]) {
    const est = tableEstimate(l, o, t)
    if (est < best.est) best = { est, t }
  }
  return best
}

interface FastBase {
  est: number
  t: number
  codes: RGB
  luma: number
}

/** One half: its rounded mean colour, and one code towards the luma mid-range. */
function fitHalf(l: readonly number[], mu: RGB, m: RGB, codes: RGB, diff: boolean): { own: FastBase; best: FastBase } {
  const tryBase = (c: RGB): FastBase => {
    const base = map3(i => (diff ? extend5 : extend4)(c[i]) - m[i])
    const e = map3(i => base[i] - mu[i])
    const luma = sum3(base)
    const p = bestTable(l, luma)
    return { est: 8 * dot3(e, e) + p.est, t: p.t, codes: c, luma }
  }
  const own = tryBase(codes)
  const step = Math.min(...l) + Math.max(...l) > 2 * own.luma ? 1 : -1
  const shifted = tryBase(map3(i => Math.min(diff ? 31 : 15, Math.max(0, codes[i] + step))))
  return { own, best: shifted.est < own.est ? shifted : own }
}

interface FastTH {
  mode: 'T' | 'H'
  est: number
  c1: RGB
  c2: RGB
  dist: number
  indices: Uint8Array
}

/** T / H: split the block in two at its mean, one RGB444 colour each. */
function fitTH(d: readonly RGB[], l: readonly number[], m: RGB, total: number): FastTH {
  // Covariance with half the luma variance removed; its largest column is
  // the split axis (as weights for the texel, hence the second projection).
  const flat = d.map((p, k) => map3(c => p[c] - l[k]! / 6))
  const cov = [0, 1, 2].map(i => map3(j => flat.reduce((s, p) => s + p[i as 0 | 1 | 2] * p[j], 0)))
  const diag = [cov[0]![0], cov[1]![1], cov[2]![2]]
  const top = Math.max(...diag)
  const col = cov[diag.indexOf(top)]!
  const axis = map3(c => col[c] - sum3(col) / 6)
  const inA = d.map(p => dot3(p, axis) > 0)

  const nA = inA.filter(Boolean).length
  const nB = 16 - nA
  const sA = map3(c => sumOf(ALL, k => (inA[k] ? d[k]![c] : 0)))
  const mA = map3(c => sA[c] / Math.max(nA, 1))
  const mB = map3(c => -sA[c] / Math.max(nB, 1))
  const codes = (mu: RGB): RGB => map3(c => quant(m[c] + mu[c], 15))
  const cA = codes(mA)
  const cB = codes(mB)
  const zA = map3(c => extend4(cA[c]) - m[c])
  const zB = map3(c => extend4(cB[c]) - m[c])
  const eA = map3(c => zA[c] - mA[c])
  const eB = map3(c => zB[c] - mB[c])
  const left =
    total -
    dot3(
      sA,
      map3(c => mA[c] - mB[c]),
    ) +
    nA * dot3(eA, eA) +
    nB * dot3(eB, eB)

  // Luma deviations from the own cluster's colour.
  const dev = l.map((v, k) => v - sum3(inA[k] ? zA : zB))
  const uA = sumOf(ALL, k => (inA[k] ? Math.abs(dev[k]!) : 0))
  const uB = sumOf(ALL, k => (inA[k] ? 0 : Math.abs(dev[k]!)))

  // H: both colours ± one distance.
  const tH = rank7((uA + uB) / 48, TH_MID)
  const xH = TH_DISTANCES[tH]!
  const estH = (48 * xH - 2 * (uA + uB)) * xH
  // T: one colour with 0, ± a distance, the other one alone.
  const three = (a: boolean, u: number, n: number): { t: number; est: number } => {
    const t = rank7((0.4 * u) / Math.max(n, 1), TH_MID)
    const x = TH_DISTANCES[t]!
    return {
      t,
      est: -2 * x * sumOf(ALL, k => (inA[k] === a ? Math.max(Math.abs(dev[k]!) - 1.5 * x, 0) : 0)),
    }
  }
  const fA = three(true, uA, nA)
  const fB = three(false, uB, nB)
  const useA = fA.est < fB.est
  const f = useA ? fA : fB

  const indices = new Uint8Array(16)
  if (f.est < estH) {
    // Index 0 = colour 1; 1, 2, 3 = colour 2 +, 0, −.
    const k0 = 1.5 * TH_DISTANCES[f.t]!
    for (const k of ALL) indices[k] = inA[k] !== useA ? 0 : dev[k]! > k0 ? 1 : dev[k]! < -k0 ? 3 : 2
    return {
      mode: 'T',
      est: left + f.est,
      c1: useA ? cB : cA,
      c2: useA ? cA : cB,
      dist: f.t,
      indices,
    }
  }
  // Indices 0, 1 = colour 1 +, −; 2, 3 = colour 2 +, −. The distance's low
  // bit is not stored: it is colour 1 ≥ colour 2.
  const value = (c: RGB): number => (c[0] << 8) | (c[1] << 4) | c[2]
  const aSecond = value(cA) >= value(cB) !== ((tH & 1) === 1)
  for (const k of ALL) indices[k] = (inA[k] === aSecond ? 2 : 0) | (dev[k]! < 0 ? 1 : 0)
  return {
    mode: 'H',
    est: left + estH,
    c1: aSecond ? cB : cA,
    c2: aSecond ? cA : cB,
    dist: tH,
    indices,
  }
}

/** Pack T or H mode. The free bits make the ETC1 view's R (T) or G (H) overflow. */
function packTH({ mode, c1, c2, dist, indices }: FastTH): ETC2Block {
  let hi: number
  if (mode === 'T') {
    const a = c1[0] >> 2
    const b = c1[0] & 3
    // R = xxx aa, dR = x bb: 111aa + 0bb overflows if a + b ≥ 4, else 000aa + 1bb underflows.
    hi = a + b >= 4 ? 0xe0000000 : 0x04000000
    hi |= (a << 27) | (b << 24) | (c1[1] << 20) | (c1[2] << 16) | (c2[0] << 12) | (c2[1] << 8) | (c2[2] << 4)
    hi |= ((dist >> 1) << 2) | 2 | (dist & 1)
  } else {
    const [r1, g1, b1] = c1
    // R = x rrrr, dR = ggg must stay in range: only r + dR < 0 can leave it.
    hi = r1 + signed3(g1 >> 1) < 0 ? 0x80000000 : 0
    // G = xxx g b, dG = x bb: as R in T mode.
    const a = ((g1 & 1) << 1) | (b1 >> 3)
    const b = (b1 >> 1) & 3
    hi |= a + b >= 4 ? 0x00e00000 : 0x00040000
    hi |= (r1 << 27) | ((g1 >> 1) << 24) | ((g1 & 1) << 20) | ((b1 >> 3) << 19) | ((b1 & 7) << 15)
    hi |= (c2[0] << 11) | (c2[1] << 7) | (c2[2] << 3) | (dist & 4) | 2 | ((dist >> 1) & 1)
  }
  let lo = 0
  for (let k = 0; k < 16; k++) {
    const bit = (k & 3) * 4 + (k >> 2)
    lo |= ((indices[k]! & 1) << bit) | ((indices[k]! >> 1) << (16 + bit))
  }
  return wordsToBlock(hi >>> 0, lo >>> 0)
}

/** The fast encode: planar vs ETC1, then T / H for blocks neither fits. */
function encodeFastBlock(px: Int32Array): ETC2Block {
  const m = map3(c => sumOf(ALL, k => px[k * 3 + c]!) / 16)
  const d: RGB[] = ALL.map(k => map3(c => px[k * 3 + c]! - m[c]))
  const l = d.map(sum3)
  const total = d.reduce((s, p) => s + dot3(p, p), 0)

  // Planar: least-squares corners from Σx·d and Σy·d; V is rounded knowing
  // H's rounding error, because their product dominates the cost.
  const gx = map3(c => sumOf(ALL, k => (k & 3) * d[k]![c]))
  const gy = map3(c => sumOf(ALL, k => (k >> 2) * d[k]![c]))
  const corner = (c: number, v: number): number => (c === 1 ? extend7 : extend6)(v)
  const maxCode = [63, 127, 63]
  const o: number[] = []
  const h: number[] = []
  const v: number[] = []
  let planarEst = total - (dot3(gx, gx) + dot3(gy, gy)) / 20 + PLANAR_FUDGE
  for (const c of [0, 1, 2] as const) {
    const so = m[c] - 0.075 * (gx[c] + gy[c])
    const sh = m[c] + 0.125 * gx[c] - 0.075 * gy[c]
    const sv = m[c] + 0.125 * gy[c] - 0.075 * gx[c]
    o.push(quant(so, maxCode[c]!))
    h.push(quant(sh, maxCode[c]!))
    const eo = corner(c, o[c]!) - so
    const eh = corner(c, h[c]!) - sh
    v.push(quant(sv - (4.5 / 7) * eh, maxCode[c]!))
    const ev = corner(c, v[c]!) - sv
    planarEst += 3.5 * (eo * eo + eh * eh + ev * ev) + 0.5 * eo * (eh + ev) + 4.5 * eh * ev
  }

  // ETC1: the flip that leaves less within its halves, KAPPA of the luma
  // variance not counted (halves are symmetric about the mean).
  const half = (flip: number): RGB => map3(c => sumOf(SUBBLOCKS[flip]![1]!, k => d[k]![c]))
  const gain = (s: RGB): number => 3 * dot3(s, s) - KAPPA * sum3(s) ** 2
  const flip = gain(half(1)) > gain(half(0)) ? 1 : 0
  const mu1 = map3(c => half(flip)[c] / 8)
  const mu0 = map3(c => -mu1[c])
  const codes = (mu: RGB, top: number): RGB => map3(c => quant(m[c] + mu[c], top))
  const inRange = (a: RGB, b: RGB): boolean => a.every((q, c) => b[c]! - q >= -4 && b[c]! - q <= 3)
  const diff = inRange(codes(mu0, 31), codes(mu1, 31))
  const top = diff ? 31 : 15
  const [texels0, texels1] = SUBBLOCKS[flip] as [readonly number[], readonly number[]]
  const lumas = (texels: readonly number[]): number[] => texels.map(k => l[k]!)
  const s0 = fitHalf(lumas(texels0), mu0, m, codes(mu0, top), diff)
  const s1 = fitHalf(lumas(texels1), mu1, m, codes(mu1, top), diff)
  // The shifted codes must still fit the 3-bit delta.
  const ok = !diff || inRange(s0.best.codes, s1.best.codes)
  const f0 = ok ? s0.best : s0.own
  const f1 = ok ? s1.best : s1.own
  const etcEst = total - 8 * (dot3(mu0, mu0) + dot3(mu1, mu1)) + f0.est + f1.est

  const best = Math.min(etcEst, planarEst)
  if (best > TH_GATE) {
    const th = fitTH(d, l, m, total)
    if (th.est < best) return packTH(th)
  }
  if (planarEst < etcEst) return packPlanar({ o, h, v, err: planarEst })
  const indices = (texels: readonly number[], f: FastBase): SubblockFit => {
    const [a, b] = MODIFIERS[f.t]!
    const idx = texels.map(k => (Math.abs(l[k]! - f.luma) > 1.5 * (a + b) ? 1 : 0) | (l[k]! < f.luma ? 2 : 0))
    return { table: f.t, indices: Uint8Array.from(idx), err: f.est, modSum: 0 }
  }
  return packEtc1({
    diff,
    flip,
    codes0: [...f0.codes],
    codes1: [...f1.codes],
    fit0: indices(texels0, f0),
    fit1: indices(texels1, f1),
    err: etcEst,
  })
}

// -------------------------------------------------------------------------
// Encoder
// -------------------------------------------------------------------------

/** Decoded squared error of a packed block against the source, 0..255 units. */
function blockSse(px: Int32Array, block: ETC2Block): number {
  const decoded = decodeETC2Block(block)
  let sse = 0
  for (let i = 0; i < 48; i++) {
    const d = decoded[i]! * 255 - px[i]!
    sse += d * d
  }
  return sse
}

/**
 * Encode a 4×4 RGB block (48 floats in [0, 1], row-major) into an 8-byte
 * ETC2 RGB8 block.
 */
export function encodeETC2Block(pixels: ETC2Pixels, { quality = 'fast' }: { quality?: ETC2Quality } = {}): ETC2Block {
  if (pixels.length !== 48) {
    throw new Error(`encodeETC2Block: expected 48 values (16 RGB), got ${pixels.length}`)
  }
  const px = new Int32Array(48)
  for (let i = 0; i < 48; i++) {
    const v = Math.round(pixels[i]! * 255)
    px[i] = v < 0 ? 0 : v > 255 ? 255 : v
  }

  const fastBlock = encodeFastBlock(px)
  if (quality === 'fast') return fastBlock

  // 'high': exhaustive search with decode-exact errors.
  let bestEtc1: Etc1Candidate | null = null
  for (let flip = 0; flip < 2; flip++) {
    // Subblock averages (float, 0..255 space).
    const avgs: number[][] = []
    for (let sb = 0; sb < 2; sb++) {
      const texels = SUBBLOCKS[flip]![sb]!
      const a = [0, 0, 0]
      for (const k of texels) {
        a[0]! += px[k * 3]!
        a[1]! += px[k * 3 + 1]!
        a[2]! += px[k * 3 + 2]!
      }
      avgs.push(a.map(s => s / texels.length))
    }
    const [avg0, avg1] = avgs as [number[], number[]]

    // Try BOTH differential (delta clamped into range) and individual bases.
    for (const t of [
      { diff: true, clampDelta: true },
      { diff: false, clampDelta: false },
    ]) {
      const cand = fitEtc1(px, flip, t.diff, t.clampDelta, avg0, avg1, 4)
      if (cand && (!bestEtc1 || cand.err < bestEtc1.err)) bestEtc1 = cand
    }
  }

  const planar = fitPlanar(px, true)
  const highBlock = bestEtc1 && bestEtc1.err <= planar.err ? packEtc1(bestEtc1) : packPlanar(planar)

  // The fast path wins with T and H blocks, and occasionally with an ETC1
  // base the refit rounds miss; folding it in makes 'high' ≤ 'fast' by
  // construction.
  return blockSse(px, highBlock) <= blockSse(px, fastBlock) ? highBlock : fastBlock
}

// -------------------------------------------------------------------------
// Decoder
// -------------------------------------------------------------------------

/** Which of the five ETC2 RGB8 modes a packed block uses. */
export function readETC2Mode(block: ETC2Block): ETC2Mode {
  const hi = ((block[0]! << 24) | (block[1]! << 16) | (block[2]! << 8) | block[3]!) >>> 0
  if (((hi >> 1) & 1) === 0) return 'individual'
  const r = ((hi >> 27) & 31) + signed3((hi >> 24) & 7)
  if (r < 0 || r > 31) return 'T'
  const g = ((hi >> 19) & 31) + signed3((hi >> 16) & 7)
  if (g < 0 || g > 31) return 'H'
  const b = ((hi >> 11) & 31) + signed3((hi >> 8) & 7)
  if (b < 0 || b > 31) return 'planar'
  return 'differential'
}

/**
 * Decode an 8-byte ETC2 RGB8 block to 48 normalised [0, 1] values (16 RGB
 * triplets, row-major). Handles all five modes.
 */
export function decodeETC2Block(block: ETC2Block): Float32Array {
  if (block.length !== 8) {
    throw new Error(`decodeETC2Block: expected 8 bytes, got ${block.length}`)
  }
  const hi = ((block[0]! << 24) | (block[1]! << 16) | (block[2]! << 8) | block[3]!) >>> 0
  const lo = ((block[4]! << 24) | (block[5]! << 16) | (block[6]! << 8) | block[7]!) >>> 0
  const mode = readETC2Mode(block)
  const out = new Float32Array(48)

  const wireIndex = (k: number): number => {
    const wire = (k & 3) * 4 + (k >> 2)
    return (((lo >>> (16 + wire)) & 1) << 1) | ((lo >>> wire) & 1)
  }
  const writeTexel = (k: number, r: number, g: number, b: number): void => {
    out[k * 3] = clamp255(r) / 255
    out[k * 3 + 1] = clamp255(g) / 255
    out[k * 3 + 2] = clamp255(b) / 255
  }

  if (mode === 'planar') {
    const ro = extend6((hi >> 25) & 63)
    const go = extend7((((hi >> 24) & 1) << 6) | ((hi >> 17) & 63))
    const bo = extend6((((hi >> 16) & 1) << 5) | (((hi >> 11) & 3) << 3) | ((hi >> 7) & 7))
    const rh = extend6((((hi >> 2) & 31) << 1) | (hi & 1))
    const gh = extend7((lo >>> 25) & 127)
    const bh = extend6((lo >>> 19) & 63)
    const rv = extend6((lo >>> 13) & 63)
    const gv = extend7((lo >>> 6) & 127)
    const bv = extend6(lo & 63)
    for (let k = 0; k < 16; k++) {
      const x = k & 3
      const y = k >> 2
      writeTexel(
        k,
        (x * (rh - ro) + y * (rv - ro) + 4 * ro + 2) >> 2,
        (x * (gh - go) + y * (gv - go) + 4 * go + 2) >> 2,
        (x * (bh - bo) + y * (bv - bo) + 4 * bo + 2) >> 2,
      )
    }
    return out
  }

  if (mode === 'T' || mode === 'H') {
    let base1: number[]
    let base2: number[]
    let dIdx: number
    if (mode === 'T') {
      base1 = [(((hi >> 27) & 3) << 2) | ((hi >> 24) & 3), (hi >> 20) & 15, (hi >> 16) & 15]
      base2 = [(hi >> 12) & 15, (hi >> 8) & 15, (hi >> 4) & 15]
      dIdx = (((hi >> 2) & 3) << 1) | (hi & 1)
    } else {
      base1 = [(hi >> 27) & 15, (((hi >> 24) & 7) << 1) | ((hi >> 20) & 1), (((hi >> 19) & 1) << 3) | ((hi >> 15) & 7)]
      base2 = [(hi >> 11) & 15, (hi >> 7) & 15, (hi >> 3) & 15]
      const v1 = (base1[0]! << 8) | (base1[1]! << 4) | base1[2]!
      const v2 = (base2[0]! << 8) | (base2[1]! << 4) | base2[2]!
      dIdx = (((hi >> 2) & 1) << 2) | ((hi & 1) << 1) | (v1 >= v2 ? 1 : 0)
    }
    const c1 = base1.map(extend4)
    const c2 = base2.map(extend4)
    const d = TH_DISTANCES[dIdx]!
    // T: palette = { c1, c2+d, c2, c2−d }. H: { c1+d, c1−d, c2+d, c2−d }.
    const palette: number[][] =
      mode === 'T'
        ? [c1, c2.map(v => v + d), c2, c2.map(v => v - d)]
        : [c1.map(v => v + d), c1.map(v => v - d), c2.map(v => v + d), c2.map(v => v - d)]
    for (let k = 0; k < 16; k++) {
      const pc = palette[wireIndex(k)]!
      writeTexel(k, pc[0]!, pc[1]!, pc[2]!)
    }
    return out
  }

  // individual / differential
  const diff = mode === 'differential'
  let base1: number[]
  let base2: number[]
  if (diff) {
    const codes1 = [(hi >> 27) & 31, (hi >> 19) & 31, (hi >> 11) & 31]
    const codes2 = codes1.map((v, c) => v + signed3((hi >> (24 - c * 8)) & 7))
    base1 = codes1.map(extend5)
    base2 = codes2.map(extend5)
  } else {
    base1 = [(hi >> 28) & 15, (hi >> 20) & 15, (hi >> 12) & 15].map(extend4)
    base2 = [(hi >> 24) & 15, (hi >> 16) & 15, (hi >> 8) & 15].map(extend4)
  }
  const table1 = (hi >> 5) & 7
  const table2 = (hi >> 2) & 7
  const flip = hi & 1
  for (let k = 0; k < 16; k++) {
    const x = k & 3
    const y = k >> 2
    const sb1 = flip === 0 ? x >= 2 : y >= 2
    const base = sb1 ? base2 : base1
    const m = MODIFIERS[sb1 ? table2 : table1]![wireIndex(k)]!
    writeTexel(k, base[0]! + m, base[1]! + m, base[2]! + m)
  }
  return out
}

// Exposed for tests so they can assert quantisation / packing without
// re-deriving the bit layout.
export const _internal = {
  MODIFIERS,
  TH_DISTANCES,
  extend4,
  extend5,
  extend6,
  extend7,
  quant,
  signed3,
  wordsToBlock,
  fitPlanar,
  packPlanar,
  planarError,
}
