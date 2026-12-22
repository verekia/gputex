// bc5 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback bc5.wgsl is the same text with `h` aliased to f32.
// Two BC4 halves (R and G); bc4_fast_f16.wgsl is the single-channel half of
// this file, and a BC4 block is byte-identical to the R half of the BC5
// block for the same texels.
//
//   • The 8-entry palette in 6-interpolation mode is COLINEAR and EVENLY
//     spaced from red0 to red1 (levels 0..7 in palette order
//     0,2,3,4,5,6,7,1), so everything works on levels: the nearest entry is
//     a rounded projection, and indices are remapped at the end. Always
//     emits that mode: allowing the other one (0/255 rails) adds 0.17 dB to
//     an exhaustive search on packed-1024 and under 0.05 dB elsewhere.
//   • Texels are held as d = hi − v ≥ 0, so level 0 is red0. hi is the
//     block maximum, but at least 7.
//   • THREE ASSIGNMENTS, best one kept. With 8-bit end points the grid is
//     fine enough that a single least-squares fit is limited by WHICH level
//     each texel got: a block's values fall into the levels very differently
//     if the range is mapped onto 7.3, 7.4 or 6.4 level steps. Each map
//     d → floor(d·k + o) is scored in closed form from ΣL, ΣL², ΣL·d: the
//     least-squares line through its levels explains s·cov(L, d) of the
//     variance, and rounding its end points to integers by (x, y) adds
//     about 5.7·(x² + y²) + 4.6·x·y (the quadratic form of an even spread
//     of levels; the exact one is not measurably better). red1 is rounded
//     given red0's rounding error. The offset round and the single seed
//     with inset ends that this replaces came down to one such map.
//   • The maps were optimised jointly on the ten 1K test channels. A fourth
//     adds 0.08 dB for another ~20% of ALU, a refit after the final indices
//     0.04 dB; neither is worth it.
//   • SPANS ≤ 7 (incl. flat blocks) use k = 1 in the first map: levels land
//     on every integer the block holds, so it is lossless. hi ≥ 7 keeps
//     red1 = hi − 7 in range for near-black blocks.
//   • Against the previous kernel (inset seed, one refit, offset round),
//     PSNR over the encoded channels:
//       BC5, 10 images: mean +0.54 dB (range +0.39..+1.18)
//         tangent-space normal maps +0.44..+1.18, packed-1024 +0.68
//       BC4, 16 images: mean +0.43 dB (range +0.27..+0.59)
//         roughness +0.38..+0.55, AO +0.42..+0.45, displacement +0.39..+0.59
//     An exhaustive search over all end point pairs is another 0.2–0.4 dB
//     away. Static cost ×1.2–1.6 (Mali, RDNA3, Adreno; compiler estimates,
//     not timings) — the ALU of this kernel is small next to the other
//     codecs', and large sources are read-bound.
//   • The 16 texel reads are 8 textureGather fetches (4 quads × R,G) for
//     interior blocks — byte-identical output to per-texel loads, −3.6%
//     GPU on 4096² (/ab, 2026-07). Blocks straddling the source edge of a
//     non-multiple-of-4 image use clamped per-texel loads instead: the
//     upload pads the texture with ZEROS, so a normalised-coordinate
//     gather there would read padding (or mis-scale against the padded
//     size) instead of replicating the last real texel.
//   • Levels, their sums and d are exact in f16. ΣL·d (≤ 28560) is not: its
//     partial sums stay ≤ 7140 per lane, off by at most 2 per addition,
//     which is far below what separates two candidates on such wide blocks.
//   • Apple GPUs (M3 measured) decode BC4/BC5 with BC7-style 6-bit weights
//     (0,9,18,27,37,46,55,64)/64, not exact sevenths — up to ±0.0067·span
//     off the spec palette. The encoder targets the spec (/7) palette.
//
// The host selects this module only when the device reports shader-f16,
// falling back to bc5.wgsl otherwise.
enable f16;
alias h = f16;
alias h2 = vec2<f16>;
alias h4 = vec4<f16>;
struct Params { blocks_x: u32, blocks_y: u32, width: u32, height: u32, y0: u32, };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var smp: sampler;

// Float -> u32 for exact integers in [0, 2^23): x + 2^23 holds x in its
// mantissa, so bitcast(x + MAGIC) ^ MAGIC_BITS == x. WGSL's u32(float) is a
// SATURATING conversion (compares + selects around the convert).
const MAGIC = 8388608.0;
const MAGIC_BITS = 0x4B000000u;
fn fu2(x: vec2<f32>) -> vec2<u32> { return bitcast<vec2<u32>>(x + MAGIC) ^ vec2<u32>(MAGIC_BITS); }
fn fu4(x: vec4<f32>) -> vec4<u32> { return bitcast<vec4<u32>>(x + MAGIC) ^ vec4<u32>(MAGIC_BITS); }

// Horizontal sum of one quad, and maximum of a block given as four quads.
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }
fn bmax(a: h4, b: h4, c: h4, d: h4) -> h {
  let m = max(max(a, b), max(c, d));
  return max(max(m.x, m.y), max(m.z, m.w));
}

// Edge blocks: R and G of one 2×2 quad from four clamped texel loads, in
// gather order (x=(0,1) y=(1,1) z=(1,0) w=(0,0)).
struct QuadRG { r: h4, g: h4 };
fn load_quad(p: vec2<i32>, mx: vec2<i32>) -> QuadRG {
  let x = textureLoad(src_tex, min(p + vec2<i32>(0, 1), mx), 0);
  let y = textureLoad(src_tex, min(p + vec2<i32>(1, 1), mx), 0);
  let z = textureLoad(src_tex, min(p + vec2<i32>(1, 0), mx), 0);
  let w = textureLoad(src_tex, min(p, mx), 0);
  return QuadRG(h4(vec4<f32>(x.r, y.r, z.r, w.r) * 255.0), h4(vec4<f32>(x.g, y.g, z.g, w.g) * 255.0));
}

// 8 packed 3-bit levels → BC4 indices (0→0, 7→1, L→L+1 otherwise).
fn lvl_to_idx(x: u32) -> u32 {
  let y = ((x & 0x6DB6DBu) + 0x249249u) ^ (x & 0x924924u);
  return y ^ (~((y >> 1u) | (y >> 2u)) & 0x249249u);
}

// One candidate: levels L = floor(d·k + o), the least-squares line d ≈ e0 +
// s·L through them, its end points rounded to integers (q0 = hi − red0,
// q1 = hi − red1), and the block error (less the constant Σ(d − m)²).
struct Fit { cost: f32, q0: f32, q1: f32 };
fn trial(d0: h4, d1: h4, d2: h4, d3: h4, m: f32, hi: f32, k: h, o: h) -> Fit {
  let l0 = floor(d0 * k + o); let l1 = floor(d1 * k + o);
  let l2 = floor(d2 * k + o); let l3 = floor(d3 * k + o);
  let sL = f32(hsum(l0 + l1 + l2 + l3));
  let sLL = f32(hsum(l0 * l0 + l1 * l1 + l2 * l2 + l3 * l3));
  let ld = vec4<f32>(l0 * d0 + l1 * d1 + l2 * d2 + l3 * d3);
  let cov = (ld.x + ld.y) + (ld.z + ld.w) - sL * m;
  // All texels on one level (flat block): cov = 0, both ends at the mean.
  let s = cov / max(sLL - sL * sL * (1.0 / 16.0), 0.5);
  let e0 = m - s * sL * (1.0 / 16.0);
  let e1 = e0 + s * 7.0;
  let q0 = max(floor(e0 + 0.5), hi - 255.0);
  let x = q0 - e0;
  let q1 = min(floor(e1 - x * 0.4 + 0.5), hi);
  let y = q1 - e1;
  return Fit((x * x + y * y + 0.8 * x * y) * 5.7 - s * cov, q0, q1);
}
fn better(p: Fit, q: Fit) -> Fit {
  let c = q.cost < p.cost;
  return Fit(select(p.cost, q.cost, c), select(p.q0, q.q0, c), select(p.q1, q.q1, c));
}

// One quad's levels as two half-rows of 3-bit fields: x = texels (0,0)
// (1,0), y = (0,1) (1,1).
fn half_rows(l: h4) -> vec2<f32> { return vec2<f32>(h2(l.w + l.z * h(8.0), l.x + l.y * h(8.0))); }

// One BC4 block from 16 values in [0, 255], given as four quads.
fn encode_channel(v0: h4, v1: h4, v2: h4, v3: h4) -> vec2<u32> {
  let hi = max(bmax(v0, v1, v2, v3), h(7.0));
  let d0 = hi - v0; let d1 = hi - v1; let d2 = hi - v2; let d3 = hi - v3;
  let r = bmax(d0, d1, d2, d3);
  let m = ((f32(hsum(d0)) + f32(hsum(d1))) + (f32(hsum(d2)) + f32(hsum(d3)))) * (1.0 / 16.0);
  let top = f32(hi);
  let ir = h(1.0) / max(r, h(1.0));
  // Candidate maps (see header), as slope and offset + ½. Up to 7.34 + ½ and
  // down to −0.31 + ½, so no level needs a clamp.
  let exact = r < h(7.5);
  var f = trial(d0, d1, d2, d3, m, top, select(h(7.32) * ir, h(1.0), exact), select(h(0.52), h(0.5), exact));
  f = better(f, trial(d0, d1, d2, d3, m, top, h(7.37) * ir, h(0.19)));
  f = better(f, trial(d0, d1, d2, d3, m, top, h(6.42) * ir, h(0.28)));

  // Nearest levels, packed as 3-bit fields in float (12 bits per half row).
  let k = h(1.0 / max(f.q1 - f.q0, 1.0));
  let o = -h(f.q0) * k;
  let l0 = floor(saturate(d0 * k + o) * h(7.0) + h(0.5));
  let l1 = floor(saturate(d1 * k + o) * h(7.0) + h(0.5));
  let l2 = floor(saturate(d2 * k + o) * h(7.0) + h(0.5));
  let l3 = floor(saturate(d3 * k + o) * h(7.0) + h(0.5));
  let w = fu4(vec4<f32>(half_rows(l0), half_rows(l2)) + vec4<f32>(half_rows(l1), half_rows(l3)) * 64.0);
  let ia = lvl_to_idx(w.x | (w.y << 12u));
  let ib = lvl_to_idx(w.z | (w.w << 12u));
  let e = fu2(vec2<f32>(top - f.q0, top - f.q1));
  return vec2<u32>(e.x | (e.y << 8u) | (ia << 16u), (ia >> 16u) | (ib << 8u));
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid_raw: vec3<u32>) {
  // Row-band encodes dispatch a slice of the block grid starting at row y0.
  let gid = vec3<u32>(gid_raw.x, gid_raw.y + params.y0, gid_raw.z);
  if (gid.x >= params.blocks_x || gid.y >= params.blocks_y) { return; }
  let bi = gid.y * params.blocks_x + gid.x;
  let base = vec2<i32>(i32(gid.x) * 4, i32(gid.y) * 4);

  // The block as four quads in gather order. Interior blocks gather at the
  // point between each quad's texel centres, normalised by the PHYSICAL
  // (padded) texture size; blocks straddling the source edge clamp instead.
  var r0: h4; var r1: h4; var r2: h4; var r3: h4;
  var g0: h4; var g1: h4; var g2: h4; var g3: h4;
  if (u32(base.x) + 4u <= params.width && u32(base.y) + 4u <= params.height) {
    let uv = (vec2<f32>(base) + 1.0) / vec2<f32>(textureDimensions(src_tex));
    r0 = h4(textureGather(0, src_tex, smp, uv) * 255.0);
    g0 = h4(textureGather(1, src_tex, smp, uv) * 255.0);
    r1 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(2, 0)) * 255.0);
    g1 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(2, 0)) * 255.0);
    r2 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(0, 2)) * 255.0);
    g2 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(0, 2)) * 255.0);
    r3 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(2, 2)) * 255.0);
    g3 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(2, 2)) * 255.0);
  } else {
    let mx = vec2<i32>(i32(params.width) - 1, i32(params.height) - 1);
    let q0 = load_quad(base, mx);
    r0 = q0.r;
    g0 = q0.g;
    let q1 = load_quad(base + vec2<i32>(2, 0), mx);
    r1 = q1.r;
    g1 = q1.g;
    let q2 = load_quad(base + vec2<i32>(0, 2), mx);
    r2 = q2.r;
    g2 = q2.g;
    let q3 = load_quad(base + vec2<i32>(2, 2), mx);
    r3 = q3.r;
    g3 = q3.g;
  }
  let r = encode_channel(r0, r1, r2, r3);
  let g = encode_channel(g0, g1, g2, g3);
  let o = bi * 4u;
  dst[o] = r.x;
  dst[o + 1u] = r.y;
  dst[o + 2u] = g.x;
  dst[o + 3u] = g.y;
}
