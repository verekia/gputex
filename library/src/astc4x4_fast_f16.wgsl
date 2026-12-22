// astc4x4 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback astc4x4.wgsl is the same text with `h` aliased to f32; the
// opaque-source module astc4x4_opaque_f16.wgsl is the same algorithm with
// the alpha lane removed.
//
// The ASTC bit budget trades endpoint bits against weight bits, so each
// block picks one of six layouts from its content (all single partition,
// 4×4 weight grid — layouts, ISE and block modes: astc4x4_ref.ts):
//
//   gray + opaque → CEM 0  mode 0x253: 8-bit L0/L1,     5-bit weights
//   opaque        → CEM 8  mode 0x242: QUANT_192 (trit), 4-bit weights
//                          mode 0x053: QUANT_256,        3-bit weights
//                          mode 0x442: QUANT_160 (quint), DUAL PLANE,
//                                      2-bit weights per plane
//   translucent   → CEM 12 mode 0x053: QUANT_192 (trit), 3-bit weights
//                          mode 0x442: QUANT_48 (trit),  DUAL PLANE,
//                                      2-bit weights per plane
//
//   "gray" = every texel R == G == B exactly (f16 equality is exact for
//   8-bit sources), "opaque" = every texel A == 1.
//
//   • DUAL PLANE is where the fidelity comes from. One colour line cannot
//     follow a channel that moves on its own — a normal map's X against Y,
//     packed ORM maps, alpha against colour — and no number of weight
//     levels fixes that. Splitting one channel onto its own weights does.
//     Against the single-plane-only kernel before it: +2.1..4.4 dB on normal
//     maps, +4.0 dB on packed ORM maps, +2.0 dB on rock albedo, +2.0..9.0 dB
//     on translucent sources, no image worse (13 images, +3.2 dB on average).
//   • WHICH CHANNEL to split, closed form, no trial encodes. With C the block
//     covariance and T = tr, S = tr(·²) of a matrix, its largest eigenvalue
//     is ½(T + √(2S − T²)) — exact for rank ≤ 2 (every opaque block with
//     one channel removed), an underestimate by about λ2λ3/λ1 otherwise.
//     T and S of C with channel c removed follow from diag C and diag C² by
//     subtraction, so all four candidates cost three vec4 operations. The
//     split explaining the most variance is the candidate.
//   • ONE PLANE OR TWO, same scale: the split wins if weighting it by 15/16
//     (4 levels) still beats the single line at 224/225 (16 levels) or
//     48/49 (8 levels). 15/16 is measured: uniform data would give 8/9, but
//     regressions follow clusters (8/9 cost 0.3 dB). The small additive
//     charge pays for the coarser endpoints; it decides near-flat blocks.
//     Refitting both planes first and comparing what they really explain is
//     better (+0.3 dB on average, +1.7 on the normal test card), but took
//     6–20% more arithmetic for it: not adopted.
//   • AXIS. The largest column of C without the split channel, plus one
//     power step (a second gains up to 0.04 dB). Both are rescaled by the
//     remaining channels' own variance — taking the axis from C² minus the
//     split channel's outer product looks cheaper, but in f16 it cancels to
//     noise when the split channel dominates.
//   • REFIT of the line. Project on the axis, assign levels over a slightly
//     inset range (δ = 0.4), and regress the projections on the levels: three
//     moments give the end points. The split channel just takes its range,
//     inset by 6% (opaque) or 3% (translucent) at each end; a regression
//     there gains under 0.05 dB for 5% of the kernel.
//   • ENDPOINTS. `quant` handles every ISE range with one formula: the
//     lower half of a range is level(n, d) = ⌊n·step + d·digit⌋ for a trit
//     or quint d, the upper half mirrors it as 255 − u. 30% of endpoint 0's
//     rounding error is passed on to endpoint 1 with opposite sign, which
//     centres the error on the texels between them.
//   • QUANT_256 + 3-bit weights stays for opaque blocks spanning ≤ 18
//     levels: there the endpoint error dominates (0.5 dB on smooth normals).
//   • Weights are the uniformly rounded projection; the exact nearest-level
//     map (QUANT_16 levels are not quite uniform) measured +0.03..0.06 dB
//     for +15% GPU.
//   • Blue contraction: sum(e0.rgb) must not exceed sum(e1.rgb). The swap
//     happens before the weight pass, so no weight reflection is needed. In
//     dual plane only the first plane's channels swap — the second plane is
//     already ordered low → high.
//   • SHAPE. The block is sixteen vec4s (one per channel per 2×2 quad) in
//     registers; every per-texel pass is four vec4 operations. No texel
//     array, no loops, no register spills. Gray, opaque and translucent
//     blocks have a function each, so opaque content never pays for a fourth
//     channel; within a class the layouts share one path, because real
//     content mixes them in nearly every SIMD group.
//   • COST against the single-plane kernel before it (Arm malioc, Mesa
//     ir3 / ACO), content of one class: opaque colour ×0.87–0.90 on Mali,
//     ×0.91 on Adreno, ×0.96 the vector instructions on RDNA3; translucent
//     ×0.67–0.82, ×0.79, ×0.89. These are compiler estimates, not timings.
//   • f16 range: deviations are pre-scaled ×16 (a 1/255 span would square
//     into the subnormals; full-range sums stay ≤ 4096), and the covariance
//     is divided by its largest variance before anything is squared again.
//
// The host selects this module only when the device reports shader-f16,
// falling back to astc4x4.wgsl otherwise.
enable f16;
alias h = f16;
alias h2 = vec2<f16>;
alias h3 = vec3<f16>;
alias h4 = vec4<f16>;
struct Params { blocks_x: u32, blocks_y: u32, width: u32, height: u32, y0: u32, };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

// Float -> u32 for exact integers in [0, 2^23): x + 2^23 holds x in its
// mantissa, so bitcast(x + MAGIC) ^ MAGIC_BITS == x. WGSL's u32(float) is a
// SATURATING conversion (compares + selects around the convert).
const MAGIC = 8388608.0;
const MAGIC_BITS = 0x4B000000u;
fn hu(x: h) -> u32 { return bitcast<u32>(f32(x) + MAGIC) ^ MAGIC_BITS; }
fn hu3(x: h3) -> vec3<u32> { return bitcast<vec3<u32>>(vec3<f32>(x) + MAGIC) ^ vec3<u32>(MAGIC_BITS); }
fn hu4(x: h4) -> vec4<u32> { return bitcast<vec4<u32>>(vec4<f32>(x) + MAGIC) ^ vec4<u32>(MAGIC_BITS); }

// Horizontal reductions of one quad, and of a block given as four quads.
fn hmin(v: h4) -> h { return min(min(v.x, v.y), min(v.z, v.w)); }
fn hmax(v: h4) -> h { return max(max(v.x, v.y), max(v.z, v.w)); }
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }
fn bmin(a: h4, b: h4, c: h4, d: h4) -> h { return hmin(min(min(a, b), min(c, d))); }
fn bmax(a: h4, b: h4, c: h4, d: h4) -> h { return hmax(max(max(a, b), max(c, d))); }
fn bsum(a: h4, b: h4, c: h4, d: h4) -> h { return hsum((a + b) + (c + d)); }

// Σ of a channel in f32. The deviations below are taken in f32 too: Metal's
// fast-math reassociates an f16 mean subtraction and loses its low bits.
fn msum(a: h4, b: h4, c: h4, d: h4) -> f32 { let s = (vec4<f32>(a) + vec4<f32>(b)) + (vec4<f32>(c) + vec4<f32>(d)); return (s.x + s.y) + (s.z + s.w); }

// One 2×2 quad, one vec4 per channel, in textureGather component order:
// x = (0,1), y = (1,1), z = (1,0), w = (0,0).
struct Quad { r: h4, g: h4, b: h4, a: h4, };
fn load_quad(x: vec2<i32>, y: vec2<i32>) -> Quad {
  let p = h4(textureLoad(src_tex, vec2<i32>(x.x, y.y), 0));
  let q = h4(textureLoad(src_tex, vec2<i32>(x.y, y.y), 0));
  let r = h4(textureLoad(src_tex, vec2<i32>(x.y, y.x), 0));
  let s = h4(textureLoad(src_tex, vec2<i32>(x.x, y.x), 0));
  return Quad(h4(p.x, q.x, r.x, s.x), h4(p.y, q.y, r.y, s.y), h4(p.z, q.z, r.z, s.z), h4(p.w, q.w, r.w, s.w));
}

// ISE trit-block encoder: 5 trits → the 8-bit T field (the inverse of the
// spec's trit-block decode; all 243 tuples round-trip — see the ref tests).
fn trit_enc(t0: u32, t1: u32, t2: u32, t3: u32, t4: u32) -> u32 {
  let c = select(select((t2 << 4u) | (t1 << 2u) | t0, (t1 << 4u) | (t0 << 2u) | 3u, t2 == 2u), 12u | t0, t2 == 2u && t1 == 2u);
  return select(select((t4 << 7u) | (t3 << 5u) | c, (t3 << 7u) | 96u | c, t4 == 2u), ((c >> 2u) << 5u) | 28u | (c & 3u), t3 == 2u && t4 == 2u);
}

// ISE quint-block encoder: 3 quints → the 7-bit Q field (inverse of the
// spec's quint-block decode; all 125 tuples round-trip — see the ref tests).
fn quint_enc(q0: u32, q1: u32, q2: u32) -> u32 {
  let c = select((q1 << 3u) | q0, (q0 << 3u) | 5u, q1 == 4u);
  let r = select((q2 << 5u) | c, (c & 1u) | 6u | (c & 24u) | ((~c & 6u) << 4u), q2 == 4u);
  return select(r, select(6u | (q2 << 3u), 7u, q2 == 4u), q0 == 4u && q1 == 4u);
}

// Endpoint quantiser for every colour layout. x ∈ [0, 255] → lev, the level
// the decoder reconstructs, and ise, the integer-sequence value
// digit·2^bits + (n << 1 | upper-half bit). The lower half of a range is
// ⌊n·step + d·digit⌋ over n and the trit / quint d, the upper half its
// mirror image 255 − u; k = n·radix + d counts the levels, and
// k = ⌊u·scale + bias⌋ is within 1% of the optimal rounding.
//   QUANT_192: 4n + d,  d < 3   (every value but u ≡ 3 mod 4)
//   QUANT_160: 8n + ⌊1.5d⌋,  d < 5
//   QUANT_256: small, x rounded
struct Quant { lev: h3, ise: h3 };
fn quant(x: h3, dual: bool, small: bool) -> Quant {
  let up = x > h3(127.5);
  let u = select(x, h(255.0) - x, up);
  // (scale, bias, k max, 1/radix) and (radix, step, digit, digit weight).
  let q = select(h4(0.75, 0.66, 95.0, 0.3335), h4(0.625, 0.75, 79.0, 0.2002), dual);
  let r = select(h4(3.0, 4.0, 1.0, 64.0), h4(5.0, 8.0, 1.5, 32.0), dual);
  let k = min(floor(u * q.x + q.y), h3(q.z));
  let n = floor(k * q.w);
  let d = k - n * r.x;
  let l = floor(n * r.y + d * r.z);
  let e = floor(x + h(0.5));
  var o: Quant;
  o.lev = select(select(l, h(255.0) - l, up), e, small);
  o.ise = select(d * r.w + n * h(2.0) + select(h3(0.0), h3(1.0), up), e, small);
  return o;
}

// The translucent layouts: QUANT_192 as above, or QUANT_48 for two planes:
// ⌊16.25n + 5.5d⌋,  d < 3.
struct Quant4 { lev: h4, ise: h4 };
fn quant4(x: h4, dual: bool) -> Quant4 {
  let up = x > h4(127.5);
  let u = select(x, h(255.0) - x, up);
  let q = select(h3(0.75, 0.66, 95.0), h3(0.1849, 0.54, 23.0), dual);
  let r = select(h3(4.0, 1.0, 64.0), h3(16.25, 5.5, 16.0), dual);
  let k = min(floor(u * q.x + q.y), h4(q.z));
  let n = floor(k * h(0.3335));
  let d = k - n * h(3.0);
  let l = floor(n * r.x + d * r.y);
  return Quant4(select(l, h(255.0) - l, up), d * r.z + n * h(2.0) + select(h4(0.0), h4(1.0), up));
}

// Luminance weights of one quad: exact nearest entry of the QUANT_32 grid
// (unq = 2w for w ≤ 15, 2w + 2 for w ≥ 16 — a 4-wide gap at the middle, so
// uniform rounding is wrong there). x is the channel in [0, 1], sc = 64/span.
fn lum_weights(x: h4, l0: h, sc: h) -> vec4<u32> {
  let v = floor(x * h(255.0) + h(0.5)) - l0; // exact integers
  let u = min(v * sc, h4(64.0));
  let g = u * h(0.5);
  return hu4(select(max(floor(g - h(0.5)), h4(16.0)), min(floor(g + h(0.5)), h4(15.0)), u <= h4(32.0)));
}

// One-dimensional least squares for one plane. t = projections relative to
// their mean, tmin / tmax their extremes. Levels L come from the range
// inset by δ/2 = 0.2 of a level at each end (they stay in [0, lmax] without
// a clamp); the regression line t ≈ a + b·L gives the end points. All
// texels on one level: keep the extremes.
fn refit(t0: h4, t1: h4, t2: h4, t3: h4, tmin: h, tmax: h, lmax: h) -> h2 {
  let k = (lmax + h(0.4)) / max(tmax - tmin, h(0.02));
  let o = h(0.3) - tmin * k;
  let l0 = floor(t0 * k + o); let l1 = floor(t1 * k + o);
  let l2 = floor(t2 * k + o); let l3 = floor(t3 * k + o);
  let sL = bsum(l0, l1, l2, l3);
  let sLL = (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3));
  let sLt = (dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3));
  let den = sLL - sL * sL * h(1.0 / 16.0);
  let b = sLt / max(den, h(0.5));
  let a = sL * b * h(-1.0 / 16.0); // Σt = 0
  return select(h2(tmin, tmax), h2(a, a + b * lmax), den > h(0.7));
}

// One quad's weights as two half-rows: x = texels (0,0) (1,0), y = (0,1)
// (1,1), fields st = 16 or 8 apart. Dual plane interleaves 2 + 2 bits per
// texel, plane 1 first: the nibble w1 + 4·w2.
fn quad_weights(t: h4, s: h4, m1: h2, m2: h2, lmax: h, st: h) -> vec2<f32> {
  let w = floor(saturate(t * m1.x + m1.y) * lmax + h(0.5)) + h(4.0) * floor(saturate(s * m2.x + m2.y) * h(3.0) + h(0.5));
  return vec2<f32>(h2(w.w + w.z * st, w.x + w.y * st));
}

// ---------------- Luminance: CEM 0, 5-bit weights ----------------
fn luminance(r0: h4, r1: h4, r2: h4, r3: h4) -> vec4<u32> {
  var w0: u32; var w1: u32; var w2: u32; var w3: u32;
  // Scalar [0,255]-integer domain, end points at the exact extremes; 32
  // palette levels make a refit unnecessary.
  let lf0 = floor(bmin(r0, r1, r2, r3) * h(255.0) + h(0.5));
  let lf1 = floor(bmax(r0, r1, r2, r3) * h(255.0) + h(0.5));
  let L0 = hu(lf0);
  let L1 = hu(lf1);
  let sc = h(64.0) / max(lf1 - lf0, h(1.0)); // ≤ 64, no overflow; flat → all 0
  let a = lum_weights(r0, lf0, sc); let b = lum_weights(r1, lf0, sc);
  let c = lum_weights(r2, lf0, sc); let d = lum_weights(r3, lf0, sc);
  // Stream bit q = 5k + j for texel k = 4y + x lives at block bit 127 − q;
  // quad components are w = (0,0), z = (1,0), x = (0,1), y = (1,1).
  let s0 = a.w | (a.z << 5u) | (b.w << 10u) | (b.z << 15u) | (a.x << 20u) | (a.y << 25u) | (b.x << 30u);
  let s1 = (b.x >> 2u) | (b.y << 3u) | (c.w << 8u) | (c.z << 13u) | (d.w << 18u) | (d.z << 23u) | (c.x << 28u);
  let s2 = (c.x >> 4u) | (c.y << 1u) | (d.x << 6u) | (d.y << 11u);
  w0 = 0x253u | (L0 << 17u) | (L1 << 25u);
  w1 = (L1 >> 7u) | reverseBits(s2);
  w2 = reverseBits(s1);
  w3 = reverseBits(s0);
  return vec4<u32>(w0, w1, w2, w3);
}

// ---------------- Opaque colour: one or two planes ----------------
fn opaque_colour(r0: h4, r1: h4, r2: h4, r3: h4, g0: h4, g1: h4, g2: h4, g3: h4, b0: h4, b1: h4, b2: h4, b3: h4) -> vec4<u32> {
  var w0: u32; var w1: u32; var w2: u32; var w3: u32;
  // Deviations from the mean, ×16.
  let M = vec3<f32>(msum(r0, r1, r2, r3), msum(g0, g1, g2, g3), msum(b0, b1, b2, b3));
  let m = h3(M);
  let dr0 = h4(vec4<f32>(r0) * 16.0 - M.x); let dr1 = h4(vec4<f32>(r1) * 16.0 - M.x); let dr2 = h4(vec4<f32>(r2) * 16.0 - M.x); let dr3 = h4(vec4<f32>(r3) * 16.0 - M.x);
  let dg0 = h4(vec4<f32>(g0) * 16.0 - M.y); let dg1 = h4(vec4<f32>(g1) * 16.0 - M.y); let dg2 = h4(vec4<f32>(g2) * 16.0 - M.y); let dg3 = h4(vec4<f32>(g3) * 16.0 - M.y);
  let db0 = h4(vec4<f32>(b0) * 16.0 - M.z); let db1 = h4(vec4<f32>(b1) * 16.0 - M.z); let db2 = h4(vec4<f32>(b2) * 16.0 - M.z); let db3 = h4(vec4<f32>(b3) * 16.0 - M.z);
  // Covariance.
  let vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  let vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  let vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  let vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
  let vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
  let vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
  let nr = h(1.0) / max(max(vrr, max(vgg, vbb)), h(1e-3));
  // C as its diagonal D and off-diagonal K = (gb, rb, rg), so that C·v is
  // D·v + K.zxy·v.yzx + K.yzx·v.zxy.
  let D = h3(vrr, vgg, vbb) * nr;
  let K = h3(vgb, vrb, vrg) * nr;
  // Diagonal of its square.
  let D2 = D * D + K.zxy * K.zxy + K.yzx * K.yzx;
  // Plane decision (general kernel's header): lam = variance on the best
  // single line, lc[c] = on the best line with channel c removed (exact).
  let T = D.x + D.y + D.z;
  let S = D2.x + D2.y + D2.z;
  let lam = h(0.5) * (T + sqrt(max(h(2.0) * S - T * T, h(0.0))));
  let Tc = h3(T) - D;
  let Sc = (h3(S) - h(2.0) * D2) + D * D;
  let lc = h(0.5) * (Tc + sqrt(max(h(2.0) * Sc - Tc * Tc, h3(0.0))));
  let ex = lc + D;
  let em = max(ex.x, max(ex.y, ex.z));
  let dual = em * h(0.9375) - h(0.02) * nr > lam * h(224.0 / 225.0);
  let ch = select(select(0u, 1u, ex.y == em), 2u, ex.z == em);
  // one = one-hot mask of the split channel, 0 for a single plane.
  let one = select(h3(0.0), h3(1.0), vec3<bool>(dual) & (vec3<u32>(ch) == vec3<u32>(0u, 1u, 2u)));
  let rest = h3(1.0) - one;
  // Axis of the remaining channels: their largest covariance column, then
  // one power step. Both are rescaled by that channel's variance, which
  // keeps a faint line next to a dominant split channel in f16's range.
  let Dr = D * rest;
  let e = max(Dr.x, max(Dr.y, Dr.z));
  let j = Dr == h3(e);
  let re = h(1.0) / max(e, h(1e-4));
  var v = select(select(h3(K.y, K.x, D.z), h3(K.z, D.y, K.x), j.y), h3(D.x, K.z, K.y), j.x) * rest * re;
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * rest * re;
  let ax = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
  // Plane coordinates (t = first plane, s = split channel), then the refit.
  let t0 = dr0 * ax.x + dg0 * ax.y + db0 * ax.z;
  let t1 = dr1 * ax.x + dg1 * ax.y + db1 * ax.z;
  let t2 = dr2 * ax.x + dg2 * ax.y + db2 * ax.z;
  let t3 = dr3 * ax.x + dg3 * ax.y + db3 * ax.z;
  let s0 = dr0 * one.x + dg0 * one.y + db0 * one.z;
  let s1 = dr1 * one.x + dg1 * one.y + db1 * one.z;
  let s2 = dr2 * one.x + dg2 * one.y + db2 * one.z;
  let s3 = dr3 * one.x + dg3 * one.y + db3 * one.z;
  let tmin = bmin(t0, t1, t2, t3);
  let tmax = bmax(t0, t1, t2, t3);
  let small = !dual && tmax - tmin <= h(18.0 * 16.0 / 255.0);
  let lmax = select(select(h(15.0), h(7.0), small), h(3.0), dual);
  let et = refit(t0, t1, t2, t3, tmin, tmax, lmax);
  let smin = bmin(s0, s1, s2, s3);
  let smax = bmax(s0, s1, s2, s3);
  let es = h2(smin, smax) + (smax - smin) * h2(0.06, -0.06);
  // End points in [0, 255], quantised one after the other (see header).
  let mv = m * h(255.0 / 16.0);
  let axv = ax * h(255.0 / 16.0);
  let onv = one * h(255.0 / 16.0);
  let x0 = clamp(mv + et.x * axv + es.x * onv, h3(0.0), h3(255.0));
  let q0 = quant(x0, dual, small);
  let x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * h(0.3), h3(0.0), h3(255.0));
  let q1 = quant(x1, dual, small);
  // Blue-contraction ordering on the decoded levels.
  let sw = (one == h3(0.0)) & vec3<bool>(q0.lev.x + q0.lev.y + q0.lev.z > q1.lev.x + q1.lev.y + q1.lev.z);
  let E0 = select(q0.lev, q1.lev, sw);
  let E1 = select(q1.lev, q0.lev, sw);
  let I0 = hu3(select(q0.ise, q1.ise, sw));
  let I1 = hu3(select(q1.ise, q0.ise, sw));
  // Weight maps from the stored coordinates, w = saturate(t·m.x + m.y)·lmax,
  // using the decoded end points' positions on the axis.
  let e0 = (E0 - mv) * h(16.0 / 255.0);
  let de = (E1 - E0) * h(16.0 / 255.0);
  let dt = dot(de, ax);
  let ds = dot(de, one);
  let kt = select(h(0.0), h(1.0) / dt, abs(dt) > h(0.03));
  let ks = select(h(0.0), h(1.0) / ds, abs(ds) > h(0.03));
  let mt = h2(kt, -dot(e0, ax) * kt);
  let ms = h2(ks, -dot(e0, one) * ks);
  let st = select(h(16.0), h(8.0), small);
  let p0 = quad_weights(t0, s0, mt, ms, lmax, st); let p1 = quad_weights(t1, s1, mt, ms, lmax, st);
  let p2 = quad_weights(t2, s2, mt, ms, lmax, st); let p3 = quad_weights(t3, s3, mt, ms, lmax, st);
  // rows[y] = the four weights of row y; stream bit q → block bit 127 − q.
  let rows = bitcast<vec4<u32>>(vec4<f32>(p0, p2) + vec4<f32>(p1, p3) * f32(st * st) + MAGIC) ^ vec4<u32>(MAGIC_BITS);
  w2 = reverseBits(rows.z | (rows.w << 16u));
  w3 = reverseBits(rows.x | (rows.y << 16u));
  if (dual) {
    // Mode 0x442, CEM 8: QUANT_160, two quint groups of 3 × 5 bits + 7
    // from bit 17; the second plane's channel in bits 62–63.
    let a = I0 & vec3<u32>(31u); let b = I1 & vec3<u32>(31u);
    let q = quint_enc(I0.x >> 5u, I1.x >> 5u, I0.y >> 5u);
    let r = quint_enc(I1.y >> 5u, I0.z >> 5u, I1.z >> 5u);
    w0 = 0x10442u | (a.x << 17u) | ((q & 7u) << 22u) | (b.x << 25u) | ((q >> 3u) << 30u);
    w1 = a.y | (q & 0x60u) | (b.y << 7u) | ((r & 7u) << 12u) | (a.z << 15u) | ((r & 0x18u) << 17u) | (b.z << 22u) | ((r >> 5u) << 27u) | (ch << 30u);
  } else if (small) {
    // Mode 0x053, CEM 8: six bytes from bit 17.
    w0 = 0x10053u | (I0.x << 17u) | (I1.x << 25u);
    w1 = (I1.x >> 7u) | (I0.y << 1u) | (I1.y << 9u) | (I0.z << 17u) | (I1.z << 25u);
    w2 = (I1.z >> 7u) | reverseBits((rows.z >> 8u) | (rows.w << 4u));
    w3 = reverseBits(rows.x | (rows.y << 12u) | (rows.z << 24u));
  } else {
    // Mode 0x242, CEM 8: QUANT_192 trits, 46 bits from bit 17 — a group of
    // five values with its T field, then B1 with its lone trit.
    let a = I0 & vec3<u32>(63u); let b = I1 & vec3<u32>(63u);
    let t = trit_enc(I0.x >> 6u, I1.x >> 6u, I0.y >> 6u, I1.y >> 6u, I0.z >> 6u);
    w0 = 0x10242u | (a.x << 17u) | ((t & 3u) << 23u) | (b.x << 25u) | ((t >> 2u) << 31u);
    w1 = ((t >> 3u) & 1u) | (a.y << 1u) | ((t & 16u) << 3u) | (b.y << 8u) | ((t & 0x60u) << 9u) | (a.z << 16u) | ((t >> 7u) << 22u) | (I1.z << 23u);
  }
  return vec4<u32>(w0, w1, w2, w3);
}

// ---------------- Translucent: one or two planes ----------------
fn translucent(r0: h4, r1: h4, r2: h4, r3: h4, g0: h4, g1: h4, g2: h4, g3: h4, b0: h4, b1: h4, b2: h4, b3: h4, a0: h4, a1: h4, a2: h4, a3: h4) -> vec4<u32> {
  var w0: u32; var w1: u32; var w2: u32; var w3: u32;
  // Deviations from the mean, ×16.
  let M = vec4<f32>(msum(r0, r1, r2, r3), msum(g0, g1, g2, g3), msum(b0, b1, b2, b3), msum(a0, a1, a2, a3));
  let m = h4(M);
  let dr0 = h4(vec4<f32>(r0) * 16.0 - M.x); let dr1 = h4(vec4<f32>(r1) * 16.0 - M.x); let dr2 = h4(vec4<f32>(r2) * 16.0 - M.x); let dr3 = h4(vec4<f32>(r3) * 16.0 - M.x);
  let dg0 = h4(vec4<f32>(g0) * 16.0 - M.y); let dg1 = h4(vec4<f32>(g1) * 16.0 - M.y); let dg2 = h4(vec4<f32>(g2) * 16.0 - M.y); let dg3 = h4(vec4<f32>(g3) * 16.0 - M.y);
  let db0 = h4(vec4<f32>(b0) * 16.0 - M.z); let db1 = h4(vec4<f32>(b1) * 16.0 - M.z); let db2 = h4(vec4<f32>(b2) * 16.0 - M.z); let db3 = h4(vec4<f32>(b3) * 16.0 - M.z);
  let da0 = h4(vec4<f32>(a0) * 16.0 - M.w); let da1 = h4(vec4<f32>(a1) * 16.0 - M.w); let da2 = h4(vec4<f32>(a2) * 16.0 - M.w); let da3 = h4(vec4<f32>(a3) * 16.0 - M.w);
  // Covariance.
  let vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  let vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  let vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  let vaa = (dot(da0, da0) + dot(da1, da1)) + (dot(da2, da2) + dot(da3, da3));
  let vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
  let vba = (dot(db0, da0) + dot(db1, da1)) + (dot(db2, da2) + dot(db3, da3));
  let vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
  let vga = (dot(dg0, da0) + dot(dg1, da1)) + (dot(dg2, da2) + dot(dg3, da3));
  let vra = (dot(dr0, da0) + dot(dr1, da1)) + (dot(dr2, da2) + dot(dr3, da3));
  let vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
  let nr = h(1.0) / max(max(max(vrr, vgg), max(vbb, vaa)), h(1e-3));
  // C as its diagonal D and the off-diagonal pairs A = (rg, ba),
  // B = (rb, ga), C = (ra, gb), so that C·v is
  // D·v + A.xxyy·v.yxwz + B.xyxy·v.zwxy + C.xyyx·v.wzyx.
  let D = h4(vrr, vgg, vbb, vaa) * nr;
  let A = h2(vrg, vba) * nr;
  let B = h2(vrb, vga) * nr;
  let C = h2(vra, vgb) * nr;
  // Diagonal of its square.
  let D2 = (D * D + A.xxyy * A.xxyy) + (B.xyxy * B.xyxy + C.xyyx * C.xyyx);
  // Plane decision (see header): lam = variance on the best single line,
  // lc[c] = on the best line with channel c removed.
  let T = D.x + D.y + D.z + D.w;
  let S = D2.x + D2.y + D2.z + D2.w;
  let lam = h(0.5) * (T + sqrt(max(h(2.0) * S - T * T, h(0.0))));
  let Tc = h4(T) - D;
  let Sc = (h4(S) - h(2.0) * D2) + D * D;
  let lc = h(0.5) * (Tc + sqrt(max(h(2.0) * Sc - Tc * Tc, h4(0.0))));
  let ex = lc + D;
  let em = max(max(ex.x, ex.y), max(ex.z, ex.w));
  let dual = em * h(0.9375) - h(0.35) * nr > lam * h(48.0 / 49.0);
  var ch = select(0u, 1u, ex.y == em);
  ch = select(ch, 2u, ex.z == em);
  ch = select(ch, 3u, ex.w == em);
  // one = one-hot mask of the split channel, 0 for a single plane.
  let one = select(h4(0.0), h4(1.0), vec4<bool>(dual) & (vec4<u32>(ch) == vec4<u32>(0u, 1u, 2u, 3u)));
  let rest = h4(1.0) - one;
  // Axis of the remaining channels: their largest covariance column, then
  // one power step. Both are rescaled by that channel's variance, which
  // keeps a faint line next to a dominant split channel in f16's range.
  let Dr = D * rest;
  let e = max(max(Dr.x, Dr.y), max(Dr.z, Dr.w));
  let j = Dr == h4(e);
  let re = h(1.0) / max(e, h(1e-4));
  var v = select(select(select(h4(C.x, B.y, A.y, D.w), h4(B.x, C.y, D.z, A.y), j.z), h4(A.x, D.y, C.y, B.y), j.y), h4(D.x, A.x, B.x, C.x), j.x) * rest * re;
  v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
  let ax = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
  // Plane coordinates (t = first plane, s = split channel), then the refit.
  let t0 = (dr0 * ax.x + dg0 * ax.y) + (db0 * ax.z + da0 * ax.w);
  let t1 = (dr1 * ax.x + dg1 * ax.y) + (db1 * ax.z + da1 * ax.w);
  let t2 = (dr2 * ax.x + dg2 * ax.y) + (db2 * ax.z + da2 * ax.w);
  let t3 = (dr3 * ax.x + dg3 * ax.y) + (db3 * ax.z + da3 * ax.w);
  let s0 = (dr0 * one.x + dg0 * one.y) + (db0 * one.z + da0 * one.w);
  let s1 = (dr1 * one.x + dg1 * one.y) + (db1 * one.z + da1 * one.w);
  let s2 = (dr2 * one.x + dg2 * one.y) + (db2 * one.z + da2 * one.w);
  let s3 = (dr3 * one.x + dg3 * one.y) + (db3 * one.z + da3 * one.w);
  let lmax = select(h(7.0), h(3.0), dual);
  let et = refit(t0, t1, t2, t3, bmin(t0, t1, t2, t3), bmax(t0, t1, t2, t3), lmax);
  let smin = bmin(s0, s1, s2, s3);
  let smax = bmax(s0, s1, s2, s3);
  let es = h2(smin, smax) + (smax - smin) * h2(0.03, -0.03);
  // End points in [0, 255], quantised one after the other (see header).
  let mv = m * h(255.0 / 16.0);
  let axv = ax * h(255.0 / 16.0);
  let onv = one * h(255.0 / 16.0);
  let x0 = clamp(mv + et.x * axv + es.x * onv, h4(0.0), h4(255.0));
  let q0 = quant4(x0, dual);
  let x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * h(0.3), h4(0.0), h4(255.0));
  let q1 = quant4(x1, dual);
  // Blue-contraction ordering on the decoded levels.
  let sw = (one == h4(0.0)) & vec4<bool>(q0.lev.x + q0.lev.y + q0.lev.z > q1.lev.x + q1.lev.y + q1.lev.z);
  let E0 = select(q0.lev, q1.lev, sw);
  let E1 = select(q1.lev, q0.lev, sw);
  let I0 = hu4(select(q0.ise, q1.ise, sw));
  let I1 = hu4(select(q1.ise, q0.ise, sw));
  // Weight maps from the stored coordinates, w = saturate(t·m.x + m.y)·lmax,
  // using the decoded end points' positions on the axis.
  let e0 = (E0 - mv) * h(16.0 / 255.0);
  let de = (E1 - E0) * h(16.0 / 255.0);
  let dt = dot(de, ax);
  let ds = dot(de, one);
  let kt = select(h(0.0), h(1.0) / dt, abs(dt) > h(0.03));
  let ks = select(h(0.0), h(1.0) / ds, abs(ds) > h(0.03));
  let mt = h2(kt, -dot(e0, ax) * kt);
  let ms = h2(ks, -dot(e0, one) * ks);
  let st = select(h(8.0), h(16.0), dual);
  let p0 = quad_weights(t0, s0, mt, ms, lmax, st); let p1 = quad_weights(t1, s1, mt, ms, lmax, st);
  let p2 = quad_weights(t2, s2, mt, ms, lmax, st); let p3 = quad_weights(t3, s3, mt, ms, lmax, st);
  // rows[y] = the four weights of row y; stream bit q → block bit 127 − q.
  let rows = bitcast<vec4<u32>>(vec4<f32>(p0, p2) + vec4<f32>(p1, p3) * f32(st * st) + MAGIC) ^ vec4<u32>(MAGIC_BITS);
  let nb = select(6u, 4u, dual);
  let low = vec4<u32>(select(63u, 15u, dual));
  let a = I0 & low; let b = I1 & low;
  let da = I0 >> vec4<u32>(nb); let db = I1 >> vec4<u32>(nb);
  // Trit ranges: groups of five values, each followed by its slice of the
  // group's T field.
  let t = trit_enc(da.x, db.x, da.y, db.y, da.z);
  let u = trit_enc(db.z, da.w, db.w, 0u, 0u);
  if (dual) {
    // Mode 0x442, CEM 12: QUANT_48, 45 bits from bit 17; the second
    // plane's channel in bits 62–63.
    w0 = 0x18442u | (a.x << 17u) | ((t & 3u) << 21u) | (b.x << 23u) | ((t & 12u) << 25u) | (a.y << 29u);
    w1 = (a.y >> 3u) | ((t & 16u) >> 3u) | (b.y << 2u) | ((t & 0x60u) << 1u) | (a.z << 8u) | ((t >> 7u) << 12u)
      | (b.z << 13u) | ((u & 3u) << 17u) | (a.w << 19u) | ((u & 12u) << 21u) | (b.w << 25u) | ((u & 16u) << 25u) | (ch << 30u);
    w2 = reverseBits(rows.z | (rows.w << 16u));
    w3 = reverseBits(rows.x | (rows.y << 16u));
  } else {
    // Mode 0x053, CEM 12: QUANT_192, 61 bits from bit 17.
    w0 = 0x18053u | (a.x << 17u) | ((t & 3u) << 23u) | (b.x << 25u) | ((t >> 2u) << 31u);
    w1 = ((t >> 3u) & 1u) | (a.y << 1u) | ((t & 16u) << 3u) | (b.y << 8u) | ((t & 0x60u) << 9u) | (a.z << 16u) | ((t >> 7u) << 22u) | (b.z << 23u) | ((u & 3u) << 29u) | (a.w << 31u);
    w2 = (a.w >> 1u) | ((u & 12u) << 3u) | (b.w << 7u) | ((u & 16u) << 9u) | reverseBits((rows.z >> 8u) | (rows.w << 4u));
    w3 = reverseBits(rows.x | (rows.y << 12u) | (rows.z << 24u));
  }
  return vec4<u32>(w0, w1, w2, w3);
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid_raw: vec3<u32>) {
  // Row-band encodes dispatch a slice of the block grid starting at row y0.
  let gid = vec3<u32>(gid_raw.x, gid_raw.y + params.y0, gid_raw.z);
  if (gid.x >= params.blocks_x || gid.y >= params.blocks_y) { return; }
  let bi = gid.y * params.blocks_x + gid.x;
  let base = vec2<i32>(i32(gid.x) * 4, i32(gid.y) * 4);

  // The block as four 2×2 quads per channel (quad 1 = top right, 2 = bottom
  // left, 3 = bottom right). Edge blocks repeat the last row / column.
  let xs = min(vec4<i32>(base.x) + vec4<i32>(0, 1, 2, 3), vec4<i32>(i32(params.width) - 1));
  let ys = min(vec4<i32>(base.y) + vec4<i32>(0, 1, 2, 3), vec4<i32>(i32(params.height) - 1));
  let c0 = load_quad(xs.xy, ys.xy); let r0 = c0.r; let g0 = c0.g; let b0 = c0.b; let a0 = c0.a;
  let c1 = load_quad(xs.zw, ys.xy); let r1 = c1.r; let g1 = c1.g; let b1 = c1.b; let a1 = c1.a;
  let c2 = load_quad(xs.xy, ys.zw); let r2 = c2.r; let g2 = c2.g; let b2 = c2.b; let a2 = c2.a;
  let c3 = load_quad(xs.zw, ys.zw); let r3 = c3.r; let g3 = c3.g; let b3 = c3.b; let a3 = c3.a;
  let opaque = all(min(min(a0, a1), min(a2, a3)) == h4(1.0));
  let gray = all(r0 == g0) && all(r0 == b0) && all(r1 == g1) && all(r1 == b1) && all(r2 == g2) && all(r2 == b2) && all(r3 == g3) && all(r3 == b3);

  var w: vec4<u32>;
  if (!opaque) {
    w = translucent(r0, r1, r2, r3, g0, g1, g2, g3, b0, b1, b2, b3, a0, a1, a2, a3);
  } else if (gray) {
    w = luminance(r0, r1, r2, r3);
  } else {
    w = opaque_colour(r0, r1, r2, r3, g0, g1, g2, g3, b0, b1, b2, b3);
  }

  let o = bi * 4u;
  dst[o] = w.x; dst[o + 1u] = w.y; dst[o + 2u] = w.z; dst[o + 3u] = w.w;
}
