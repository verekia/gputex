#version 300 es
// ASTC 4×4 LDR fragment-shader encoder — WebGL2 port of astc4x4.wgsl.
//
// One fragment per 4×4 block → 16-byte block as 4 × u32 in outColor. A
// statement-for-statement port: same block layouts, same arithmetic. Design
// and measurements are documented in astc4x4_fast_f16.wgsl, the bit-level
// formats in astc4x4_ref.ts.

precision highp float;
precision highp int;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFlipY;

layout(location = 0) out uvec4 outColor;

// GLSL ES 3.00 has no bitfieldReverse; classic 5-step swap.
uint rev32(uint x) {
  uint v = x;
  v = ((v & 0x55555555u) << 1) | ((v >> 1) & 0x55555555u);
  v = ((v & 0x33333333u) << 2) | ((v >> 2) & 0x33333333u);
  v = ((v & 0x0F0F0F0Fu) << 4) | ((v >> 4) & 0x0F0F0F0Fu);
  v = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
  return (v << 16) | (v >> 16);
}

// Horizontal reductions of one quad, and of a block given as four quads.
float hmin(vec4 v) { return min(min(v.x, v.y), min(v.z, v.w)); }
float hmax(vec4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
float hsum(vec4 v) { return (v.x + v.y) + (v.z + v.w); }
float bmin(vec4 a, vec4 b, vec4 c, vec4 d) { return hmin(min(min(a, b), min(c, d))); }
float bmax(vec4 a, vec4 b, vec4 c, vec4 d) { return hmax(max(max(a, b), max(c, d))); }
float bsum(vec4 a, vec4 b, vec4 c, vec4 d) { return hsum((a + b) + (c + d)); }

// One 2×2 quad, one vec4 per channel: x = (0,1), y = (1,1), z = (1,0),
// w = (0,0) (textureGather component order, as in the WGSL).
struct Quad { vec4 r; vec4 g; vec4 b; vec4 a; };
vec4 texel(int x, int y) {
  return texelFetch(uSrc, ivec2(x, (uFlipY != 0) ? (uSrcSize.y - 1 - y) : y), 0);
}
Quad load_quad(ivec2 x, ivec2 y) {
  vec4 p = texel(x.x, y.y);
  vec4 q = texel(x.y, y.y);
  vec4 r = texel(x.y, y.x);
  vec4 s = texel(x.x, y.x);
  return Quad(vec4(p.x, q.x, r.x, s.x), vec4(p.y, q.y, r.y, s.y), vec4(p.z, q.z, r.z, s.z), vec4(p.w, q.w, r.w, s.w));
}

// ISE trit-block encoder: 5 trits → the 8-bit T field (the inverse of the
// spec's trit-block decode; all 243 tuples round-trip — see the ref tests).
uint trit_enc(uint t0, uint t1, uint t2, uint t3, uint t4) {
  uint c = (t2 == 2u && t1 == 2u ? 12u | t0 : (t2 == 2u ? (t1 << 4u) | (t0 << 2u) | 3u : (t2 << 4u) | (t1 << 2u) | t0));
  return (t3 == 2u && t4 == 2u ? ((c >> 2u) << 5u) | 28u | (c & 3u) : (t4 == 2u ? (t3 << 7u) | 96u | c : (t4 << 7u) | (t3 << 5u) | c));
}

// ISE quint-block encoder: 3 quints → the 7-bit Q field (inverse of the
// spec's quint-block decode; all 125 tuples round-trip — see the ref tests).
uint quint_enc(uint q0, uint q1, uint q2) {
  uint c = (q1 == 4u ? (q0 << 3u) | 5u : (q1 << 3u) | q0);
  uint r = (q2 == 4u ? (c & 1u) | 6u | (c & 24u) | ((~c & 6u) << 4u) : (q2 << 5u) | c);
  return (q0 == 4u && q1 == 4u ? (q2 == 4u ? 7u : 6u | (q2 << 3u)) : r);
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
struct Quant { vec3 lev; vec3 ise; };
Quant quant(vec3 x, bool dual, bool small) {
  bvec3 up = greaterThan(x, vec3(127.5));
  vec3 u = mix(x, 255.0 - x, up);
  // (scale, bias, k max, 1/radix) and (radix, step, digit, digit weight).
  vec4 q = (dual ? vec4(0.625, 0.75, 79.0, 0.2002) : vec4(0.75, 0.66, 95.0, 0.3335));
  vec4 r = (dual ? vec4(5.0, 8.0, 1.5, 32.0) : vec4(3.0, 4.0, 1.0, 64.0));
  vec3 k = min(floor(u * q.x + q.y), vec3(q.z));
  vec3 n = floor(k * q.w);
  vec3 d = k - n * r.x;
  vec3 l = floor(n * r.y + d * r.z);
  vec3 e = floor(x + 0.5);
  Quant o;
  o.lev = (small ? e : mix(l, 255.0 - l, up));
  o.ise = (small ? e : d * r.w + n * 2.0 + mix(vec3(0.0), vec3(1.0), up));
  return o;
}

// The translucent layouts: QUANT_192 as above, or QUANT_48 for two planes:
// ⌊16.25n + 5.5d⌋,  d < 3.
struct Quant4 { vec4 lev; vec4 ise; };
Quant4 quant4(vec4 x, bool dual) {
  bvec4 up = greaterThan(x, vec4(127.5));
  vec4 u = mix(x, 255.0 - x, up);
  vec3 q = (dual ? vec3(0.1849, 0.54, 23.0) : vec3(0.75, 0.66, 95.0));
  vec3 r = (dual ? vec3(16.25, 5.5, 16.0) : vec3(4.0, 1.0, 64.0));
  vec4 k = min(floor(u * q.x + q.y), vec4(q.z));
  vec4 n = floor(k * 0.3335);
  vec4 d = k - n * 3.0;
  vec4 l = floor(n * r.x + d * r.y);
  return Quant4(mix(l, 255.0 - l, up), d * r.z + n * 2.0 + mix(vec4(0.0), vec4(1.0), up));
}

// Luminance weights of one quad: exact nearest entry of the QUANT_32 grid
// (unq = 2w for w ≤ 15, 2w + 2 for w ≥ 16 — a 4-wide gap at the middle, so
// uniform rounding is wrong there). x is the channel in [0, 1], sc = 64/span.
uvec4 lum_weights(vec4 x, float l0, float sc) {
  vec4 v = floor(x * 255.0 + 0.5) - l0; // exact integers
  vec4 u = min(v * sc, vec4(64.0));
  vec4 g = u * 0.5;
  return uvec4(mix(max(floor(g - 0.5), vec4(16.0)), min(floor(g + 0.5), vec4(15.0)), lessThanEqual(u, vec4(32.0))));
}

// One-dimensional least squares for one plane. t = projections relative to
// their mean, tmin / tmax their extremes. Levels L come from the range
// inset by δ/2 = 0.2 of a level at each end (they stay in [0, lmax] without
// a clamp); the regression line t ≈ a + b·L gives the end points. All
// texels on one level: keep the extremes.
vec2 refit(vec4 t0, vec4 t1, vec4 t2, vec4 t3, float tmin, float tmax, float lmax) {
  float k = (lmax + 0.4) / max(tmax - tmin, 0.02);
  float o = 0.3 - tmin * k;
  vec4 l0 = floor(t0 * k + o); vec4 l1 = floor(t1 * k + o);
  vec4 l2 = floor(t2 * k + o); vec4 l3 = floor(t3 * k + o);
  float sL = bsum(l0, l1, l2, l3);
  float sLL = (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3));
  float sLt = (dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3));
  float den = sLL - sL * sL * (1.0 / 16.0);
  float b = sLt / max(den, 0.5);
  float a = sL * b * (-1.0 / 16.0); // Σt = 0
  return (den > 0.7 ? vec2(a, a + b * lmax) : vec2(tmin, tmax));
}

// One quad's weights as two half-rows: x = texels (0,0) (1,0), y = (0,1)
// (1,1), fields st = 16 or 8 apart. Dual plane interleaves 2 + 2 bits per
// texel, plane 1 first: the nibble w1 + 4·w2.
vec2 quad_weights(vec4 t, vec4 s, vec2 m1, vec2 m2, float lmax, float st) {
  vec4 w = floor(clamp(t * m1.x + m1.y, 0.0, 1.0) * lmax + 0.5) + 4.0 * floor(clamp(s * m2.x + m2.y, 0.0, 1.0) * 3.0 + 0.5);
  return vec2(w.w + w.z * st, w.x + w.y * st);
}

// ---------------- Luminance: CEM 0, 5-bit weights ----------------
uvec4 luminance(vec4 r0, vec4 r1, vec4 r2, vec4 r3) {
  uint w0 = 0u; uint w1 = 0u; uint w2 = 0u; uint w3 = 0u;
  // Scalar [0,255]-integer domain, end points at the exact extremes; 32
  // palette levels make a refit unnecessary.
  float lf0 = floor(bmin(r0, r1, r2, r3) * 255.0 + 0.5);
  float lf1 = floor(bmax(r0, r1, r2, r3) * 255.0 + 0.5);
  uint L0 = uint(lf0);
  uint L1 = uint(lf1);
  float sc = 64.0 / max(lf1 - lf0, 1.0); // ≤ 64, no overflow; flat → all 0
  uvec4 a = lum_weights(r0, lf0, sc); uvec4 b = lum_weights(r1, lf0, sc);
  uvec4 c = lum_weights(r2, lf0, sc); uvec4 d = lum_weights(r3, lf0, sc);
  // Stream bit q = 5k + j for texel k = 4y + x lives at block bit 127 − q;
  // quad components are w = (0,0), z = (1,0), x = (0,1), y = (1,1).
  uint s0 = a.w | (a.z << 5u) | (b.w << 10u) | (b.z << 15u) | (a.x << 20u) | (a.y << 25u) | (b.x << 30u);
  uint s1 = (b.x >> 2u) | (b.y << 3u) | (c.w << 8u) | (c.z << 13u) | (d.w << 18u) | (d.z << 23u) | (c.x << 28u);
  uint s2 = (c.x >> 4u) | (c.y << 1u) | (d.x << 6u) | (d.y << 11u);
  w0 = 0x253u | (L0 << 17u) | (L1 << 25u);
  w1 = (L1 >> 7u) | rev32(s2);
  w2 = rev32(s1);
  w3 = rev32(s0);
  return uvec4(w0, w1, w2, w3);
}

// ---------------- Opaque colour: one or two planes ----------------
uvec4 opaque_colour(vec4 r0, vec4 r1, vec4 r2, vec4 r3, vec4 g0, vec4 g1, vec4 g2, vec4 g3, vec4 b0, vec4 b1, vec4 b2, vec4 b3) {
  uint w0 = 0u; uint w1 = 0u; uint w2 = 0u; uint w3 = 0u;
  // Deviations from the mean, ×16.
  vec3 m = vec3(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3));
  vec4 dr0 = r0 * 16.0 - m.x; vec4 dr1 = r1 * 16.0 - m.x; vec4 dr2 = r2 * 16.0 - m.x; vec4 dr3 = r3 * 16.0 - m.x;
  vec4 dg0 = g0 * 16.0 - m.y; vec4 dg1 = g1 * 16.0 - m.y; vec4 dg2 = g2 * 16.0 - m.y; vec4 dg3 = g3 * 16.0 - m.y;
  vec4 db0 = b0 * 16.0 - m.z; vec4 db1 = b1 * 16.0 - m.z; vec4 db2 = b2 * 16.0 - m.z; vec4 db3 = b3 * 16.0 - m.z;
  // Covariance.
  float vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  float vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  float vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  float vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
  float vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
  float vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
  float nr = 1.0 / max(max(vrr, max(vgg, vbb)), 1e-3);
  // C as its diagonal D and off-diagonal K = (gb, rb, rg), so that C·v is
  // D·v + K.zxy·v.yzx + K.yzx·v.zxy.
  vec3 D = vec3(vrr, vgg, vbb) * nr;
  vec3 K = vec3(vgb, vrb, vrg) * nr;
  // Diagonal of its square.
  vec3 D2 = D * D + K.zxy * K.zxy + K.yzx * K.yzx;
  // Plane decision (general kernel's header): lam = variance on the best
  // single line, lc[c] = on the best line with channel c removed (exact).
  float T = D.x + D.y + D.z;
  float S = D2.x + D2.y + D2.z;
  float lam = 0.5 * (T + sqrt(max(2.0 * S - T * T, 0.0)));
  vec3 Tc = vec3(T) - D;
  vec3 Sc = (vec3(S) - 2.0 * D2) + D * D;
  vec3 lc = 0.5 * (Tc + sqrt(max(2.0 * Sc - Tc * Tc, vec3(0.0))));
  vec3 ex = lc + D;
  float em = max(ex.x, max(ex.y, ex.z));
  bool dual = em * 0.9375 - 0.02 * nr > lam * (224.0 / 225.0);
  uint ch = (ex.z == em ? 2u : (ex.y == em ? 1u : 0u));
  // one = one-hot mask of the split channel, 0 for a single plane.
  vec3 one = mix(vec3(0.0), vec3(1.0), bvec3(vec3(bvec3(dual)) * vec3(equal(uvec3(ch), uvec3(0u, 1u, 2u)))));
  vec3 rest = vec3(1.0) - one;
  // Axis of the remaining channels: their largest covariance column, then
  // one power step. Both are rescaled by that channel's variance, which
  // keeps a faint line next to a dominant split channel in f16's range.
  vec3 Dr = D * rest;
  float e = max(Dr.x, max(Dr.y, Dr.z));
  bvec3 j = equal(Dr, vec3(e));
  float re = 1.0 / max(e, 1e-4);
  vec3 v = (j.x ? vec3(D.x, K.z, K.y) : (j.y ? vec3(K.z, D.y, K.x) : vec3(K.y, K.x, D.z))) * rest * re;
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * rest * re;
  vec3 ax = v * inversesqrt(max(dot(v, v), 6.2e-5));
  // Plane coordinates (t = first plane, s = split channel), then the refit.
  vec4 t0 = dr0 * ax.x + dg0 * ax.y + db0 * ax.z;
  vec4 t1 = dr1 * ax.x + dg1 * ax.y + db1 * ax.z;
  vec4 t2 = dr2 * ax.x + dg2 * ax.y + db2 * ax.z;
  vec4 t3 = dr3 * ax.x + dg3 * ax.y + db3 * ax.z;
  vec4 s0 = dr0 * one.x + dg0 * one.y + db0 * one.z;
  vec4 s1 = dr1 * one.x + dg1 * one.y + db1 * one.z;
  vec4 s2 = dr2 * one.x + dg2 * one.y + db2 * one.z;
  vec4 s3 = dr3 * one.x + dg3 * one.y + db3 * one.z;
  float tmin = bmin(t0, t1, t2, t3);
  float tmax = bmax(t0, t1, t2, t3);
  bool small = !dual && tmax - tmin <= 18.0 * 16.0 / 255.0;
  float lmax = (dual ? 3.0 : (small ? 7.0 : 15.0));
  vec2 et = refit(t0, t1, t2, t3, tmin, tmax, lmax);
  float smin = bmin(s0, s1, s2, s3);
  float smax = bmax(s0, s1, s2, s3);
  vec2 es = vec2(smin, smax) + (smax - smin) * vec2(0.06, -0.06);
  // End points in [0, 255], quantised one after the other (see header).
  vec3 mv = m * (255.0 / 16.0);
  vec3 axv = ax * (255.0 / 16.0);
  vec3 onv = one * (255.0 / 16.0);
  vec3 x0 = clamp(mv + et.x * axv + es.x * onv, vec3(0.0), vec3(255.0));
  Quant q0 = quant(x0, dual, small);
  vec3 x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * 0.3, vec3(0.0), vec3(255.0));
  Quant q1 = quant(x1, dual, small);
  // Blue-contraction ordering on the decoded levels.
  bvec3 sw = bvec3(vec3(equal(one, vec3(0.0))) * vec3(bvec3(q0.lev.x + q0.lev.y + q0.lev.z > q1.lev.x + q1.lev.y + q1.lev.z)));
  vec3 E0 = mix(q0.lev, q1.lev, sw);
  vec3 E1 = mix(q1.lev, q0.lev, sw);
  uvec3 I0 = uvec3(mix(q0.ise, q1.ise, sw));
  uvec3 I1 = uvec3(mix(q1.ise, q0.ise, sw));
  // Weight maps from the stored coordinates, w = saturate(t·m.x + m.y)·lmax,
  // using the decoded end points' positions on the axis.
  vec3 e0 = (E0 - mv) * (16.0 / 255.0);
  vec3 de = (E1 - E0) * (16.0 / 255.0);
  float dt = dot(de, ax);
  float ds = dot(de, one);
  float kt = (abs(dt) > 0.03 ? 1.0 / dt : 0.0);
  float ks = (abs(ds) > 0.03 ? 1.0 / ds : 0.0);
  vec2 mt = vec2(kt, -dot(e0, ax) * kt);
  vec2 ms = vec2(ks, -dot(e0, one) * ks);
  float st = (small ? 8.0 : 16.0);
  vec2 p0 = quad_weights(t0, s0, mt, ms, lmax, st); vec2 p1 = quad_weights(t1, s1, mt, ms, lmax, st);
  vec2 p2 = quad_weights(t2, s2, mt, ms, lmax, st); vec2 p3 = quad_weights(t3, s3, mt, ms, lmax, st);
  // rows[y] = the four weights of row y; stream bit q → block bit 127 − q.
  uvec4 rows = uvec4(vec4(p0, p2) + vec4(p1, p3) * (st * st));
  w2 = rev32(rows.z | (rows.w << 16u));
  w3 = rev32(rows.x | (rows.y << 16u));
  if (dual) {
    // Mode 0x442, CEM 8: QUANT_160, two quint groups of 3 × 5 bits + 7
    // from bit 17; the second plane's channel in bits 62–63.
    uvec3 a = I0 & uvec3(31u); uvec3 b = I1 & uvec3(31u);
    uint q = quint_enc(I0.x >> 5u, I1.x >> 5u, I0.y >> 5u);
    uint r = quint_enc(I1.y >> 5u, I0.z >> 5u, I1.z >> 5u);
    w0 = 0x10442u | (a.x << 17u) | ((q & 7u) << 22u) | (b.x << 25u) | ((q >> 3u) << 30u);
    w1 = a.y | (q & 0x60u) | (b.y << 7u) | ((r & 7u) << 12u) | (a.z << 15u) | ((r & 0x18u) << 17u) | (b.z << 22u) | ((r >> 5u) << 27u) | (ch << 30u);
  } else if (small) {
    // Mode 0x053, CEM 8: six bytes from bit 17.
    w0 = 0x10053u | (I0.x << 17u) | (I1.x << 25u);
    w1 = (I1.x >> 7u) | (I0.y << 1u) | (I1.y << 9u) | (I0.z << 17u) | (I1.z << 25u);
    w2 = (I1.z >> 7u) | rev32((rows.z >> 8u) | (rows.w << 4u));
    w3 = rev32(rows.x | (rows.y << 12u) | (rows.z << 24u));
  } else {
    // Mode 0x242, CEM 8: QUANT_192 trits, 46 bits from bit 17 — a group of
    // five values with its T field, then B1 with its lone trit.
    uvec3 a = I0 & uvec3(63u); uvec3 b = I1 & uvec3(63u);
    uint t = trit_enc(I0.x >> 6u, I1.x >> 6u, I0.y >> 6u, I1.y >> 6u, I0.z >> 6u);
    w0 = 0x10242u | (a.x << 17u) | ((t & 3u) << 23u) | (b.x << 25u) | ((t >> 2u) << 31u);
    w1 = ((t >> 3u) & 1u) | (a.y << 1u) | ((t & 16u) << 3u) | (b.y << 8u) | ((t & 0x60u) << 9u) | (a.z << 16u) | ((t >> 7u) << 22u) | (I1.z << 23u);
  }
  return uvec4(w0, w1, w2, w3);
}

// ---------------- Translucent: one or two planes ----------------
uvec4 translucent(vec4 r0, vec4 r1, vec4 r2, vec4 r3, vec4 g0, vec4 g1, vec4 g2, vec4 g3, vec4 b0, vec4 b1, vec4 b2, vec4 b3, vec4 a0, vec4 a1, vec4 a2, vec4 a3) {
  uint w0 = 0u; uint w1 = 0u; uint w2 = 0u; uint w3 = 0u;
  // Deviations from the mean, ×16.
  vec4 m = vec4(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3), bsum(a0, a1, a2, a3));
  vec4 dr0 = r0 * 16.0 - m.x; vec4 dr1 = r1 * 16.0 - m.x; vec4 dr2 = r2 * 16.0 - m.x; vec4 dr3 = r3 * 16.0 - m.x;
  vec4 dg0 = g0 * 16.0 - m.y; vec4 dg1 = g1 * 16.0 - m.y; vec4 dg2 = g2 * 16.0 - m.y; vec4 dg3 = g3 * 16.0 - m.y;
  vec4 db0 = b0 * 16.0 - m.z; vec4 db1 = b1 * 16.0 - m.z; vec4 db2 = b2 * 16.0 - m.z; vec4 db3 = b3 * 16.0 - m.z;
  vec4 da0 = a0 * 16.0 - m.w; vec4 da1 = a1 * 16.0 - m.w; vec4 da2 = a2 * 16.0 - m.w; vec4 da3 = a3 * 16.0 - m.w;
  // Covariance.
  float vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  float vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  float vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  float vaa = (dot(da0, da0) + dot(da1, da1)) + (dot(da2, da2) + dot(da3, da3));
  float vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
  float vba = (dot(db0, da0) + dot(db1, da1)) + (dot(db2, da2) + dot(db3, da3));
  float vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
  float vga = (dot(dg0, da0) + dot(dg1, da1)) + (dot(dg2, da2) + dot(dg3, da3));
  float vra = (dot(dr0, da0) + dot(dr1, da1)) + (dot(dr2, da2) + dot(dr3, da3));
  float vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
  float nr = 1.0 / max(max(max(vrr, vgg), max(vbb, vaa)), 1e-3);
  // C as its diagonal D and the off-diagonal pairs A = (rg, ba),
  // B = (rb, ga), C = (ra, gb), so that C·v is
  // D·v + A.xxyy·v.yxwz + B.xyxy·v.zwxy + C.xyyx·v.wzyx.
  vec4 D = vec4(vrr, vgg, vbb, vaa) * nr;
  vec2 A = vec2(vrg, vba) * nr;
  vec2 B = vec2(vrb, vga) * nr;
  vec2 C = vec2(vra, vgb) * nr;
  // Diagonal of its square.
  vec4 D2 = (D * D + A.xxyy * A.xxyy) + (B.xyxy * B.xyxy + C.xyyx * C.xyyx);
  // Plane decision (see header): lam = variance on the best single line,
  // lc[c] = on the best line with channel c removed.
  float T = D.x + D.y + D.z + D.w;
  float S = D2.x + D2.y + D2.z + D2.w;
  float lam = 0.5 * (T + sqrt(max(2.0 * S - T * T, 0.0)));
  vec4 Tc = vec4(T) - D;
  vec4 Sc = (vec4(S) - 2.0 * D2) + D * D;
  vec4 lc = 0.5 * (Tc + sqrt(max(2.0 * Sc - Tc * Tc, vec4(0.0))));
  vec4 ex = lc + D;
  float em = max(max(ex.x, ex.y), max(ex.z, ex.w));
  bool dual = em * 0.9375 - 0.35 * nr > lam * (48.0 / 49.0);
  uint ch = (ex.y == em ? 1u : 0u);
  ch = (ex.z == em ? 2u : ch);
  ch = (ex.w == em ? 3u : ch);
  // one = one-hot mask of the split channel, 0 for a single plane.
  vec4 one = mix(vec4(0.0), vec4(1.0), bvec4(vec4(bvec4(dual)) * vec4(equal(uvec4(ch), uvec4(0u, 1u, 2u, 3u)))));
  vec4 rest = vec4(1.0) - one;
  // Axis of the remaining channels: their largest covariance column, then
  // one power step. Both are rescaled by that channel's variance, which
  // keeps a faint line next to a dominant split channel in f16's range.
  vec4 Dr = D * rest;
  float e = max(max(Dr.x, Dr.y), max(Dr.z, Dr.w));
  bvec4 j = equal(Dr, vec4(e));
  float re = 1.0 / max(e, 1e-4);
  vec4 v = (j.x ? vec4(D.x, A.x, B.x, C.x) : (j.y ? vec4(A.x, D.y, C.y, B.y) : (j.z ? vec4(B.x, C.y, D.z, A.y) : vec4(C.x, B.y, A.y, D.w)))) * rest * re;
  v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
  vec4 ax = v * inversesqrt(max(dot(v, v), 6.2e-5));
  // Plane coordinates (t = first plane, s = split channel), then the refit.
  vec4 t0 = (dr0 * ax.x + dg0 * ax.y) + (db0 * ax.z + da0 * ax.w);
  vec4 t1 = (dr1 * ax.x + dg1 * ax.y) + (db1 * ax.z + da1 * ax.w);
  vec4 t2 = (dr2 * ax.x + dg2 * ax.y) + (db2 * ax.z + da2 * ax.w);
  vec4 t3 = (dr3 * ax.x + dg3 * ax.y) + (db3 * ax.z + da3 * ax.w);
  vec4 s0 = (dr0 * one.x + dg0 * one.y) + (db0 * one.z + da0 * one.w);
  vec4 s1 = (dr1 * one.x + dg1 * one.y) + (db1 * one.z + da1 * one.w);
  vec4 s2 = (dr2 * one.x + dg2 * one.y) + (db2 * one.z + da2 * one.w);
  vec4 s3 = (dr3 * one.x + dg3 * one.y) + (db3 * one.z + da3 * one.w);
  float lmax = (dual ? 3.0 : 7.0);
  vec2 et = refit(t0, t1, t2, t3, bmin(t0, t1, t2, t3), bmax(t0, t1, t2, t3), lmax);
  float smin = bmin(s0, s1, s2, s3);
  float smax = bmax(s0, s1, s2, s3);
  vec2 es = vec2(smin, smax) + (smax - smin) * vec2(0.03, -0.03);
  // End points in [0, 255], quantised one after the other (see header).
  vec4 mv = m * (255.0 / 16.0);
  vec4 axv = ax * (255.0 / 16.0);
  vec4 onv = one * (255.0 / 16.0);
  vec4 x0 = clamp(mv + et.x * axv + es.x * onv, vec4(0.0), vec4(255.0));
  Quant4 q0 = quant4(x0, dual);
  vec4 x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * 0.3, vec4(0.0), vec4(255.0));
  Quant4 q1 = quant4(x1, dual);
  // Blue-contraction ordering on the decoded levels.
  bvec4 sw = bvec4(vec4(equal(one, vec4(0.0))) * vec4(bvec4(q0.lev.x + q0.lev.y + q0.lev.z > q1.lev.x + q1.lev.y + q1.lev.z)));
  vec4 E0 = mix(q0.lev, q1.lev, sw);
  vec4 E1 = mix(q1.lev, q0.lev, sw);
  uvec4 I0 = uvec4(mix(q0.ise, q1.ise, sw));
  uvec4 I1 = uvec4(mix(q1.ise, q0.ise, sw));
  // Weight maps from the stored coordinates, w = saturate(t·m.x + m.y)·lmax,
  // using the decoded end points' positions on the axis.
  vec4 e0 = (E0 - mv) * (16.0 / 255.0);
  vec4 de = (E1 - E0) * (16.0 / 255.0);
  float dt = dot(de, ax);
  float ds = dot(de, one);
  float kt = (abs(dt) > 0.03 ? 1.0 / dt : 0.0);
  float ks = (abs(ds) > 0.03 ? 1.0 / ds : 0.0);
  vec2 mt = vec2(kt, -dot(e0, ax) * kt);
  vec2 ms = vec2(ks, -dot(e0, one) * ks);
  float st = (dual ? 16.0 : 8.0);
  vec2 p0 = quad_weights(t0, s0, mt, ms, lmax, st); vec2 p1 = quad_weights(t1, s1, mt, ms, lmax, st);
  vec2 p2 = quad_weights(t2, s2, mt, ms, lmax, st); vec2 p3 = quad_weights(t3, s3, mt, ms, lmax, st);
  // rows[y] = the four weights of row y; stream bit q → block bit 127 − q.
  uvec4 rows = uvec4(vec4(p0, p2) + vec4(p1, p3) * (st * st));
  uint nb = (dual ? 4u : 6u);
  uvec4 low = uvec4((dual ? 15u : 63u));
  uvec4 a = I0 & low; uvec4 b = I1 & low;
  uvec4 da = I0 >> uvec4(nb); uvec4 db = I1 >> uvec4(nb);
  // Trit ranges: groups of five values, each followed by its slice of the
  // group's T field.
  uint t = trit_enc(da.x, db.x, da.y, db.y, da.z);
  uint u = trit_enc(db.z, da.w, db.w, 0u, 0u);
  if (dual) {
    // Mode 0x442, CEM 12: QUANT_48, 45 bits from bit 17; the second
    // plane's channel in bits 62–63.
    w0 = 0x18442u | (a.x << 17u) | ((t & 3u) << 21u) | (b.x << 23u) | ((t & 12u) << 25u) | (a.y << 29u);
    w1 = (a.y >> 3u) | ((t & 16u) >> 3u) | (b.y << 2u) | ((t & 0x60u) << 1u) | (a.z << 8u) | ((t >> 7u) << 12u)
          | (b.z << 13u) | ((u & 3u) << 17u) | (a.w << 19u) | ((u & 12u) << 21u) | (b.w << 25u) | ((u & 16u) << 25u) | (ch << 30u);
    w2 = rev32(rows.z | (rows.w << 16u));
    w3 = rev32(rows.x | (rows.y << 16u));
  } else {
    // Mode 0x053, CEM 12: QUANT_192, 61 bits from bit 17.
    w0 = 0x18053u | (a.x << 17u) | ((t & 3u) << 23u) | (b.x << 25u) | ((t >> 2u) << 31u);
    w1 = ((t >> 3u) & 1u) | (a.y << 1u) | ((t & 16u) << 3u) | (b.y << 8u) | ((t & 0x60u) << 9u) | (a.z << 16u) | ((t >> 7u) << 22u) | (b.z << 23u) | ((u & 3u) << 29u) | (a.w << 31u);
    w2 = (a.w >> 1u) | ((u & 12u) << 3u) | (b.w << 7u) | ((u & 16u) << 9u) | rev32((rows.z >> 8u) | (rows.w << 4u));
    w3 = rev32(rows.x | (rows.y << 12u) | (rows.z << 24u));
  }
  return uvec4(w0, w1, w2, w3);
}

void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;

  // The block as four 2×2 quads per channel (quad 1 = top right, 2 = bottom
  // left, 3 = bottom right). Edge blocks repeat the last row / column.
  ivec4 xs = min(ivec4(base.x) + ivec4(0, 1, 2, 3), ivec4(uSrcSize.x - 1));
  ivec4 ys = min(ivec4(base.y) + ivec4(0, 1, 2, 3), ivec4(uSrcSize.y - 1));
  Quad c0 = load_quad(xs.xy, ys.xy); vec4 r0 = c0.r; vec4 g0 = c0.g; vec4 b0 = c0.b; vec4 a0 = c0.a;
  Quad c1 = load_quad(xs.zw, ys.xy); vec4 r1 = c1.r; vec4 g1 = c1.g; vec4 b1 = c1.b; vec4 a1 = c1.a;
  Quad c2 = load_quad(xs.xy, ys.zw); vec4 r2 = c2.r; vec4 g2 = c2.g; vec4 b2 = c2.b; vec4 a2 = c2.a;
  Quad c3 = load_quad(xs.zw, ys.zw); vec4 r3 = c3.r; vec4 g3 = c3.g; vec4 b3 = c3.b; vec4 a3 = c3.a;
  bool opaque = all(equal(min(min(a0, a1), min(a2, a3)), vec4(1.0)));
  bool gray = all(equal(r0, g0)) && all(equal(r0, b0)) && all(equal(r1, g1)) && all(equal(r1, b1)) && all(equal(r2, g2)) && all(equal(r2, b2)) && all(equal(r3, g3)) && all(equal(r3, b3));

  uvec4 w;
  if (!opaque) {
    w = translucent(r0, r1, r2, r3, g0, g1, g2, g3, b0, b1, b2, b3, a0, a1, a2, a3);
  } else if (gray) {
    w = luminance(r0, r1, r2, r3);
  } else {
    w = opaque_colour(r0, r1, r2, r3, g0, g1, g2, g3, b0, b1, b2, b3);
  }

  outColor = w;
}
