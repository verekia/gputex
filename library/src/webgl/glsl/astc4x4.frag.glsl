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
//   QUANT_48:  ⌊16.25n + 5.5d⌋,  d < 3
//   QUANT_256: small, x rounded
struct Quant { vec4 lev; vec4 ise; };
Quant quant(vec4 x, bool dual, bool opaque, bool small) {
  bvec4 up = greaterThan(x, vec4(127.5));
  vec4 u = mix(x, 255.0 - x, up);
  // (scale, bias, k max, 1/radix) and (radix, step, digit, digit weight).
  vec4 q = (dual ? (opaque ? vec4(0.625, 0.75, 79.0, 0.2002) : vec4(0.1849, 0.54, 23.0, 0.3335)) : vec4(0.75, 0.66, 95.0, 0.3335));
  vec4 r = (dual ? (opaque ? vec4(5.0, 8.0, 1.5, 32.0) : vec4(3.0, 16.25, 5.5, 16.0)) : vec4(3.0, 4.0, 1.0, 64.0));
  vec4 k = min(floor(u * q.x + q.y), vec4(q.z));
  vec4 n = floor(k * q.w);
  vec4 d = k - n * r.x;
  vec4 l = floor(n * r.y + d * r.z);
  vec4 e = floor(x + 0.5);
  Quant o;
  o.lev = (small ? e : mix(l, 255.0 - l, up));
  o.ise = (small ? e : d * r.w + n * 2.0 + mix(vec4(0.0), vec4(1.0), up));
  return o;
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
// a clamp); the regression line t ≈ a + b·L gives the end points (x, y) and
// the variance it explains (z, summed over the texels). All texels on one
// level: keep the extremes.
vec3 refit(vec4 t0, vec4 t1, vec4 t2, vec4 t3, float tmin, float tmax, float lmax) {
  float k = (lmax + 0.4) / max(tmax - tmin, 0.02);
  float o = 0.3 - tmin * k;
  vec4 l0 = floor(t0 * k + o); vec4 l1 = floor(t1 * k + o);
  vec4 l2 = floor(t2 * k + o); vec4 l3 = floor(t3 * k + o);
  float sL = bsum(l0, l1, l2, l3);
  float sLL = (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3));
  float sLt = (dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3));
  float den = sLL - sL * sL * (1.0 / 16.0);
  float sT = bsum(t0, t1, t2, t3);
  float b = (sLt - sL * sT * (1.0 / 16.0)) / max(den, 0.5);
  float a = (sT - sL * b) * (1.0 / 16.0);
  return (den > 0.7 ? vec3(a, a + b * lmax, b * b * den) : vec3(tmin, tmax, 0.0));
}

// One quad's weights as two half-rows: x = texels (0,0) (1,0), y = (0,1)
// (1,1), fields st = 16 or 8 apart. Dual plane interleaves 2 + 2 bits per
// texel, plane 1 first: the nibble w1 + 4·w2.
vec2 quad_weights(vec4 t, vec4 s, vec2 m1, vec2 m2, float lmax, float st) {
  vec4 w = floor(clamp(t * m1.x + m1.y, 0.0, 1.0) * lmax + 0.5) + 4.0 * floor(clamp(s * m2.x + m2.y, 0.0, 1.0) * 3.0 + 0.5);
  return vec2(w.w + w.z * st, w.x + w.y * st);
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
  bool gray = opaque && all(equal(r0, g0)) && all(equal(r0, b0)) && all(equal(r1, g1)) && all(equal(r1, b1)) && all(equal(r2, g2)) && all(equal(r2, b2)) && all(equal(r3, g3)) && all(equal(r3, b3));

  uint w0 = 0u; uint w1 = 0u; uint w2 = 0u; uint w3 = 0u;

  if (gray) {
    // ---------------- Luminance: CEM 0, 5-bit weights ----------------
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
  } else {
    // ---------------- Colour: one or two planes ----------------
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
    // Which channel to split (see header), in f32: next to a full alpha step
    // the variance of the colour is within f16's rounding error.
    // D2 = diagonal of C²; lam = variance on the best single line; lc[c] = on
    // the best line with channel c removed.
    vec4 D1 = D; vec4 Af = A.xxyy; vec4 Bf = B.xyxy; vec4 Cf = C.xyyx;
    vec4 D2 = (D1 * D1 + Af * Af) + (Bf * Bf + Cf * Cf);
    float T = D1.x + D1.y + D1.z + D1.w;
    float S = D2.x + D2.y + D2.z + D2.w;
    float lam = 0.5 * (T + sqrt(max(2.0 * S - T * T, 0.0)));
    vec4 Tc = vec4(T) - D1;
    vec4 Sc = (vec4(S) - 2.0 * D2) + D1 * D1;
    vec4 lc = 0.5 * (Tc + sqrt(max(2.0 * Sc - Tc * Tc, vec4(0.0))));
    vec4 ex = lc + D1;
    float em = max(max(ex.x, ex.y), max(ex.z, ex.w));
    uint ch = (ex.y == em ? 1u : 0u);
    ch = (ex.z == em ? 2u : ch);
    ch = (ex.w == em ? 3u : ch);
    // One-hot mask of the split channel.
    vec4 hot = mix(vec4(0.0), vec4(1.0), equal(uvec4(ch), uvec4(0u, 1u, 2u, 3u)));
    vec4 rest = vec4(1.0) - hot;
    // Axis of the remaining channels: their largest covariance column, then
    // two power steps. All are rescaled by that channel's variance, which
    // keeps a faint line next to a dominant split channel in f16's range.
    vec4 Dr = D * rest;
    float e = max(max(Dr.x, Dr.y), max(Dr.z, Dr.w));
    bvec4 j = equal(Dr, vec4(e));
    float re = 1.0 / max(e, 1e-4);
    vec4 v = (j.x ? vec4(D.x, A.x, B.x, C.x) : (j.y ? vec4(A.x, D.y, C.y, B.y) : (j.z ? vec4(B.x, C.y, D.z, A.y) : vec4(C.x, B.y, A.y, D.w)))) * rest * re;
    v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
    v = v * inversesqrt(max(dot(v, v), 6.2e-5));
    v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
    vec4 rx = v * inversesqrt(max(dot(v, v), 6.2e-5));
    // Plane coordinates: r = the other channels on their axis, s = the split one.
    vec4 r_0 = (dr0 * rx.x + dg0 * rx.y) + (db0 * rx.z + da0 * rx.w);
    vec4 r_1 = (dr1 * rx.x + dg1 * rx.y) + (db1 * rx.z + da1 * rx.w);
    vec4 r_2 = (dr2 * rx.x + dg2 * rx.y) + (db2 * rx.z + da2 * rx.w);
    vec4 r_3 = (dr3 * rx.x + dg3 * rx.y) + (db3 * rx.z + da3 * rx.w);
    vec4 s0 = (dr0 * hot.x + dg0 * hot.y) + (db0 * hot.z + da0 * hot.w);
    vec4 s1 = (dr1 * hot.x + dg1 * hot.y) + (db1 * hot.z + da1 * hot.w);
    vec4 s2 = (dr2 * hot.x + dg2 * hot.y) + (db2 * hot.z + da2 * hot.w);
    vec4 s3 = (dr3 * hot.x + dg3 * hot.y) + (db3 * hot.z + da3 * hot.w);
    // Two planes, 4 levels each: refit both and see how much variance they explain.
    vec3 et = refit(r_0, r_1, r_2, r_3, bmin(r_0, r_1, r_2, r_3), bmax(r_0, r_1, r_2, r_3), 3.0);
    vec3 es = refit(s0, s1, s2, s3, bmin(s0, s1, s2, s3), bmax(s0, s1, s2, s3), 3.0);
    bool dual = ((et.z + es.z - (opaque ? 0.025 : 0.25)) * nr) > lam * 1.001;
    // One plane: the best line lies in the span of the two axes, along the
    // top eigenvector (c, s) of their 2×2 covariance.
    float crs = 2.0 * nr * ((dot(r_0, s0) + dot(r_1, s1)) + (dot(r_2, s2) + dot(r_3, s3)));
    float vs = dot(D, hot);
    float df = (em - vs) - vs;
    float hy = sqrt(df * df + crs * crs);
    vec2 ro = (df >= 0.0 ? vec2(hy + df + 1e-3, crs) : vec2(crs, hy - df));
    vec2 cs = (dual ? vec2(1.0, 0.0) : ro * inversesqrt(max(dot(ro, ro), 6.2e-5)));
    vec4 one = (dual ? hot : vec4(0.0));
    vec4 ax = rx * cs.x + hot * cs.y;
    vec4 t0 = r_0 * cs.x + s0 * cs.y;
    vec4 t1 = r_1 * cs.x + s1 * cs.y;
    vec4 t2 = r_2 * cs.x + s2 * cs.y;
    vec4 t3 = r_3 * cs.x + s3 * cs.y;
    float tmin = bmin(t0, t1, t2, t3);
    float tmax = bmax(t0, t1, t2, t3);
    bool small = opaque && !dual && tmax - tmin <= 18.0 * 16.0 / 255.0;
    bool tri = small || !(opaque || dual); // 3-bit weights
    float lmax = (dual ? 3.0 : (tri ? 7.0 : 15.0));
    if (!dual) {
      et = refit(t0, t1, t2, t3, tmin, tmax, lmax);
      es = vec3(0.0);
    }
    // End points in [0, 255], quantised one after the other (see header).
    vec4 mv = m * (255.0 / 16.0);
    vec4 axv = ax * (255.0 / 16.0);
    vec4 onv = one * (255.0 / 16.0);
    vec4 x0 = clamp(mv + et.x * axv + es.x * onv, vec4(0.0), vec4(255.0));
    Quant q0 = quant(x0, dual, opaque, small);
    vec4 x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * 0.3, vec4(0.0), vec4(255.0));
    Quant q1 = quant(x1, dual, opaque, small);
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
    float st = (tri ? 8.0 : 16.0);
    vec2 p0 = quad_weights(t0, s0, mt, ms, lmax, st); vec2 p1 = quad_weights(t1, s1, mt, ms, lmax, st);
    vec2 p2 = quad_weights(t2, s2, mt, ms, lmax, st); vec2 p3 = quad_weights(t3, s3, mt, ms, lmax, st);
    // rows[y] = the four weights of row y; stream bit q → block bit 127 − q.
    uvec4 rows = uvec4(vec4(p0, p2) + vec4(p1, p3) * (st * st));
    if (tri) {
      w2 = rev32((rows.z >> 8u) | (rows.w << 4u));
      w3 = rev32(rows.x | (rows.y << 12u) | (rows.z << 24u));
    } else {
      w2 = rev32(rows.z | (rows.w << 16u));
      w3 = rev32(rows.x | (rows.y << 16u));
    }
    if (small) {
      // Mode 0x053, CEM 8: six bytes from bit 17.
      w0 = 0x10053u | (I0.x << 17u) | (I1.x << 25u);
      w1 = (I1.x >> 7u) | (I0.y << 1u) | (I1.y << 9u) | (I0.z << 17u) | (I1.z << 25u);
      w2 |= I1.z >> 7u;
    } else if (dual && opaque) {
      // Mode 0x442, CEM 8: QUANT_160, two quint groups of 3 × 5 bits + 7
      // from bit 17; the second plane's channel in bits 62–63.
      uvec4 a = I0 & uvec4(31u); uvec4 b = I1 & uvec4(31u);
      uint q = quint_enc(I0.x >> 5u, I1.x >> 5u, I0.y >> 5u);
      uint r = quint_enc(I1.y >> 5u, I0.z >> 5u, I1.z >> 5u);
      w0 = 0x10442u | (a.x << 17u) | ((q & 7u) << 22u) | (b.x << 25u) | ((q >> 3u) << 30u);
      w1 = a.y | (q & 0x60u) | (b.y << 7u) | ((r & 7u) << 12u) | (a.z << 15u) | ((r & 0x18u) << 17u) | (b.z << 22u) | ((r >> 5u) << 27u) | (ch << 30u);
    } else {
      // Trit ranges: groups of five values, each followed by its slice of the
      // group's T field. Opaque blocks ignore the alpha pair.
      uint nb = (dual ? 4u : 6u);
      uvec4 low = uvec4((dual ? 15u : 63u));
      uvec4 a = I0 & low; uvec4 b = I1 & low;
      uvec4 da = I0 >> uvec4(nb); uvec4 db = I1 >> uvec4(nb);
      uint t = trit_enc(da.x, db.x, da.y, db.y, da.z);
      uint u = trit_enc(db.z, da.w, db.w, 0u, 0u);
      if (dual) {
        // Mode 0x442, CEM 12: QUANT_48, 45 bits from bit 17.
        w0 = 0x18442u | (a.x << 17u) | ((t & 3u) << 21u) | (b.x << 23u) | ((t & 12u) << 25u) | (a.y << 29u);
        w1 = (a.y >> 3u) | ((t & 16u) >> 3u) | (b.y << 2u) | ((t & 0x60u) << 1u) | (a.z << 8u) | ((t >> 7u) << 12u)
          | (b.z << 13u) | ((u & 3u) << 17u) | (a.w << 19u) | ((u & 12u) << 21u) | (b.w << 25u) | ((u & 16u) << 25u) | (ch << 30u);
      } else {
        // Mode 0x242 CEM 8 (46 bits from bit 17) or 0x053 CEM 12 (61 bits).
        w0 = (opaque ? 0x10242u : 0x18053u) | (a.x << 17u) | ((t & 3u) << 23u) | (b.x << 25u) | ((t >> 2u) << 31u);
        w1 = ((t >> 3u) & 1u) | (a.y << 1u) | ((t & 16u) << 3u) | (b.y << 8u) | ((t & 0x60u) << 9u) | (a.z << 16u) | ((t >> 7u) << 22u) | (b.z << 23u) | ((u & 3u) << 29u);
        if (!opaque) {
          w1 |= a.w << 31u;
          w2 |= (a.w >> 1u) | ((u & 12u) << 3u) | (b.w << 7u) | ((u & 16u) << 9u);
        }
      }
    }
  }

  outColor = uvec4(w0, w1, w2, w3);
}
