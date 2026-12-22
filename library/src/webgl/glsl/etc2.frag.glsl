#version 300 es
// ETC2 RGB8 fragment-shader encoder — WebGL2 port of etc2.wgsl.
//
// One fragment per 4×4 block → 8-byte ETC2 block as 2 × u32 in outColor.rg.
// Statement-for-statement port: the only differences are the texel fetches
// (no gather; uFlipY mirrors the rows) and the float → uint conversions. The
// algorithm and the measurements are documented in etc2_fast_f16.wgsl.

precision highp float;
precision highp int;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFlipY;

layout(location = 0) out uvec4 outColor;

// One 8-bit level.
const float LV = (1.0 / 16.0);

float sum2(vec2 v) { return v.x + v.y; }
float sum3(vec3 v) { return v.x + v.y + v.z; }
float hsum(vec4 v) { return (v.x + v.y) + (v.z + v.w); }
float bsum(vec4 a, vec4 b, vec4 c, vec4 d) { return hsum((a + b) + (c + d)); }

// Codes 0..top nearest to a colour.
vec3 encode3(vec3 v, vec3 top) { return floor(clamp(v * (16.0 / 255.0), vec3(0.0), vec3(1.0)) * top + 0.5); }

// Position of x among seven ascending thresholds.
uint rank7(float x, vec4 a, vec3 b) {
  bool p = x > a.w;
  bool q = x > (p ? b.y : a.y);
  bool r = x > (p ? (q ? b.z : b.x) : (q ? a.z : a.x));
  return (p ? 4u : 0u) + (q ? 2u : 0u) + (r ? 1u : 0u);
}

// Byte t (0..7) of a table held in two words. A runtime-indexed constant
// array would live in memory on most GPUs.
float byte_at(uint lo, uint hi, uint t) { return float(((t > 3u ? hi : lo) >> ((t & 3u) * 8u)) & 255u); }
// ETC1 modifiers: small 2 5 9 13 18 24 33 47, large 8 17 29 42 60 80 106 183.
vec2 mods(uint t) { return vec2(byte_at(0x0D090502u, 0x2F211812u, t), byte_at(0x2A1D1108u, 0xB76A503Cu, t)) * LV; }
// T / H distances: 3 6 11 16 23 32 41 64, and the midpoints between them.
float dist(uint t) { return byte_at(0x100B0603u, 0x40292017u, t) * LV; }
uint nearest_dist(float x) { return rank7(x, vec4(4.5, 8.5, 13.5, 19.5) * LV, vec3(27.5, 36.5, 52.5) * LV); }

// Error change of 8 texels under table t (see header): u = |luma deviation
// from the base|, su = Σu.
struct Tab { float est; uint t; };
Tab table(vec4 u0, vec4 u1, float su, uint t) {
  vec2 m = mods(t);
  float s = m.x + m.y;
  float d = hsum(abs(u0 - 1.5 * s) + abs(u1 - 1.5 * s));
  return Tab(12.0 * dot(m, m) - s * su - (m.y - m.x) * d, t);
}
Tab better(Tab p, Tab q) {
  bool c = q.est < p.est;
  return Tab((c ? q.est : p.est), (c ? q.t : p.t));
}
// The best of three tables for 8 lumas in [lo, hi] against a base of luma o.
Tab tables(vec4 l0, vec4 l1, float lo, float hi, float o) {
  vec4 u0 = abs(l0 - o);
  vec4 u1 = abs(l1 - o);
  float su = hsum(u0 + u1);
  // Three times the large modifiers; 24 times the midpoints of the small ones.
  uint far = rank7(max(hi - o, o - lo), vec4(24.0, 51.0, 87.0, 126.0) * LV, vec3(180.0, 240.0, 318.0) * LV);
  uint mid = rank7(su, vec4(84.0, 168.0, 264.0, 372.0) * LV, vec3(504.0, 684.0, 960.0) * LV);
  Tab r = better(table(u0, u1, su, far), table(u0, u1, su, max(far, 1u) - 1u));
  return better(r, table(u0, u1, su, mid));
}

// Decoded base colour: 5-bit codes expand to 8q + ⌊q/4⌋, 4-bit ones to 17q.
vec3 expand(vec3 c, bool wide) { return (wide ? c * 8.0 + floor(c * 0.25) : c * 17.0) * LV; }

// One half: lumas l0, l1 (two quads), colour mean mu (relative to m) and its
// codes c. Fields: the better of the two bases, then the unshifted one.
struct Half { float est; uint t; vec3 c; float lum; float est0; uint t0; float lum0; };
Half fit_half(vec4 l0, vec4 l1, vec3 mu, vec3 m, vec3 c, bool wide) {
  vec4 mn = min(l0, l1);
  vec4 mx = max(l0, l1);
  float lo = min(min(mn.x, mn.y), min(mn.z, mn.w));
  float hi = max(max(mx.x, mx.y), max(mx.z, mx.w));
  vec3 b0 = expand(c, wide) - m;
  vec3 e0 = b0 - mu;
  float lum0 = sum3(b0);
  Tab p = tables(l0, l1, lo, hi, lum0);
  float est0 = 8.0 * dot(e0, e0) + p.est;
  float g = (lo + hi > lum0 + lum0 ? 1.0 : (-1.0));
  vec3 c1 = clamp(c + g, vec3(0.0), vec3((wide ? 31.0 : 15.0)));
  vec3 b1 = expand(c1, wide) - m;
  vec3 e1 = b1 - mu;
  float lum1 = sum3(b1);
  Tab q = tables(l0, l1, lo, hi, lum1);
  float est1 = 8.0 * dot(e1, e1) + q.est;
  bool s = est1 < est0;
  return Half((s ? est1 : est0), (s ? q.t : p.t), (s ? c1 : c), (s ? lum1 : lum0), est0, p.t, lum0);
}

// One index plane: texel (x, y) of the block is bit 4x + y, so a quad fills
// bits 0, 1, 4 and 5 of its corner.
const vec4 BITS = vec4(2.0, 32.0, 16.0, 1.0);
float quad_bits(bvec4 b) { return hsum(mix(vec4(0.0), BITS, b)); }
uint plane(bvec4 b0, bvec4 b1, bvec4 b2, bvec4 b3) {
  vec4 q = vec4(quad_bits(b0), quad_bits(b1), quad_bits(b2), quad_bits(b3));
  return uint(dot(q, vec4(1.0, 256.0, 4.0, 1024.0)));
}

// A channel's 5-bit base and signed 3-bit delta in the ETC1 view, as x >> 3
// and x & 7: true if they sum below 0. (v ^ 4) − 4 is the signed delta.
bool below(uint x) { return (x >> 3u) + ((x & 7u) ^ 4u) < 4u; }

uint bswap(uint x) {
  uint t = ((x & 0x00ff00ffu) << 8u) | ((x >> 8u) & 0x00ff00ffu);
  return (t << 16u) | (t >> 16u);
}

// One 2×2 quad, one vec4 per channel: x = (0,1), y = (1,1), z = (1,0),
// w = (0,0) (textureGather component order, as in the WGSL).
struct Quad { vec4 r; vec4 g; vec4 b; };
vec4 texel(ivec2 p) {
  ivec2 c = min(p, uSrcSize - ivec2(1));
  return texelFetch(uSrc, ivec2(c.x, (uFlipY != 0) ? (uSrcSize.y - 1 - c.y) : c.y), 0);
}
Quad load_quad(ivec2 p) {
  vec4 x = texel(p + ivec2(0, 1));
  vec4 y = texel(p + ivec2(1, 1));
  vec4 z = texel(p + ivec2(1, 0));
  vec4 w = texel(p);
  return Quad(vec4(x.r, y.r, z.r, w.r), vec4(x.g, y.g, z.g, w.g), vec4(x.b, y.b, z.b, w.b));
}

void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;

  // The block as four 2×2 quads per channel (quad 1 = top right, 2 = bottom
  // left, 3 = bottom right). Edge blocks repeat the last row / column.
  Quad k0 = load_quad(base); vec4 r0 = k0.r; vec4 g0 = k0.g; vec4 b0 = k0.b;
  Quad k1 = load_quad(base + ivec2(2, 0)); vec4 r1 = k1.r; vec4 g1 = k1.g; vec4 b1 = k1.b;
  Quad k2 = load_quad(base + ivec2(0, 2)); vec4 r2 = k2.r; vec4 g2 = k2.g; vec4 b2 = k2.b;
  Quad k3 = load_quad(base + ivec2(2, 2)); vec4 r3 = k3.r; vec4 g3 = k3.g; vec4 b3 = k3.b;

  // Deviations from the mean, 255/16 of the unit range.
  vec3 m = floor(vec3(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3)) * 63.75 + 0.5) * (1.0 / 64.0);
  vec4 dr0 = r0 * 15.9375 - m.x; vec4 dr1 = r1 * 15.9375 - m.x; vec4 dr2 = r2 * 15.9375 - m.x; vec4 dr3 = r3 * 15.9375 - m.x;
  vec4 dg0 = g0 * 15.9375 - m.y; vec4 dg1 = g1 * 15.9375 - m.y; vec4 dg2 = g2 * 15.9375 - m.y; vec4 dg3 = g3 * 15.9375 - m.y;
  vec4 db0 = b0 * 15.9375 - m.z; vec4 db1 = b1 * 15.9375 - m.z; vec4 db2 = b2 * 15.9375 - m.z; vec4 db3 = b3 * 15.9375 - m.z;
  vec4 l0 = dr0 + dg0 + db0; vec4 l1 = dr1 + dg1 + db1; vec4 l2 = dr2 + dg2 + db2; vec4 l3 = dr3 + dg3 + db3;
  float vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  float vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  float vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  float total = vrr + vgg + vbb;
  // Sums over the right and the bottom half, and what m is off by.
  vec4 hr = dr1 + dr3; vec4 hg = dg1 + dg3; vec4 hb = db1 + db3;
  vec4 vr = hr + (dr0 + dr2); vec4 vg = hg + (dg0 + dg2); vec4 vb = hb + (db0 + db2);
  vec3 right = vec3(hsum(hr), hsum(hg), hsum(hb));
  vec3 bottom = vec3(hsum(dr2 + dr3), hsum(dg2 + dg3), hsum(db2 + db3));
  vec3 dm = vec3(hsum(vr), hsum(vg), hsum(vb)) * (1.0 / 16.0);

  // ------------------------------------------------------------ planar --
  // gx = Σx·d and gy = Σy·d about the true mean; corners O, H, V relative to
  // m; e* = rounding errors of the decoded corners.
  vec3 gx = vec3(vr.y + vr.z, vg.y + vg.z, vb.y + vb.z) + right * 2.0 - dm * 24.0;
  vec3 gy = vec3(vr.x + vr.y, vg.x + vg.y, vb.x + vb.y) + bottom * 2.0 - dm * 24.0;
  vec3 so = dm - (gx + gy) * 0.075;
  vec3 sh = dm + gx * 0.125 - gy * 0.075;
  vec3 sv = dm + gy * 0.125 - gx * 0.075;
  // 6-bit codes expand to 4q + ⌊q/16⌋, 7-bit ones to 2q + ⌊q/64⌋.
  vec3 top = vec3(63.0, 127.0, 63.0);
  vec3 x1 = vec3(4.0, 2.0, 4.0);
  vec3 x0 = vec3(1.0 / 16.0, 1.0 / 64.0, 1.0 / 16.0);
  vec3 qo = encode3(m + so, top);
  vec3 qh = encode3(m + sh, top);
  vec3 eo = (qo * x1 + floor(qo * x0)) * LV - m - so;
  vec3 eh = (qh * x1 + floor(qh * x0)) * LV - m - sh;
  vec3 qv = encode3(m + sv - eh * (4.5 / 7.0), top);
  vec3 ev = (qv * x1 + floor(qv * x0)) * LV - m - sv;
  vec3 pe = (eo * eo + eh * eh + ev * ev) * 3.5 + eo * (eh + ev) * 0.5 + eh * ev * 4.5;
  // Plus 8 levels² for the rounding of the interpolated samples.
  float planar_est = total - (dot(gx, gx) + dot(gy, gy)) * 0.05 + sum3(pe) + 8.0 * LV * LV;

  // -------------------------------------------------------------- ETC1 --
  // Either flip's halves are pairs of whole quads: 0, 2 | 1, 3 or 0, 1 | 2, 3.
  float lr = sum3(right);
  float lb = sum3(bottom);
  bool flip = 0.9 * lb * lb - 3.0 * dot(bottom, bottom) < 0.9 * lr * lr - 3.0 * dot(right, right);
  vec3 mu1 = (flip ? bottom : right) * 0.125;
  vec3 mu0 = dm * 2.0 - mu1;
  // Differential mode if the 5-bit codes are within the 3-bit delta range.
  vec3 w0 = encode3(m + mu0, vec3(31.0));
  vec3 w1 = encode3(m + mu1, vec3(31.0));
  vec3 wd = w1 - w0;
  bool wide = all(greaterThanEqual(wd, vec3(-4.0))) && all(lessThanEqual(wd, vec3(3.0)));
  vec3 n0 = (wide ? w0 : encode3(m + mu0, vec3(15.0)));
  vec3 n1 = (wide ? w1 : encode3(m + mu1, vec3(15.0)));
  Half s0 = fit_half(l0, (flip ? l1 : l2), mu0, m, n0, wide);
  Half s1 = fit_half((flip ? l2 : l1), l3, mu1, m, n1, wide);
  // The shifted codes must still fit the delta.
  vec3 sd = s1.c - s0.c;
  bool ok = !wide || (all(greaterThanEqual(sd, vec3(-4.0))) && all(lessThanEqual(sd, vec3(3.0))));
  float etc_est = total - (dot(mu0, mu0) + dot(mu1, mu1)) * 8.0 + (ok ? s0.est + s1.est : s0.est0 + s1.est0);

  uint hi = 0u;
  uint lo = 0u;
  if (etc_est <= planar_est) {
    vec3 c0 = (ok ? s0.c : n0);
    vec3 c1 = (ok ? s1.c : n1);
    uint t0 = (ok ? s0.t : s0.t0);
    uint t1 = (ok ? s1.t : s1.t0);
    float lum0 = (ok ? s0.lum : s0.lum0);
    float lum1 = (ok ? s1.lum : s1.lum0);
    // A byte per channel: base5 · 8 + (delta & 7), or base4a · 16 + base4b.
    vec3 cd = c1 - c0;
    uvec3 f = uvec3((wide ? c0 * 8.0 + mix(cd, cd + 8.0, lessThan(cd, vec3(0.0))) : c0 * 16.0 + c1));
    hi = (f.x << 24u) | (f.y << 16u) | (f.z << 8u) | (t0 << 5u) | (t1 << 2u) | (wide ? 2u : 0u) | (flip ? 1u : 0u);
    // Low plane: large modifier. High plane: negative.
    float k0 = sum2(mods(t0)) * 1.5;
    float k1 = sum2(mods(t1)) * 1.5;
    vec4 d0 = l0 - lum0;
    vec4 d1 = l1 - (flip ? lum0 : lum1);
    vec4 d2 = l2 - (flip ? lum1 : lum0);
    vec4 d3 = l3 - lum1;
    lo = plane(greaterThan(abs(d0), vec4(k0)), greaterThan(abs(d1), vec4((flip ? k0 : k1))), greaterThan(abs(d2), vec4((flip ? k1 : k0))), greaterThan(abs(d3), vec4(k1)))
          | (plane(lessThan(d0, vec4(0.0)), lessThan(d1, vec4(0.0)), lessThan(d2, vec4(0.0)), lessThan(d3, vec4(0.0))) << 16u);
  } else {
    uvec3 o = uvec3(qo);
    uvec3 i = uvec3(qh);
    uvec3 j = uvec3(qv);
    // In the ETC1 view R and G must stay in range (bits 31 and 23 are free
    // for that) and B must not: bits 15-13 = 111 with bit 10 = 0, or 000
    // with bit 10 = 1, whichever overflows.
    uint rx = (o.x << 1u) | (o.y >> 6u);
    uint gx7 = ((o.y & 63u) << 1u) | (o.z >> 5u);
    hi = (below(rx) ? 0x80000000u : 0u) | (o.x << 25u) | ((o.y + (o.y & 64u)) << 17u) | (below(gx7) ? 0x800000u : 0u)
          | ((o.z & 32u) << 11u) | ((o.z & 24u) << 8u) | ((o.z & 7u) << 7u)
          | (((o.z >> 3u) & 3u) + ((o.z >> 1u) & 3u) >= 4u ? 0xE000u : 0x400u) | (i.x + (i.x & 62u)) | 2u;
    lo = (i.y << 25u) | (i.z << 19u) | (j.x << 13u) | (j.y << 6u) | j.z;
  }

  // ------------------------------------------------------------- T / H --
  float best = min(etc_est, planar_est);
  if (best > 1000.0 * LV * LV) {
    // Covariance of p − luma/6: with cl = C·1/6 it is C − cl_i − cl_j + Σcl/6.
    float vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
    float vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
    float vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
    vec3 cl = vec3(vrr + vrg + vrb, vrg + vgg + vgb, vrb + vgb + vbb) * (1.0 / 6.0);
    float cc = sum3(cl) * (1.0 / 6.0);
    vec3 vd = vec3(vrr, vgg, vbb) - cl * 2.0 + cc;
    float vm = max(vd.x, max(vd.y, vd.z));
    // Its largest column, turned into weights for p itself.
    bool zr = vd.x == vm;
    bool zg = vd.y == vm;
    vec3 col = (zr ? vec3(vrr, vrg, vrb) - cl.x : (zg ? vec3(vrg, vgg, vgb) - cl.y : vec3(vrb, vgb, vbb) - cl.z)) - cl + cc;
    vec3 cn = col * (1.0 / max(vm, 0.01));
    vec3 ax = cn - sum3(cn) * (1.0 / 6.0);
    // Cluster A is the texels beyond the mean, B the others.
    bvec4 p0 = greaterThan(dr0 * ax.x + dg0 * ax.y + db0 * ax.z, vec4(0.0));
    bvec4 p1 = greaterThan(dr1 * ax.x + dg1 * ax.y + db1 * ax.z, vec4(0.0));
    bvec4 p2 = greaterThan(dr2 * ax.x + dg2 * ax.y + db2 * ax.z, vec4(0.0));
    bvec4 p3 = greaterThan(dr3 * ax.x + dg3 * ax.y + db3 * ax.z, vec4(0.0));
    vec4 f0 = mix(vec4(0.0), vec4(1.0), p0); vec4 f1 = mix(vec4(0.0), vec4(1.0), p1);
    vec4 f2 = mix(vec4(0.0), vec4(1.0), p2); vec4 f3 = mix(vec4(0.0), vec4(1.0), p3);
    float nA = bsum(f0, f1, f2, f3);
    float nB = 16.0 - nA;
    vec3 sA = vec3((dot(dr0, f0) + dot(dr1, f1)) + (dot(dr2, f2) + dot(dr3, f3)), (dot(dg0, f0) + dot(dg1, f1)) + (dot(dg2, f2) + dot(dg3, f3)), (dot(db0, f0) + dot(db1, f1)) + (dot(db2, f2) + dot(db3, f3)));
    float iA = 1.0 / max(nA, 1.0);
    float iB = 1.0 / max(nB, 1.0);
    vec3 mA = sA * iA;
    vec3 mB = -sA * iB;
    // Their means as RGB444 codes, decoded colours, and the variance left.
    vec3 cA = encode3(m + mA, vec3(15.0));
    vec3 cB = encode3(m + mB, vec3(15.0));
    vec3 zA = cA * (17.0 * LV) - m;
    vec3 zB = cB * (17.0 * LV) - m;
    vec3 eA = zA - mA;
    vec3 eB = zB - mB;
    float left = total - dot(sA, mA - mB) + (nA * dot(eA, eA) + nB * dot(eB, eB));
    // Luma deviations from the own cluster's colour.
    vec4 yA = vec4(sum3(zA));
    vec4 yB = vec4(sum3(zB));
    vec4 d0 = l0 - mix(yB, yA, p0); vec4 d1 = l1 - mix(yB, yA, p1);
    vec4 d2 = l2 - mix(yB, yA, p2); vec4 d3 = l3 - mix(yB, yA, p3);
    vec4 u0 = abs(d0); vec4 u1 = abs(d1); vec4 u2 = abs(d2); vec4 u3 = abs(d3);
    float uA = (dot(u0, f0) + dot(u1, f1)) + (dot(u2, f2) + dot(u3, f3));
    float uB = bsum(u0, u1, u2, u3) - uA;
    // H: both clusters ± one distance.
    uint tH = nearest_dist((uA + uB) * (1.0 / 48.0));
    float xH = dist(tH);
    float estH = (48.0 * xH - 2.0 * (uA + uB)) * xH;
    // T: one cluster on 0, ± a distance (1.2 times its mean deviation; the
    // texels nearer 0 take 0), the other one flat.
    uint tA = nearest_dist(uA * iA * 0.4);
    uint tB = nearest_dist(uB * iB * 0.4);
    float xA = dist(tA);
    float xB = dist(tB);
    vec4 kA = vec4(1.5 * xA);
    vec4 kB = vec4(1.5 * xB);
    vec4 v0 = max(u0 - mix(kB, kA, p0), vec4(0.0)); vec4 v1 = max(u1 - mix(kB, kA, p1), vec4(0.0));
    vec4 v2 = max(u2 - mix(kB, kA, p2), vec4(0.0)); vec4 v3 = max(u3 - mix(kB, kA, p3), vec4(0.0));
    float vA = (dot(v0, f0) + dot(v1, f1)) + (dot(v2, f2) + dot(v3, f3));
    float vB = bsum(v0, v1, v2, v3) - vA;
    float estA = (-2.0) * xA * vA;
    float estB = (-2.0) * xB * vB;
    bool useA = estA < estB;
    float estT = min(estA, estB);
    if (left + min(estH, estT) < best) {
      bool isT = estT < estH;
      uvec3 a = uvec3(cA);
      uvec3 b = uvec3(cB);
      // T: colour 1 is the flat cluster (index 0), colour 2's indices are
      // 1, 2, 3 = +, 0, −. H: indices 0, 1 are colour 1 +, −, and 2, 3
      // colour 2 +, −; the distance's low bit is colour 1 ≥ colour 2.
      bool a_ge_b = ((a.x << 8u) | (a.y << 4u) | a.z) >= ((b.x << 8u) | (b.y << 4u) | b.z);
      bool aSecond = (isT ? useA : a_ge_b != ((tH & 1u) == 1u));
      uvec3 c1 = (aSecond ? b : a);
      uvec3 c2 = (aSecond ? a : b);
      // Same trick as for planar: R has to leave the ETC1 range for T; for H
      // R has to stay and G to leave.
      if (isT) {
        uint t = (useA ? tA : tB);
        hi = ((c1.x >> 2u) + (c1.x & 3u) >= 4u ? 0xE0000000u : 0x04000000u) | ((c1.x & 12u) << 25u) | ((c1.x & 3u) << 24u) | (c1.y << 20u) | (c1.z << 16u)
          | (c2.x << 12u) | (c2.y << 8u) | (c2.z << 4u) | ((t & 6u) << 1u) | 2u | (t & 1u);
      } else {
        hi = (below((c1.x << 3u) | (c1.y >> 1u)) ? 0x80000000u : 0u) | (c1.x << 27u) | ((c1.y >> 1u) << 24u)
          | (((c1.y & 1u) << 1u) + (c1.z >> 3u) + ((c1.z >> 1u) & 3u) >= 4u ? 0xE00000u : 0x40000u)
          | ((c1.y & 1u) << 20u) | ((c1.z & 8u) << 16u) | ((c1.z & 7u) << 15u)
          | (c2.x << 11u) | (c2.y << 7u) | (c2.z << 3u) | (tH & 4u) | 2u | ((tH >> 1u) & 1u);
      }
      vec4 k = (isT ? (useA ? kA : kB) : vec4(0.0));
      bvec4 two = bvec4(aSecond);
      bvec4 o0 = equal(p0, two); bvec4 o1 = equal(p1, two); bvec4 o2 = equal(p2, two); bvec4 o3 = equal(p3, two);
      bvec4 q = bvec4(isT);
      lo = plane(bvec4(mix(vec4(lessThan(d0, k)), vec4(vec4(o0) * vec4((greaterThan(u0, k)))), q)), bvec4(mix(vec4(lessThan(d1, k)), vec4(vec4(o1) * vec4((greaterThan(u1, k)))), q)), bvec4(mix(vec4(lessThan(d2, k)), vec4(vec4(o2) * vec4((greaterThan(u2, k)))), q)), bvec4(mix(vec4(lessThan(d3, k)), vec4(vec4(o3) * vec4((greaterThan(u3, k)))), q)))
          | (plane(bvec4(mix(vec4(o0), vec4(vec4(o0) * vec4((lessThanEqual(d0, k)))), q)), bvec4(mix(vec4(o1), vec4(vec4(o1) * vec4((lessThanEqual(d1, k)))), q)), bvec4(mix(vec4(o2), vec4(vec4(o2) * vec4((lessThanEqual(d2, k)))), q)), bvec4(mix(vec4(o3), vec4(vec4(o3) * vec4((lessThanEqual(d3, k)))), q))) << 16u);
    }
  }

  outColor = uvec4(bswap(hi), bswap(lo), 0u, 0u);
}
