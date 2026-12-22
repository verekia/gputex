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
const float LV = 16.0 / 255.0;

float sum2(vec2 v) { return v.x + v.y; }
float sum3(vec3 v) { return v.x + v.y + v.z; }
float hsum(vec4 v) { return (v.x + v.y) + (v.z + v.w); }


// Codes 0..top nearest to a colour.
vec3 encode3(vec3 v, vec3 top) { return floor(clamp(v * (1.0 / 16.0), vec3(0.0), vec3(1.0)) * top + 0.5); }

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
// The better of two tables for 8 lumas against a base of luma o: the first
// whose large modifier (three times it, on the luma scale) reaches the
// farthest texel, and its lower neighbour.
Tab tables(vec4 l0, vec4 l1, float o) {
  vec4 u0 = abs(l0 - o);
  vec4 u1 = abs(l1 - o);
  float su = hsum(u0 + u1);
  vec4 mx = max(u0, u1);
  uint far = rank7(max(max(mx.x, mx.y), max(mx.z, mx.w)), vec4(24.0, 51.0, 87.0, 126.0) * LV, vec3(180.0, 240.0, 318.0) * LV);
  return better(table(u0, u1, su, far), table(u0, u1, su, max(far, 1u) - 1u));
}

// Decoded base colour: 5-bit codes expand to 8q + ⌊q/4⌋, 4-bit ones to 17q.
vec3 expand(vec3 c, bool wide) { return (wide ? c * 8.0 + floor(c * 0.25) : c * 17.0) * LV; }

// ETC1 fit of the block split into halves of two quads each: 0, 2 | 1, 3, or
// 0, 1 | 2, 3 when flipped. est = its error less the block's variance, c =
// base codes, lum = luma of the decoded bases; m, right and bottom as below.
struct Fit { float est; vec3 c0; vec3 c1; bool wide; bool flip; uint t0; uint t1; float lum0; float lum1; };
Fit fit(vec4 l0, vec4 l1, vec4 l2, vec4 l3, vec3 m, vec3 right, vec3 bottom, bool flip) {
  vec3 mu1 = (flip ? bottom : right) * 0.125;
  // Differential mode if the 5-bit codes are within the 3-bit delta range.
  vec3 w0 = encode3(m - mu1, vec3(31.0));
  vec3 w1 = encode3(m + mu1, vec3(31.0));
  vec3 wd = w1 - w0;
  bool wide = all(greaterThanEqual(wd, vec3(-4.0))) && all(lessThanEqual(wd, vec3(3.0)));
  vec3 c0 = (wide ? w0 : encode3(m - mu1, vec3(15.0)));
  vec3 c1 = (wide ? w1 : encode3(m + mu1, vec3(15.0)));
  vec3 b0 = expand(c0, wide) - m;
  vec3 b1 = expand(c1, wide) - m;
  vec3 e0 = b0 + mu1;
  vec3 e1 = b1 - mu1;
  float lum0 = sum3(b0);
  float lum1 = sum3(b1);
  Tab p = tables(l0, (flip ? l1 : l2), lum0);
  Tab q = tables((flip ? l2 : l1), l3, lum1);
  float est = 8.0 * (dot(e0, e0) + dot(e1, e1)) - 16.0 * dot(mu1, mu1) + (p.est + q.est);
  return Fit(est, c0, c1, wide, flip, p.t, q.t, lum0, lum1);
}
// The same for a gray block, on one channel: halves l0, l1 | l2, l3; mu1 =
// the second half's mean relative to m.
Fit fit_gray(vec4 l0, vec4 l1, vec4 l2, vec4 l3, float m, float mu1, bool flip) {
  vec2 mu = vec2(-mu1, mu1);
  vec2 u = clamp((m + mu) * (1.0 / 16.0), vec2(0.0), vec2(1.0));
  vec2 w = floor(u * 31.0 + 0.5);
  float wd = w.y - w.x;
  bool wide = wd >= -4.0 && wd <= 3.0;
  vec2 c = (wide ? w : floor(u * 15.0 + 0.5));
  vec2 b = (wide ? c * 8.0 + floor(c * 0.25) : c * 17.0) * LV - m;
  vec2 e = b - mu;
  vec2 lum = b * 3.0;
  Tab p = tables(l0, l1, lum.x);
  Tab q = tables(l2, l3, lum.y);
  float est = 24.0 * dot(e, e) - 48.0 * mu1 * mu1 + (p.est + q.est);
  return Fit(est, vec3(c.x), vec3(c.y), wide, flip, p.t, q.t, lum.x, lum.y);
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

  // Sums over the right half, the bottom half and the block, per channel. m
  // is the mean ×16; everything else is relative to it, in the same units.
  vec4 hr = r1 + r3; vec4 hg = g1 + g3; vec4 hb = b1 + b3;
  vec4 vr = hr + (r0 + r2); vec4 vg = hg + (g0 + g2); vec4 vb = hb + (b0 + b2);
  vec3 m = vec3(hsum(vr), hsum(vg), hsum(vb));
  vec3 m8 = m * 8.0;
  vec3 right = vec3(hsum(hr), hsum(hg), hsum(hb)) * 16.0 - m8;
  vec3 bottom = vec3(hsum(r2 + r3), hsum(g2 + g3), hsum(b2 + b3)) * 16.0 - m8;
  // Lumas.
  float lm = sum3(m);
  vec4 l0 = (r0 + g0 + b0) * 16.0 - lm;
  vec4 l1 = (r1 + g1 + b1) * 16.0 - lm;
  vec4 l2 = (r2 + g2 + b2) * 16.0 - lm;
  vec4 l3 = (r3 + g3 + b3) * 16.0 - lm;

  // ------------------------------------------------------------ planar --
  // gx = Σx·d and gy = Σy·d for d = colour − mean; corners O, H, V relative
  // to m; e* = rounding errors of the decoded corners.
  vec3 gx = vec3(vr.y + vr.z, vg.y + vg.z, vb.y + vb.z) * 16.0 - m8 + right * 2.0;
  vec3 gy = vec3(vr.x + vr.y, vg.x + vg.y, vb.x + vb.y) * 16.0 - m8 + bottom * 2.0;
  vec3 so = (gx + gy) * -0.075;
  vec3 sh = gx * 0.125 - gy * 0.075;
  vec3 sv = gy * 0.125 - gx * 0.075;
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
  // Less the block's variance, as for ETC1; plus 8 levels² for the rounding
  // of the interpolated samples.
  float planar_est = sum3(pe) - (dot(gx, gx) + dot(gy, gy)) * 0.05 + 8.0 * LV * LV;

  // -------------------------------------------------------------- ETC1 --
  Fit f;
  if (all(equal(m.xy, m.yz)) && all(equal(right.xy, right.yz)) && all(equal(bottom.xy, bottom.yz))) {
    // Gray (or as good as): both flips.
    f = fit_gray(l0, l2, l1, l3, m.x, right.x * 0.125, false);
    Fit g = fit_gray(l0, l1, l2, l3, m.x, bottom.x * 0.125, true);
    if (g.est < f.est) { f = g; }
  } else {
    float lr = sum3(right);
    float lb = sum3(bottom);
    f = fit(l0, l1, l2, l3, m, right, bottom, 0.9 * lb * lb - 3.0 * dot(bottom, bottom) < 0.9 * lr * lr - 3.0 * dot(right, right));
  }

  uint hi = 0u;
  uint lo = 0u;
  if (f.est <= planar_est) {
    // A byte per channel: base5 · 8 + (delta & 7), or base4a · 16 + base4b.
    vec3 cd = f.c1 - f.c0;
    uvec3 c = uvec3((f.wide ? f.c0 * 8.0 + mix(cd, cd + 8.0, lessThan(cd, vec3(0.0))) : f.c0 * 16.0 + f.c1));
    hi = (c.x << 24u) | (c.y << 16u) | (c.z << 8u) | (f.t0 << 5u) | (f.t1 << 2u) | (f.wide ? 2u : 0u) | (f.flip ? 1u : 0u);
    // Low plane: large modifier. High plane: negative.
    float k0 = sum2(mods(f.t0)) * 1.5;
    float k1 = sum2(mods(f.t1)) * 1.5;
    vec4 d0 = l0 - f.lum0;
    vec4 d1 = l1 - (f.flip ? f.lum0 : f.lum1);
    vec4 d2 = l2 - (f.flip ? f.lum1 : f.lum0);
    vec4 d3 = l3 - f.lum1;
    lo = plane(greaterThan(abs(d0), vec4(k0)), greaterThan(abs(d1), vec4((f.flip ? k0 : k1))), greaterThan(abs(d2), vec4((f.flip ? k1 : k0))), greaterThan(abs(d3), vec4(k1)))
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

  outColor = uvec4(bswap(hi), bswap(lo), 0u, 0u);
}
