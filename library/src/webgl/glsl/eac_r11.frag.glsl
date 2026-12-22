#version 300 es
// EAC R11 (unsigned) fragment-shader encoder — WebGL2 port of eac_r11.wgsl.
//
// One fragment per 4×4 block → 8-byte EAC R11 block as 2 × u32 in
// outColor.rg, from the source's R channel. Statement-for-statement port, all
// of it exact integer / half-integer math, so the output is byte-identical to
// the WGSL modules. The algorithm is documented in eac_r11_fast_f16.wgsl.

precision highp float;
precision highp int;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFlipY;

layout(location = 0) out uvec4 outColor;

// 2p + 1 for the four positive modifiers p of each table, one per byte,
// smallest first.
const uint Q[16] = uint[16](
  0x1d110b05u, 0x19130d05u, 0x190f0903u, 0x190b0703u, 0x170f0b05u, 0x15110d05u, 0x150f0d07u, 0x150f0905u,
  0x130f0b03u, 0x130f0903u, 0x130f0703u, 0x130d0903u, 0x130d0705u, 0x13050301u, 0x110f0b07u, 0x110d0905u);

// (Span, shape) → two picks of 9 bits, low first: table in bits 0..3, rule
// in bits 4..5 (0..2 = covering multiplier − 1, + 0, + 1; 3 = multiplier 0),
// phase code k in bits 6..8 (the centre starts (3k − 9) / 2 half-multipliers
// off the mid-range). Index = span bucket · 4 + shape bucket.
const uint LUT[164] = uint[164](
  0x1e6fdu, 0x1e6fdu, 0x39838u, 0x39838u, 0x1fb3bu, 0x19b3bu, 0x1f6cdu, 0x19a38u,
  0x19b3bu, 0x19afbu, 0x19afbu, 0x19ab1u, 0x19af1u, 0x19af1u, 0x19b30u, 0x19a70u,
  0x19b30u, 0x19b30u, 0x260cdu, 0x160cdu, 0x260cdu, 0x260cdu, 0x260cdu, 0x160cdu,
  0x11acdu, 0x11acdu, 0x11acdu, 0x1dacdu, 0x1dacdu, 0x1dacdu, 0x1dacdu, 0x19aadu,
  0x19aedu, 0x25aadu, 0x15b2du, 0x186edu, 0x186edu, 0x186edu, 0x186edu, 0x186edu,
  0x316edu, 0x316c3u, 0x196c3u, 0x186cbu, 0x1964bu, 0x0978bu, 0x1978bu, 0x11ecbu,
  0x1934bu, 0x2164bu, 0x19f4bu, 0x19f4bu, 0x2168bu, 0x292c9u, 0x114c9u, 0x19ec9u,
  0x19acbu, 0x004c9u, 0x18ec9u, 0x18ec9u, 0x196c2u, 0x18402u, 0x082c7u, 0x18a81u,
  0x180c2u, 0x182c2u, 0x184c1u, 0x300c1u, 0x184c0u, 0x184c0u, 0x182c0u, 0x1829fu,
  0x136c0u, 0x1805bu, 0x1bf5bu, 0x0b6dfu, 0x2369bu, 0x1331bu, 0x0b2d9u, 0x1bed9u,
  0x1a8dbu, 0x1aadbu, 0x1aed9u, 0x1b2d5u, 0x1a89bu, 0x324d4u, 0x0a2d7u, 0x1aa51u,
  0x1a8d2u, 0x1a2d2u, 0x1a25bu, 0x1bcd1u, 0x1b6d2u, 0x132d2u, 0x1a299u, 0x1a319u,
  0x23299u, 0x1a0d9u, 0x1a0d9u, 0x1aad9u, 0x224dbu, 0x13319u, 0x132d7u, 0x1aad4u,
  0x0a4d2u, 0x1b2d2u, 0x1a4d9u, 0x1bed1u, 0x1bad2u, 0x1b2d2u, 0x0d2d9u, 0x1bcd5u,
  0x1bad2u, 0x1a0dbu, 0x1b0d7u, 0x1bd18u, 0x1bad2u, 0x1b2d2u, 0x1a6d9u, 0x1a4d9u,
  0x1bad2u, 0x1b2d2u, 0x1a4d1u, 0x1bcd1u, 0x1bad2u, 0x1a0d9u, 0x2d6d9u, 0x1bcd9u,
  0x1bad2u, 0x1b2d2u, 0x1b2d1u, 0x1b2d1u, 0x1bad2u, 0x1b2d2u, 0x192d9u, 0x1aed9u,
  0x1bad2u, 0x1b2d2u, 0x196d9u, 0x1a8d9u, 0x1bad2u, 0x1b2d2u, 0x1b6d9u, 0x2ced1u,
  0x1bad2u, 0x1b2d2u, 0x1a2d9u, 0x1b261u, 0x1bad2u, 0x1b2d2u, 0x1a4d9u, 0x1bed9u,
  0x1bad2u, 0x1a2d2u, 0x196d9u, 0x1bcd9u, 0x1bad2u, 0x1b2d2u, 0x1a4d9u, 0x1b2dfu,
  0x1bad2u, 0x1b2d2u, 0x1a4d9u, 0x120e9u);

// Magnitudes of a table in half-multipliers.
vec4 magnitudes(uint tab) {
  return vec4((uvec4(Q[tab]) >> uvec4(0u, 8u, 16u, 24u)) & 255u);
}

// Signed residuals of four texels: how far beyond their magnitude they are,
// along the axis.
vec4 residuals(vec4 t, float c, vec4 m, vec3 th) {
  vec4 d = t - c;
  vec4 a = abs(d);
  vec4 s = mix(vec4(m.x), vec4(m.y), greaterThan(a, vec4(th.x)));
  s = mix(s, vec4(m.z), greaterThan(a, vec4(th.y)));
  s = mix(s, vec4(m.w), greaterThan(a, vec4(th.z)));
  vec4 r = a - s;
  return mix(-r, r, greaterThanEqual(d, vec4(0.0)));
}

// Targets relative to the block minimum, that minimum, and the span.
struct Block { vec4 t0; vec4 t1; vec4 t2; vec4 t3; float low; float span; };

// One scored pick: predicted error, table, multiplier and stepped base.
struct Pick { float err; uint tab; float mul; float base; };
Pick try_pick(Block b, uint c) {
  uint tab = c & 15u;
  uint rule = (c >> 4u) & 3u;
  vec4 q = magnitudes(tab);
  // round(span / 8q) with the ties (which are up) nudged off the boundary:
  // no input is within 0.002 of one otherwise.
  float cover = max(floor(b.span / (8.0 * q.w) + 0.501), 1.0);
  bool fine = rule == 3u;
  float mul = (fine ? 0.0 : clamp(cover + float(rule) - 1.0, 1.0, 15.0));
  float half_m = (fine ? 0.5 : 4.0 * mul);
  float start = 2.0 * b.low + b.span + half_m * (3.0 * float((c >> 6u) & 7u) - 7.0);
  float base = clamp(floor(start * 0.0625), 0.0, 255.0);
  float cen = (8.0 * base + 4.0 - half_m - b.low);
  vec4 m = q * half_m;
  vec3 th = (m.xyz + m.yzw) * 0.5;
  vec4 r0 = residuals(b.t0, cen, m, th);
  vec4 r1 = residuals(b.t1, cen, m, th);
  vec4 r2 = residuals(b.t2, cen, m, th);
  vec4 r3 = residuals(b.t3, cen, m, th);
  vec4 e0 = r0;
  vec4 e1 = r1;
  vec4 e2 = r2;
  vec4 e3 = r3;
  float e = (dot(e0, e0) + dot(e1, e1)) + (dot(e2, e2) + dot(e3, e3));
  vec4 s4 = (r0 + r1) + (r2 + r3);
  float s = (s4.x + s4.y) + (s4.z + s4.w);
  // Base step that zeroes the mean residual, and the error it predicts.
  float stepped = clamp(base + floor((s + 64.0) * 0.0078125), 0.0, 255.0);
  float db = stepped - base;
  return Pick(e - 16.0 * db * s + 1024.0 * db * db, tab, mul, stepped);
}
Pick better(Pick p, Pick q) {
  bool c = q.err < p.err;
  return Pick((c ? q.err : p.err), (c ? q.tab : p.tab), (c ? q.mul : p.mul), (c ? q.base : p.base));
}

// Wire indices of one quad, as two pairs of vertical neighbours (upper · 8 +
// lower): the left column, then the right one. Negative side: 0..3, positive
// side: 4..7, counting outwards. up / down = the outermost threshold per side.
vec2 indices(vec4 t, float c, vec2 th, float up, float down) {
  vec4 d = t - c;
  vec4 a = abs(d);
  bvec4 pos = greaterThanEqual(d, vec4(0.0));
  vec4 i = mix(vec4(0.0), vec4(1.0), greaterThan(a, vec4(th.x)));
  i = mix(i, vec4(2.0), greaterThan(a, vec4(th.y)));
  i = mix(i, vec4(3.0), greaterThan(a, mix(vec4(down), vec4(up), pos))) + mix(vec4(0.0), vec4(4.0), pos);
  return i.wz * 8.0 + i.xy;
}

// One 2×2 quad: x = (0,1), y = (1,1), z = (1,0), w = (0,0) (textureGather
// component order, as in the WGSL). Edge blocks repeat the last row / column.
float texel(ivec2 p) {
  ivec2 c = min(p, uSrcSize - ivec2(1));
  return texelFetch(uSrc, ivec2(c.x, (uFlipY != 0) ? (uSrcSize.y - 1 - c.y) : c.y), 0).r;
}
vec4 load_quad(ivec2 p) {
  return vec4(texel(p + ivec2(0, 1)), texel(p + ivec2(1, 1)), texel(p + ivec2(1, 0)), texel(p));
}

void main() {
  ivec2 org = ivec2(gl_FragCoord.xy) * 4;
  vec4 v0 = load_quad(org);
  vec4 v1 = load_quad(org + ivec2(2, 0));
  vec4 v2 = load_quad(org + ivec2(0, 2));
  vec4 v3 = load_quad(org + ivec2(2, 2));

  // round(v·2047/255) = floor(unorm·2047 + ½): the nearest a product gets to
  // a rounding boundary is 0.002, far above f32 error.
  vec4 u0 = floor(v0 * 2047.0 + 0.5);
  vec4 u1 = floor(v1 * 2047.0 + 0.5);
  vec4 u2 = floor(v2 * 2047.0 + 0.5);
  vec4 u3 = floor(v3 * 2047.0 + 0.5);
  vec4 mn = min(min(u0, u1), min(u2, u3));
  vec4 mx = max(max(u0, u1), max(u2, u3));
  float low = min(min(mn.x, mn.y), min(mn.z, mn.w));
  float span = max(max(mx.x, mx.y), max(mx.z, mx.w)) - low;
  Block b = Block((u0 - low), (u1 - low), (u2 - low), (u3 - low), low, span);

  // Shape: floor(4 · Σ|T − mid| / (8 · span + ½)). The quotient is never
  // within 1e-5 of an integer, so the division's rounding cannot matter.
  float half_span = (span * 0.5);
  vec4 f = abs(b.t0 - half_span) + abs(b.t1 - half_span) + abs(b.t2 - half_span) + abs(b.t3 - half_span);
  uint shape = uint(floor(8.0 * ((f.x + f.y) + (f.z + f.w)) / (16.0 * span + 1.0)));
  uint bucket = (floatBitsToUint(floor(span * (255.0 / 2047.0) + 0.5) + 8.0) >> 20u) - 1040u;
  uint lut = LUT[bucket * 4u + shape];
  Pick p = better(try_pick(b, lut & 511u), try_pick(b, lut >> 9u));

  // The index pass.
  bool fine = p.mul == 0.0;
  float half_m = (fine ? 0.5 : 4.0 * p.mul);
  float centre = 8.0 * p.base + 4.0 - half_m;
  vec4 m = magnitudes(p.tab) * half_m;
  vec2 th = (m.xy + m.yz) * 0.5;
  // Distances are integers unless the multiplier is 0, so a half-integer
  // threshold can be floored, which keeps it exact in f16.
  vec2 outer = min(vec2(m.w), vec2(2047.0 - centre, centre));
  vec2 raw = (m.z + outer) * 0.5;
  vec2 end = (fine ? raw : floor(raw));
  float cen = (centre - low);
  vec2 i0 = indices(b.t0, cen, th, end.x, end.y);
  vec2 i1 = indices(b.t1, cen, th, end.x, end.y);
  vec2 i2 = indices(b.t2, cen, th, end.x, end.y);
  vec2 i3 = indices(b.t3, cen, th, end.x, end.y);
  // Two columns are 24 bits, first pixel on top: exact in f32.
  vec4 weights = vec4(262144.0, 64.0, 4096.0, 1.0);
  uint left = uint(dot(vec4(i0, i2), weights));
  uint right = uint(dot(vec4(i1, i3), weights));

  // Bytes 0..7 as two little-endian words.
  uint head = uint(p.base) | (p.tab << 8u) | (uint(p.mul) << 12u);
  uint lo = head | (left & 0xff0000u) | ((left & 0xff00u) << 16u);
  uint hi = (left & 255u) | ((right >> 8u) & 0xff00u) | ((right << 8u) & 0xff0000u) | (right << 24u);

  outColor = uvec4(lo, hi, 0u, 0u);
}
