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

// (Span, shape) → three picks of 9 bits, low first: table in bits 0..3, rule
// in bits 4..5 (0..2 = covering multiplier − 1, + 0, + 1; 3 = multiplier 0),
// phase code k in bits 6..8 (the centre starts (3k − 9) / 2 half-multipliers
// off the mid-range). Index = span bucket · 4 + shape bucket.
const uint LUT[164] = uint[164](
  0x301e6fdu, 0x301e6fdu, 0x4c39839u, 0x4c39839u, 0x3356f3bu, 0x3d19b3bu, 0x335f6f4u, 0x5c19a39u,
  0x3c59b3bu, 0x3c59afbu, 0x4ed9ab2u, 0x0e19ab1u, 0x4c19abbu, 0x3c59b30u, 0x3c59b30u, 0x4c59ab0u,
  0x4c59af0u, 0x5cd9ab0u, 0x0c3e0cdu, 0x4c560cdu, 0x23660cdu, 0x23660cdu, 0x23660cdu, 0x23560cdu,
  0x3c11acdu, 0x3b51acdu, 0x4351acdu, 0x30ddacdu, 0x4b55acdu, 0x2b65acdu, 0x30ddacdu, 0x2b59b83u,
  0x4b59aedu, 0x2b65aedu, 0x4b55a83u, 0x62586edu, 0x2b586edu, 0x10d86edu, 0x10d86edu, 0x32d86edu,
  0x3b696cbu, 0x3b716c3u, 0x22d96c3u, 0x3b51ecbu, 0x62d864bu, 0x32c978bu, 0x43d978bu, 0x32d9f4bu,
  0x22c174bu, 0x32a164bu, 0x02d9f4bu, 0x3259f4bu, 0x335964bu, 0x22e92c9u, 0x32d9509u, 0x32a10c9u,
  0x0099acbu, 0x60804c9u, 0x3318ec9u, 0x21404c9u, 0x2099702u, 0x6098402u, 0x00882c7u, 0x31d8a81u,
  0x50980c2u, 0x30d82c2u, 0x31184c1u, 0x30b00c1u, 0x16d84c0u, 0x56d84c0u, 0x47d82c0u, 0x47d825eu,
  0x5a536c0u, 0x055805bu, 0x301bf5bu, 0x364b6dfu, 0x1a6369bu, 0x1a532dbu, 0x36cb2d9u, 0x461bcd9u,
  0x269a8dbu, 0x369aadbu, 0x355aed9u, 0x35db2d5u, 0x36da8d2u, 0x34b24d4u, 0x354a2d7u, 0x545aa9fu,
  0x165a8d2u, 0x16da2d2u, 0x351a35bu, 0x351bcd1u, 0x26632d2u, 0x46532d2u, 0x465a299u, 0x379a319u,
  0x34a3299u, 0x265a0d9u, 0x265a0d9u, 0x369aad8u, 0x269a4dbu, 0x3513319u, 0x35132d7u, 0x351ab51u,
  0x37632d2u, 0x351b2d2u, 0x37da4d9u, 0x461bcd1u, 0x341bad2u, 0x341b2d2u, 0x37cd2d9u, 0x341bcd5u,
  0x341bad2u, 0x269a0dbu, 0x35d32d8u, 0x341bd18u, 0x341bad2u, 0x361aed2u, 0x245a6d9u, 0x345b4deu,
  0x465bad2u, 0x34db2d2u, 0x35da4d9u, 0x365bcd7u, 0x36dbad2u, 0x375a4d9u, 0x25ed6d9u, 0x255bcd9u,
  0x365bad2u, 0x375b2d2u, 0x349b2d1u, 0x379b2d1u, 0x365bad2u, 0x375b2d2u, 0x5ad92d9u, 0x355aed9u,
  0x365bad2u, 0x309b6d2u, 0x34996d9u, 0x355a8d9u, 0x365bad2u, 0x375b2d2u, 0x465b691u, 0x364ccd2u,
  0x36dbad2u, 0x375b2d2u, 0x329a2d9u, 0x4b9b261u, 0x4a5bad2u, 0x375b2d2u, 0x325a4d9u, 0x349aad9u,
  0x309bad2u, 0x375b2d2u, 0x24992d9u, 0x455bcd9u, 0x309bad2u, 0x375b2d2u, 0x341a4d9u, 0x349b2dfu,
  0x549bad2u, 0x3b5b2d2u, 0x37da4d9u, 0x349a0d1u);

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
  Pick p = better(better(try_pick(b, lut & 511u), try_pick(b, (lut >> 9u) & 511u)), try_pick(b, lut >> 18u));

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
