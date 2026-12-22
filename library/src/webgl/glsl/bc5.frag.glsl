#version 300 es
// BC5 (RGTC2) fragment-shader encoder — WebGL2 port of bc5.wgsl.
//
// One fragment per 4×4 block → 16-byte BC5 block as 4 × u32 in outColor. Statement-for-statement
// port: the only differences are the texel fetches (no gather; uFlipY
// mirrors the rows) and the float → uint conversions (texel · 255 can land
// just below its integer, hence the + 0.5). The algorithm and the
// measurements are documented in bc5_fast_f16.wgsl.

precision highp float;
precision highp int;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFlipY;

layout(location = 0) out uvec4 outColor;

// Horizontal sum of one quad, and maximum of a block given as four quads.
float hsum(vec4 v) { return (v.x + v.y) + (v.z + v.w); }
float bmax(vec4 a, vec4 b, vec4 c, vec4 d) {
  vec4 m = max(max(a, b), max(c, d));
  return max(max(m.x, m.y), max(m.z, m.w));
}

// 8 packed 3-bit levels → BC4 indices (0→0, 7→1, L→L+1 otherwise).
uint lvl_to_idx(uint x) {
  uint y = ((x & 0x6DB6DBu) + 0x249249u) ^ (x & 0x924924u);
  return y ^ (~((y >> 1u) | (y >> 2u)) & 0x249249u);
}

// One quad's levels as two half-rows of 3-bit fields: x = texels (0,0)
// (1,0), y = (0,1) (1,1).
vec2 half_rows(vec4 l) { return vec2(l.w + l.z * 8.0, l.x + l.y * 8.0); }

// One BC4 block from 16 values in [0, 255], given as four quads.
uvec2 encode_channel(vec4 v0, vec4 v1, vec4 v2, vec4 v3) {
  float hi = max(bmax(v0, v1, v2, v3), 7.0);
  vec4 d0 = hi - v0; vec4 d1 = hi - v1; vec4 d2 = hi - v2; vec4 d3 = hi - v3;
  float r = bmax(d0, d1, d2, d3);
  float m = (hsum(d0 + d1) + hsum(d2 + d3)) * (1.0 / 16.0);
  float top = hi;

  // Seed levels, and the least-squares line d ≈ e0 + s·L through them. Its
  // end points, rounded: q0 = hi − red0, q1 = hi − red1. (All texels on one
  // level, a flat block: s = 0, both ends at the mean.)
  float k0 = 7.3125 / max(r, 7.3125);
  float o0 = (r < 7.5 ? 0.5 : 0.34375);
  vec4 a0 = floor(d0 * k0 + o0); vec4 a1 = floor(d1 * k0 + o0);
  vec4 a2 = floor(d2 * k0 + o0); vec4 a3 = floor(d3 * k0 + o0);
  float sL = hsum(a0 + a1 + a2 + a3);
  float sLL = hsum(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
  vec4 ld = a0 * d0 + a1 * d1 + a2 * d2 + a3 * d3;
  float s = ((ld.x + ld.y) + (ld.z + ld.w) - sL * m) / max(sLL - sL * sL * (1.0 / 16.0), 0.5);
  float e0 = m - s * sL * (1.0 / 16.0);
  float q0 = max(floor(e0 + 0.5), top - 255.0);
  float q1 = min(floor(e0 + s * 7.0 + 0.5), top);

  // Nearest levels on that line.
  float k = 1.0 / max(q1 - q0, 1.0);
  float o = -q0 * k;
  vec4 l0 = floor(clamp(d0 * k + o, 0.0, 1.0) * 7.0 + 0.5);
  vec4 l1 = floor(clamp(d1 * k + o, 0.0, 1.0) * 7.0 + 0.5);
  vec4 l2 = floor(clamp(d2 * k + o, 0.0, 1.0) * 7.0 + 0.5);
  vec4 l3 = floor(clamp(d3 * k + o, 0.0, 1.0) * 7.0 + 0.5);

  // Both ends move by the block's rounded mean error, ΣL / 7 / 16 along.
  float x = floor(m - q0 - (q1 - q0) * hsum(l0 + l1 + l2 + l3) * (1.0 / 112.0) + 0.5);
  float y = clamp(x, top - 255.0 - q0, top - q1);
  q0 = q0 + y;
  q1 = q1 + y;

  // Packed as 3-bit fields in float (12 bits per half row).
  uvec4 w = uvec4(vec4(half_rows(l0), half_rows(l2)) + vec4(half_rows(l1), half_rows(l3)) * 64.0);
  uint ia = lvl_to_idx(w.x | (w.y << 12u));
  uint ib = lvl_to_idx(w.z | (w.w << 12u));
  uvec2 e = uvec2(vec2(top - q0, top - q1) + 0.5);
  return uvec2(e.x | (e.y << 8u) | (ia << 16u), (ia >> 16u) | (ib << 8u));
}

// Texel of the block's 4×4 tile, clamped to the source.
vec2 texel(ivec2 p) {
  ivec2 c = min(p, uSrcSize - ivec2(1));
  int sy = (uFlipY != 0) ? (uSrcSize.y - 1 - c.y) : c.y;
  return texelFetch(uSrc, ivec2(c.x, sy), 0).rg;
}

// R and G of one 2×2 quad in textureGather order (x=(0,1) y=(1,1) z=(1,0)
// w=(0,0)).
struct QuadRG { vec4 r; vec4 g; };
QuadRG load_quad(ivec2 p) {
  vec2 x = texel(p + ivec2(0, 1));
  vec2 y = texel(p + ivec2(1, 1));
  vec2 z = texel(p + ivec2(1, 0));
  vec2 w = texel(p);
  return QuadRG(vec4(x.r, y.r, z.r, w.r) * 255.0, vec4(x.g, y.g, z.g, w.g) * 255.0);
}

void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;
  QuadRG q0 = load_quad(base);
  QuadRG q1 = load_quad(base + ivec2(2, 0));
  QuadRG q2 = load_quad(base + ivec2(0, 2));
  QuadRG q3 = load_quad(base + ivec2(2, 2));
  outColor = uvec4(encode_channel(q0.r, q1.r, q2.r, q3.r), encode_channel(q0.g, q1.g, q2.g, q3.g));
}
