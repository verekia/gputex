#version 300 es
// BC1 (DXT1) fragment-shader encoder — WebGL2 port of bc1.wgsl.
//
// One fragment per 4×4 block → 8-byte block as 2 × u32 in outColor.rg
// (outColor.ba unused; the encoder reads back RGBA32UI and keeps the low two
// words). A statement-for-statement port. The algorithm and the measurements
// are documented in bc1_fast_f16.wgsl, the block layout in bc1.wgsl.

precision highp float;
precision highp int;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFlipY;

layout(location = 0) out uvec4 outColor;

// Horizontal reductions of one quad, and of a block given as four quads.
float hmin(vec4 v) { return min(min(v.x, v.y), min(v.z, v.w)); }
float hmax(vec4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
float hsum(vec4 v) { return (v.x + v.y) + (v.z + v.w); }
float bmin(vec4 a, vec4 b, vec4 c, vec4 d) { return hmin(min(min(a, b), min(c, d))); }
float bmax(vec4 a, vec4 b, vec4 c, vec4 d) { return hmax(max(max(a, b), max(c, d))); }
float bsum(vec4 a, vec4 b, vec4 c, vec4 d) { return hsum((a + b) + (c + d)); }

// One 2×2 quad, one vec4 per channel: x = (0,1), y = (1,1), z = (1,0),
// w = (0,0) (textureGather component order, as in the WGSL).
struct Quad { vec4 r; vec4 g; vec4 b; };
vec4 texel(int x, int y) {
  return texelFetch(uSrc, ivec2(x, (uFlipY != 0) ? (uSrcSize.y - 1 - y) : y), 0);
}
Quad load_quad(ivec2 x, ivec2 y) {
  vec4 p = texel(x.x, y.y);
  vec4 q = texel(x.y, y.y);
  vec4 r = texel(x.y, y.x);
  vec4 s = texel(x.x, y.x);
  return Quad(vec4(p.x, q.x, r.x, s.x), vec4(p.y, q.y, r.y, s.y), vec4(p.z, q.z, r.z, s.z));
}

// 565 codes of a colour in [0, 255], and what a decoder makes of them:
// (x·527 + 23) >> 6 for 5 bits, (x·259 + 33) >> 6 for 6 (exact in f32).
const vec3 CMAX = vec3(31.0, 63.0, 31.0);
vec3 enc565(vec3 x) { return floor(clamp(x * (1.0 / 255.0), 0.0, 1.0) * CMAX + 0.5); }
vec3 dec565(vec3 q) { return floor(q * vec3(8.234375, 4.046875, 8.234375) + vec3(0.359375, 0.515625, 0.359375)); }

// Levels 0..3 of one quad: t·k + o is the position in [0, 1] between the end
// points. levels3 does the same from the three channels.
vec4 levels(vec4 t, float k, float o) { return floor(clamp(t * k + o, 0.0, 1.0) * 3.0 + 0.5); }
vec4 levels3(vec4 r, vec4 g, vec4 b, vec3 k, float o) { return floor(clamp((r * k.x + g * k.y) + (b * k.z + o), 0.0, 1.0) * 3.0 + 0.5); }

// Normal equations of a level assignment: with w = L/3 the error of end
// points off the optimum by (x, y) grows by A·x² + 2B·x·y + C·y², where
// A = Σ(1−w)², B = Σ(1−w)w, C = Σw². rden = 1 / (ΣL² − (ΣL)²/16), 0 when all
// texels share one level (then any fit through the mean will do).
struct Normal { float A; float B; float C; float rden; };
Normal normal(float sL, float sLL) {
  float C = sLL * (1.0 / 9.0);
  float B = sL * (1.0 / 3.0) - C;
  float den = sLL - sL * sL * (1.0 / 16.0);
  return Normal(16.0 - sL * (2.0 / 3.0) + C, B, C, (den > 0.5 ? 1.0 / max(den, 0.5) : 0.0));
}

// Error added by rounding end points e0, e1 (in [0, 255]) to 565.
float rounding(Normal n, vec3 e0, vec3 e1) {
  vec3 x = dec565(enc565(e0)) - e0;
  vec3 y = dec565(enc565(e1 - x * (n.B / max(n.C, 0.1)))) - e1;
  return dot((x * n.A + y * (2.0 * n.B)) * x + y * y * n.C, vec3(1.0));
}

// One candidate assignment: the map t → L that sends the projected range to
// [lo, hi], and its block error after rounding (less the constant Σ|p − m|²),
// for end points on the axis: m ± multiples of ax, in 8-bit levels.
struct Fit { float cost; float k; float o; };
Fit trial(vec4 t0, vec4 t1, vec4 t2, vec4 t3, float tmin, float inv, vec3 m, vec3 ax, float lo, float hi) {
  float k = (hi - lo) * (1.0 / 3.0) * inv;
  float o = lo * (1.0 / 3.0) - tmin * k;
  vec4 l0 = levels(t0, k, o); vec4 l1 = levels(t1, k, o);
  vec4 l2 = levels(t2, k, o); vec4 l3 = levels(t3, k, o);
  float sL = bsum(l0, l1, l2, l3);
  float sLL = (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3));
  float sLt = (dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3));
  Normal n = normal(sL, sLL);
  float s = sLt * n.rden; // slope: axis units per level
  vec3 e0 = m - ax * (s * sL * (1.0 / 16.0));
  // (255/16)² takes the explained variance s·ΣLt from axis units to levels².
  return Fit(rounding(n, e0, e0 + ax * (s * 3.0)) - s * sLt * 254.004, k, o);
}
Fit better(Fit p, Fit q) {
  bool c = q.cost < p.cost;
  return Fit((c ? q.cost : p.cost), (c ? q.k : p.k), (c ? q.o : p.o));
}

// One quad's levels as two half-rows of 2-bit fields: x = texels (0,0)
// (1,0), y = (0,1) (1,1).
vec2 half_rows(vec4 w) { return vec2(w.w + w.z * 4.0, w.x + w.y * 4.0); }

void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;

  // The block as four 2×2 quads per channel (quad 1 = top right, 2 = bottom
  // left, 3 = bottom right). Edge blocks repeat the last row / column.
  ivec4 xs = min(ivec4(base.x) + ivec4(0, 1, 2, 3), ivec4(uSrcSize.x - 1));
  ivec4 ys = min(ivec4(base.y) + ivec4(0, 1, 2, 3), ivec4(uSrcSize.y - 1));
  Quad c0 = load_quad(xs.xy, ys.xy); vec4 r0 = c0.r; vec4 g0 = c0.g; vec4 b0 = c0.b;
  Quad c1 = load_quad(xs.zw, ys.xy); vec4 r1 = c1.r; vec4 g1 = c1.g; vec4 b1 = c1.b;
  Quad c2 = load_quad(xs.xy, ys.zw); vec4 r2 = c2.r; vec4 g2 = c2.g; vec4 b2 = c2.b;
  Quad c3 = load_quad(xs.zw, ys.zw); vec4 r3 = c3.r; vec4 g3 = c3.g; vec4 b3 = c3.b;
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
  // Principal axis: the largest covariance column, then two power steps.
  float e = max(D.x, max(D.y, D.z));
  bvec3 j = equal(D, vec3(e));
  float re = 1.0 / max(e, 1e-4);
  vec3 v = (j.x ? vec3(D.x, K.z, K.y) : (j.y ? vec3(K.z, D.y, K.x) : vec3(K.y, K.x, D.z))) * re;
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * re;
  v = v * inversesqrt(max(dot(v, v), 6.2e-5));
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * re;
  vec3 ax = v * inversesqrt(max(dot(v, v), 6.2e-5));
  // Projections, in 1/16 of the unit range; the constant block has ax = 0.
  vec4 t0 = dr0 * ax.x + dg0 * ax.y + db0 * ax.z;
  vec4 t1 = dr1 * ax.x + dg1 * ax.y + db1 * ax.z;
  vec4 t2 = dr2 * ax.x + dg2 * ax.y + db2 * ax.z;
  vec4 t3 = dr3 * ax.x + dg3 * ax.y + db3 * ax.z;
  float tmin = bmin(t0, t1, t2, t3);
  float inv = 1.0 / max(bmax(t0, t1, t2, t3) - tmin, 0.03);
  vec3 mv = m * (255.0 / 16.0);
  vec3 av = ax * (255.0 / 16.0);
  // Candidate assignments (see header).
  Fit f = trial(t0, t1, t2, t3, tmin, inv, mv, av, -0.07, 3.38);
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, -0.43, 3.07));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, 0.91, 3.29));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, -0.25, 2.19));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, 0.96, 2.17));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, -0.02, 0.98));
  // Every texel on level 1: a solid ⅔/⅓ mix at the mean.
  f = better(f, Fit(rounding(Normal(64.0 / 9.0, 32.0 / 9.0, 16.0 / 9.0, 0.0), mv, mv), 0.0, 1.0 / 3.0));
  // The winner: least squares per channel, end point 0 rounded both ways
  // with end point 1 following.
  vec4 l0 = levels(t0, f.k, f.o); vec4 l1 = levels(t1, f.k, f.o);
  vec4 l2 = levels(t2, f.k, f.o); vec4 l3 = levels(t3, f.k, f.o);
  float sL = bsum(l0, l1, l2, l3);
  Normal n = normal(sL, (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3)));
  float sr = (dot(l0, dr0) + dot(l1, dr1)) + (dot(l2, dr2) + dot(l3, dr3));
  float sg = (dot(l0, dg0) + dot(l1, dg1)) + (dot(l2, dg2) + dot(l3, dg3));
  float sb = (dot(l0, db0) + dot(l1, db1)) + (dot(l2, db2) + dot(l3, db3));
  vec3 s = vec3(sr, sg, sb) * (n.rden * (255.0 / 16.0));
  vec3 e0 = mv - s * (sL * (1.0 / 16.0));
  vec3 e1 = e0 + s * 3.0;
  float r = n.B / max(n.C, 0.1);
  vec3 qa = floor(clamp(e0 * (1.0 / 255.0), 0.0, 1.0) * CMAX);
  vec3 qb = min(qa + 1.0, CMAX);
  vec3 xa = dec565(qa) - e0;
  vec3 xb = dec565(qb) - e0;
  vec3 pa = enc565(e1 - xa * r);
  vec3 pb = enc565(e1 - xb * r);
  vec3 ya = dec565(pa) - e1;
  vec3 yb = dec565(pb) - e1;
  vec3 ca = (xa * n.A + ya * (2.0 * n.B)) * xa + ya * ya * n.C;
  vec3 cb = (xb * n.A + yb * (2.0 * n.B)) * xb + yb * yb * n.C;
  vec3 q0 = mix(qa, qb, lessThan(cb, ca));
  vec3 q1 = mix(pa, pb, lessThan(cb, ca));
  // Nearest palette entry: the rounded position along the decoded line.
  vec3 p0 = dec565(q0);
  vec3 p1 = dec565(q1);
  vec3 d = (p1 - p0) * (16.0 / 255.0);
  vec3 kd = d * (1.0 / max(dot(d, d), 1e-3));
  float od = -dot((p0 - mv) * (16.0 / 255.0), kd);
  vec4 i0 = levels3(dr0, dg0, db0, kd, od);
  vec4 i1 = levels3(dr1, dg1, db1, kd, od);
  vec4 i2 = levels3(dr2, dg2, db2, kd, od);
  vec4 i3 = levels3(dr3, dg3, db3, kd, od);
  // Levels as 2-bit fields, texel 0 lowest; exact integers < 2^16.
  vec2 ra = half_rows(i0) + half_rows(i1) * 16.0;
  vec2 rb = half_rows(i2) + half_rows(i3) * 16.0;
  uint lv = uint(ra.x + ra.y * 256.0) | (uint(rb.x + rb.y * 256.0) << 16u);
  // 4-colour mode needs color0 > color1: swapping them mirrors the levels
  // (L → 3 − L). Then level → BC1 index: 0→0, 1→2, 2→3, 3→1.
  uint u0 = uint(dot(q0, vec3(2048.0, 32.0, 1.0)));
  uint u1 = uint(dot(q1, vec3(2048.0, 32.0, 1.0)));
  uint l = (u0 < u1 ? ~lv : lv);
  uint ix = ((l ^ (l << 1u)) & 0xAAAAAAAAu) | ((l >> 1u) & 0x55555555u);
  uint w0 = max(u0, u1) | (min(u0, u1) << 16u);
  uint w1 = (u0 == u1 ? 0u : ix);

  outColor = uvec4(w0, w1, 0u, 0u);
}
