#version 300 es
// BC7 (BPTC) mode-6 / mode-4 fragment-shader encoder — WebGL2 port of
// bc7.wgsl.
//
// One fragment per 4×4 block → 16-byte block as 4 × u32 in outColor. A
// statement-for-statement port: same mode decision, same arithmetic, same
// packing. Design, bit layouts and measurements are documented in
// bc7_fast_f16.wgsl.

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
float fsum(vec4 a, vec4 b, vec4 c, vec4 d) { vec4 s = (a + b) + (c + d); return (s.x + s.y) + (s.z + s.w); }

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

// One quad's indices as two half-rows: x = texels (0,0) (1,0), y = (0,1)
// (1,1), fields st apart; four quads of them as the block's four rows.
vec2 half_rows(vec4 w, float st) { return vec2(w.w + w.z * st, w.x + w.y * st); }
uvec4 pack_rows(vec4 i0, vec4 i1, vec4 i2, vec4 i3, float st) {
  vec4 p = vec4(half_rows(i0, st), half_rows(i2, st));
  vec4 q = vec4(half_rows(i1, st), half_rows(i3, st));
  return uvec4(p + q * (st * st));
}

// Endpoint quantiser for both modes. x ∈ [0, 255] → lev, the level the
// decoder reconstructs, and code. one = one-hot mask of the split channel.
struct Quant { vec4 lev; vec4 code; float p; };
Quant quant(vec4 x, bool dual, vec4 one) {
  // Mode 6: 7 bits + a p-bit shared by the four channels, the p with the
  // lower error (alpha included): level 2·code + p.
  vec4 a = min(floor(x * 0.5 + 0.5), vec4(127.0));
  vec4 b = floor(x * 0.5);
  vec4 ea = a * 2.0 - x;
  vec4 eb = b * 2.0 + 1.0 - x;
  bool odd = dot(eb, eb) < dot(ea, ea);
  vec4 c6 = (odd ? b : a);
  float p = (odd ? 1.0 : 0.0);
  // Mode 4: 5 bits, 6 for the split channel, high bits replicated below.
  vec4 c4 = floor(x * (one * (32.0 / 255.0) + (31.0 / 255.0)) + 0.5);
  vec4 l4 = floor(c4 * (vec4(8.25) - one * 4.1875));
  Quant o;
  o.lev = (dual ? l4 : c6 * 2.0 + p);
  o.code = (dual ? c4 : c6);
  o.p = p;
  return o;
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
    // ---------------- GRAY + opaque: mode 6, integer domain ----------------
    // 8-bit endpoints E = 2q + p; RGB share q, alpha is 254 + p.
    vec4 v0 = floor(r0 * 255.0 + 0.5); vec4 v1 = floor(r1 * 255.0 + 0.5);
    vec4 v2 = floor(r2 * 255.0 + 0.5); vec4 v3 = floor(r3 * 255.0 + 0.5);
    float vmin = floor(bmin(r0, r1, r2, r3) * 255.0 + 0.5);
    float vmax = floor(bmax(r0, r1, r2, r3) * 255.0 + 0.5);
    float e0 = vmin;
    float e1 = vmax;
    if (vmax - vmin <= 15.0) {
      // Lossless (see header): even endpoints step outward while they can.
      if (fract(e0 * 0.5) == 0.0 && e0 > 0.0 && e1 - e0 < 15.0) { e0 = e0 - 1.0; }
      if (fract(e1 * 0.5) == 0.0 && e1 < 255.0 && e1 - e0 < 15.0) { e1 = e1 + 1.0; }
    } else {
      // Least squares: seed levels L = round(15·(v − vmin)/d), then the pair
      // minimising Σ(v − (1−t)e0 − t·e1)² (t = L/15).
      float ks = 15.0 / (vmax - vmin);
      float os = 0.5 - vmin * ks;
      vec4 l0 = floor(v0 * ks + os); vec4 l1 = floor(v1 * ks + os);
      vec4 l2 = floor(v2 * ks + os); vec4 l3 = floor(v3 * ks + os);
      float sL = fsum(l0, l1, l2, l3);
      float sLL = dot(l0, l0) + dot(l1, l1) + dot(l2, l2) + dot(l3, l3);
      float sv = fsum(v0, v1, v2, v3);
      float sLv = dot(l0, v0) + dot(l1, v1) + dot(l2, v2) + dot(l3, v3);
      float C = sLL * (1.0 / 225.0);
      float B = sL * (1.0 / 15.0) - C;
      float A = 16.0 - sL * (2.0 / 15.0) + C;
      float Y = sLv * (1.0 / 15.0);
      float X = sv - Y;
      float det = A * C - B * B;
      if (det > 1e-3) {
        float f0 = clamp((C * X - B * Y) / det, 0.0, 255.0);
        float f1 = clamp((A * Y - B * X) / det, 0.0, 255.0);
        // Price all p-bit combinations, lanes (p0, p1) = 00 10 01 11, and the
        // seed: squared error − Σv²·3, RGB ×3 plus alpha (254 + p vs 255).
        vec4 p0 = vec4(0.0, 1.0, 0.0, 1.0);
        vec4 p1 = vec4(0.0, 0.0, 1.0, 1.0);
        vec4 c0 = 2.0 * clamp(floor((f0 - p0) * 0.5 + 0.5), vec4(0.0), vec4(127.0)) + p0;
        vec4 c1 = 2.0 * clamp(floor((f1 - p1) * 0.5 + 0.5), vec4(0.0), vec4(127.0)) + p1;
        vec4 pr = 3.0 * (A * c0 * c0 + 2.0 * B * c0 * c1 + C * c1 * c1 - 2.0 * (X * c0 + Y * c1))
          + A * (1.0 - p0) + 2.0 * B * (1.0 - p0) * (1.0 - p1) + C * (1.0 - p1);
        float n0 = 1.0 - 2.0 * fract(vmin * 0.5);
        float n1 = 1.0 - 2.0 * fract(vmax * 0.5);
        float seed = 3.0 * (A * vmin * vmin + 2.0 * B * vmin * vmax + C * vmax * vmax - 2.0 * (X * vmin + Y * vmax))
          + A * n0 + 2.0 * B * n0 * n1 + C * n1;
        float best = min(min(pr.x, pr.y), min(pr.z, pr.w));
        if (best < seed) {
          e0 = (pr.x == best ? c0.x : (pr.y == best ? c0.y : (pr.z == best ? c0.z : c0.w)));
          e1 = (pr.x == best ? c1.x : (pr.y == best ? c1.y : (pr.z == best ? c1.z : c1.w)));
        }
      }
    }
    // Index map, mirrored up front if texel 0 (v0.w) lands in the upper half.
    float k1 = (e1 != e0 ? 15.0 / (e1 - e0) : 0.0);
    float k0 = 0.5 - e0 * k1;
    if (v0.w * k1 + k0 >= 8.0) {
      float t = e0; e0 = e1; e1 = t;
      k0 = 16.0 - k0;
      k1 = -k1;
    }
    vec4 i0 = clamp(floor(v0 * k1 + k0), vec4(0.0), vec4(15.0, 15.0, 15.0, 7.0));
    vec4 i1 = clamp(floor(v1 * k1 + k0), vec4(0.0), vec4(15.0));
    vec4 i2 = clamp(floor(v2 * k1 + k0), vec4(0.0), vec4(15.0));
    vec4 i3 = clamp(floor(v3 * k1 + k0), vec4(0.0), vec4(15.0));
    uvec4 rows = pack_rows(i0, i1, i2, i3, 16.0);
    uint u0 = uint(e0); uint u1 = uint(e1);
    uint q0 = u0 >> 1u; uint q1 = u1 >> 1u;
    uint ilo = rows.x | (rows.y << 16u);
    w0 = 0x40u | (q0 << 7u) | (q1 << 14u) | (q0 << 21u) | (q1 << 28u);
    w1 = (q1 >> 4u) | (q0 << 3u) | (q1 << 10u) | (127u << 17u) | (127u << 24u) | (u0 << 31u);
    w2 = (u1 & 1u) | ((ilo & 7u) << 1u) | (ilo & 0xFFFFFFF0u);
    w3 = rows.z | (rows.w << 16u);
  } else {
    // ---------------- Colour: mode 6 or mode 4 ----------------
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
    vec4 ex = max(lc, D) * 0.982 + min(lc, D) * 0.9375;
    float em = max(max(ex.x, ex.y), max(ex.z, ex.w));
    bool dual = em - (opaque ? 0.15 : 0.45) * nr > lam * (224.0 / 225.0);
    uint ch = (ex.y == em ? 1u : 0u);
    ch = (ex.z == em ? 2u : ch);
    ch = (ex.w == em ? 3u : ch);
    // one = one-hot mask of the split channel, 0 for a single plane.
    vec4 one = (dual ? vec4(equal(uvec4(ch), uvec4(0u, 1u, 2u, 3u))) : vec4(0.0));
    vec4 rest = vec4(1.0) - one;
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
    // idx1: the 3-bit index set goes to the line, the 2-bit set to the split
    // channel. (Single plane: 16 levels, s is unused.)
    bool idx1 = dot(lc - D, one) > 0.0;
    float Lt = (dual ? (idx1 ? 7.0 : 3.0) : 15.0);
    float Ls = (idx1 ? 3.0 : 7.0);
    vec2 et = refit(t0, t1, t2, t3, bmin(t0, t1, t2, t3), bmax(t0, t1, t2, t3), Lt);
    vec2 es = refit(s0, s1, s2, s3, bmin(s0, s1, s2, s3), bmax(s0, s1, s2, s3), Ls);
    // End points in [0, 255], quantised one after the other (see header).
    vec4 mv = m * (255.0 / 16.0);
    vec4 axv = ax * (255.0 / 16.0);
    vec4 onv = one * (255.0 / 16.0);
    vec4 x0 = clamp(mv + et.x * axv + es.x * onv, vec4(0.0), vec4(255.0));
    Quant q0 = quant(x0, dual, one);
    vec4 x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * 0.3, vec4(0.0), vec4(255.0));
    Quant q1 = quant(x1, dual, one);
    // Index maps from the stored coordinates, i = round(saturate(t·k + o)·L),
    // using the decoded end points' positions on the axis.
    vec4 e0 = (q0.lev - mv) * (16.0 / 255.0);
    vec4 de = (q1.lev - q0.lev) * (16.0 / 255.0);
    float dt = dot(de, ax);
    float ds = dot(de, one);
    float kt = (abs(dt) > 0.03 ? 1.0 / dt : 0.0);
    float ks = (abs(ds) > 0.03 ? 1.0 / ds : 0.0);
    float ot = -dot(e0, ax) * kt;
    float os = -dot(e0, one) * ks;
    // Anchor rule: mirror a plane whose texel 0 (t0.w) lands in the upper half.
    bool ft = t0.w * kt + ot >= 0.5;
    bool fs = s0.w * ks + os >= 0.5;
    kt = (ft ? -kt : kt); ot = (ft ? 1.0 - ot : ot);
    ks = (fs ? -ks : ks); os = (fs ? 1.0 - os : os);
    bvec4 sw = bvec4(mix(vec4(ft), vec4(fs), greaterThan(one, vec4(0.5))));
    uvec4 I0 = uvec4(mix(q0.code, q1.code, sw));
    uvec4 I1 = uvec4(mix(q1.code, q0.code, sw));
    // (min on the anchor: a tie or rounding noise can still reach the half.)
    vec4 i0 = min(floor(clamp(t0 * kt + ot, 0.0, 1.0) * Lt + 0.5), vec4(Lt, Lt, Lt, floor(Lt * 0.5)));
    vec4 i1 = floor(clamp(t1 * kt + ot, 0.0, 1.0) * Lt + 0.5);
    vec4 i2 = floor(clamp(t2 * kt + ot, 0.0, 1.0) * Lt + 0.5);
    vec4 i3 = floor(clamp(t3 * kt + ot, 0.0, 1.0) * Lt + 0.5);
    vec4 j0 = min(floor(clamp(s0 * ks + os, 0.0, 1.0) * Ls + 0.5), vec4(Ls, Ls, Ls, floor(Ls * 0.5)));
    vec4 j1 = floor(clamp(s1 * ks + os, 0.0, 1.0) * Ls + 0.5);
    vec4 j2 = floor(clamp(s2 * ks + os, 0.0, 1.0) * Ls + 0.5);
    vec4 j3 = floor(clamp(s3 * ks + os, 0.0, 1.0) * Ls + 0.5);
    uvec4 rt = pack_rows(i0, i1, i2, i3, Lt + 1.0);
    uvec4 rs = pack_rows(j0, j1, j2, j3, Ls + 1.0);
    if (dual) {
      // Mode 4. 2-bit field ← the split channel (idx1) or the line; 3-bit
      // field ← the other. Both drop the anchor's MSB: 31 and 47 bits.
      uvec4 r2 = (idx1 ? rs : rt);
      uvec4 r3 = (idx1 ? rt : rs);
      uint c2 = r2.x | (r2.y << 8u) | (r2.z << 16u) | (r2.w << 24u);
      uint f2 = (c2 & 1u) | ((c2 >> 2u) << 1u);
      uint ia = r3.x | (r3.y << 12u);
      uint ib = r3.z | (r3.w << 12u);
      uint f3 = (ia & 3u) | ((ia >> 3u) << 2u) | (ib << 23u);
      // Rotated-space RGB: position ch carries the original alpha.
      uint R0 = (ch == 0u ? I0.w : I0.x); uint R1 = (ch == 0u ? I1.w : I1.x);
      uint G0 = (ch == 1u ? I0.w : I0.y); uint G1 = (ch == 1u ? I1.w : I1.y);
      uint B0 = (ch == 2u ? I0.w : I0.z); uint B1 = (ch == 2u ? I1.w : I1.z);
      uint A0 = (ch == 0u ? I0.x : (ch == 1u ? I0.y : (ch == 2u ? I0.z : I0.w)));
      uint A1 = (ch == 0u ? I1.x : (ch == 1u ? I1.y : (ch == 2u ? I1.z : I1.w)));
      w0 = 0x10u | (((ch + 1u) & 3u) << 5u) | ((idx1 ? 1u : 0u) << 7u) | (R0 << 8u) | (R1 << 13u) | (G0 << 18u) | (G1 << 23u) | (B0 << 28u);
      w1 = (B0 >> 4u) | (B1 << 1u) | (A0 << 6u) | (A1 << 12u) | ((f2 & 0x3FFFu) << 18u);
      w2 = (f2 >> 14u) | (f3 << 17u);
      w3 = (f3 >> 15u) | ((ib >> 9u) << 17u);
    } else {
      // Mode 6.
      uint P0 = uint((ft ? q1.p : q0.p));
      uint P1 = uint((ft ? q0.p : q1.p));
      uint ilo = rt.x | (rt.y << 16u);
      w0 = 0x40u | (I0.x << 7u) | (I1.x << 14u) | (I0.y << 21u) | (I1.y << 28u);
      w1 = (I1.y >> 4u) | (I0.z << 3u) | (I1.z << 10u) | (I0.w << 17u) | (I1.w << 24u) | (P0 << 31u);
      w2 = P1 | ((ilo & 7u) << 1u) | (ilo & 0xFFFFFFF0u);
      w3 = rt.z | (rt.w << 16u);
    }
  }

  outColor = uvec4(w0, w1, w2, w3);
}
