// bc1 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback bc1.wgsl is the same text with `h` aliased to f32.
//
// WHAT LIMITS BC1. The four palette entries sit on one line, so a block is a
// one-dimensional clustering problem plus an endpoint rounding problem, and
// on smooth content the rounding dominates: 5-bit codes are 8 levels apart,
// more than such a block spans. Which level each texel gets then matters
// less for the fit than for where the rounded end points can land — using
// only the two interpolated entries, say, puts the end points three spans
// apart and moves the reachable colours in steps of 8/3 levels.
//
// So the kernel does not refine one solution, it scores SEVEN level
// assignments and keeps the best:
//   1. Project the texels on the principal axis (covariance column plus two
//      power steps).
//   2. An assignment maps the projected range linearly onto [lo, hi] in
//      level units and rounds: two staggered full-range maps, two that leave
//      an outer level (almost) unused, one on the two middle levels, one on
//      two adjacent levels. The seventh puts every texel on the ⅔/⅓ mix:
//      flat and near-flat blocks, which so need no path of their own.
//   3. For a fixed assignment the least-squares end points and the error
//      AFTER rounding them to 565 are closed forms of ΣL, ΣL², ΣLt — so a
//      candidate costs three dot products and one quantisation, no second
//      look at the texels and no accept / reject test. End point 1 is
//      rounded given end point 0's rounding error, which for this quadratic
//      is the exact conditional optimum.
//   4. The winner gets a least-squares fit per channel (its end points may
//      leave the axis), two rounding candidates, and nearest-entry indices.
// The maps were optimised jointly on the 13 one-K test textures; the
// optimum is flat and restarts agree on it.
//
// Against the previous kernel (PCA seed, up to two refit rounds with
// re-projection, solid-colour path for flat blocks), RGB PSNR:
// normal maps +0.1..1.0 dB, textured colour +0.15..0.2, smooth colour and
// packed maps +0.2..1.5, gray maps +0.3..1.2; +0.57 on average over 26
// images, none worse.
// An exhaustive search over ordered assignments with a local search on the
// codes is another 0–0.1 dB away on textured and 0.1–0.25 dB on smooth
// content; allowing the 3-colour mode adds less than 0.02 dB to that.
// Static cost against the previous kernel with both refit rounds taken:
// ×0.69–0.88 on Mali, ×0.74 on Adreno, ×0.84 the instructions on RDNA3.
// Compiler estimates, not timings.
//
// The host selects this module when the device reports shader-f16, falling
// back to bc1.wgsl otherwise.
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
fn fu(x: f32) -> u32 { return bitcast<u32>(x + MAGIC) ^ MAGIC_BITS; }

// Horizontal reductions of one quad, and of a block given as four quads.
fn hmin(v: h4) -> h { return min(min(v.x, v.y), min(v.z, v.w)); }
fn hmax(v: h4) -> h { return max(max(v.x, v.y), max(v.z, v.w)); }
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }
fn bmin(a: h4, b: h4, c: h4, d: h4) -> h { return hmin(min(min(a, b), min(c, d))); }
fn bmax(a: h4, b: h4, c: h4, d: h4) -> h { return hmax(max(max(a, b), max(c, d))); }
fn bsum(a: h4, b: h4, c: h4, d: h4) -> h { return hsum((a + b) + (c + d)); }

// One 2×2 quad, one vec4 per channel, in textureGather component order:
// x = (0,1), y = (1,1), z = (1,0), w = (0,0).
struct Quad { r: h4, g: h4, b: h4, };
fn load_quad(x: vec2<i32>, y: vec2<i32>) -> Quad {
  let p = h3(textureLoad(src_tex, vec2<i32>(x.x, y.y), 0).rgb);
  let q = h3(textureLoad(src_tex, vec2<i32>(x.y, y.y), 0).rgb);
  let r = h3(textureLoad(src_tex, vec2<i32>(x.y, y.x), 0).rgb);
  let s = h3(textureLoad(src_tex, vec2<i32>(x.x, y.x), 0).rgb);
  return Quad(h4(p.x, q.x, r.x, s.x), h4(p.y, q.y, r.y, s.y), h4(p.z, q.z, r.z, s.z));
}

// 565 codes of a colour in [0, 255], and what a decoder makes of them:
// (x·527 + 23) >> 6 for 5 bits, (x·259 + 33) >> 6 for 6 (exact in f32).
const CMAX = vec3<f32>(31.0, 63.0, 31.0);
fn enc565(x: vec3<f32>) -> vec3<f32> { return floor(saturate(x * (1.0 / 255.0)) * CMAX + 0.5); }
fn dec565(q: vec3<f32>) -> vec3<f32> { return floor(q * vec3<f32>(8.234375, 4.046875, 8.234375) + vec3<f32>(0.359375, 0.515625, 0.359375)); }

// Levels 0..3 of one quad: t·k + o is the position in [0, 1] between the end
// points. levels3 does the same from the three channels.
fn levels(t: h4, k: h, o: h) -> h4 { return floor(saturate(t * k + o) * h(3.0) + h(0.5)); }
fn levels3(r: h4, g: h4, b: h4, k: h3, o: h) -> h4 { return floor(saturate((r * k.x + g * k.y) + (b * k.z + o)) * h(3.0) + h(0.5)); }

// Normal equations of a level assignment: with w = L/3 the error of end
// points off the optimum by (x, y) grows by A·x² + 2B·x·y + C·y², where
// A = Σ(1−w)², B = Σ(1−w)w, C = Σw². rden = 1 / (ΣL² − (ΣL)²/16), 0 when all
// texels share one level (then any fit through the mean will do).
struct Normal { A: f32, B: f32, C: f32, rden: f32 };
fn normal(sL: f32, sLL: f32) -> Normal {
  let C = sLL * (1.0 / 9.0);
  let B = sL * (1.0 / 3.0) - C;
  let den = sLL - sL * sL * (1.0 / 16.0);
  return Normal(16.0 - sL * (2.0 / 3.0) + C, B, C, select(0.0, 1.0 / max(den, 0.5), den > 0.5));
}

// Error added by rounding end points e0, e1 (in [0, 255]) to 565.
fn rounding(n: Normal, e0: vec3<f32>, e1: vec3<f32>) -> f32 {
  let x = dec565(enc565(e0)) - e0;
  let y = dec565(enc565(e1 - x * (n.B / max(n.C, 0.1)))) - e1;
  return dot((x * n.A + y * (2.0 * n.B)) * x + y * y * n.C, vec3<f32>(1.0));
}

// One candidate assignment: the map t → L that sends the projected range to
// [lo, hi], and its block error after rounding (less the constant Σ|p − m|²),
// for end points on the axis: m ± multiples of ax, in 8-bit levels.
struct Fit { cost: f32, k: h, o: h };
fn trial(t0: h4, t1: h4, t2: h4, t3: h4, tmin: h, inv: h, m: vec3<f32>, ax: vec3<f32>, lo: h, hi: h) -> Fit {
  let k = (hi - lo) * h(1.0 / 3.0) * inv;
  let o = lo * h(1.0 / 3.0) - tmin * k;
  let l0 = levels(t0, k, o); let l1 = levels(t1, k, o);
  let l2 = levels(t2, k, o); let l3 = levels(t3, k, o);
  let sL = f32(bsum(l0, l1, l2, l3));
  let sLL = f32((dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3)));
  let sLt = f32((dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3)));
  let n = normal(sL, sLL);
  let s = sLt * n.rden; // slope: axis units per level
  let e0 = m - ax * (s * sL * (1.0 / 16.0));
  // (255/16)² takes the explained variance s·ΣLt from axis units to levels².
  return Fit(rounding(n, e0, e0 + ax * (s * 3.0)) - s * sLt * 254.004, k, o);
}
fn better(p: Fit, q: Fit) -> Fit {
  let c = q.cost < p.cost;
  return Fit(select(p.cost, q.cost, c), select(p.k, q.k, c), select(p.o, q.o, c));
}

// One quad's levels as two half-rows of 2-bit fields: x = texels (0,0)
// (1,0), y = (0,1) (1,1).
fn half_rows(w: h4) -> h2 { return h2(w.w + w.z * h(4.0), w.x + w.y * h(4.0)); }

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
  let c0 = load_quad(xs.xy, ys.xy); let r0 = c0.r; let g0 = c0.g; let b0 = c0.b;
  let c1 = load_quad(xs.zw, ys.xy); let r1 = c1.r; let g1 = c1.g; let b1 = c1.b;
  let c2 = load_quad(xs.xy, ys.zw); let r2 = c2.r; let g2 = c2.g; let b2 = c2.b;
  let c3 = load_quad(xs.zw, ys.zw); let r3 = c3.r; let g3 = c3.g; let b3 = c3.b;
  // Deviations from the mean, ×16.
  let m = h3(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3));
  let dr0 = r0 * h(16.0) - m.x; let dr1 = r1 * h(16.0) - m.x; let dr2 = r2 * h(16.0) - m.x; let dr3 = r3 * h(16.0) - m.x;
  let dg0 = g0 * h(16.0) - m.y; let dg1 = g1 * h(16.0) - m.y; let dg2 = g2 * h(16.0) - m.y; let dg3 = g3 * h(16.0) - m.y;
  let db0 = b0 * h(16.0) - m.z; let db1 = b1 * h(16.0) - m.z; let db2 = b2 * h(16.0) - m.z; let db3 = b3 * h(16.0) - m.z;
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
  // Principal axis: the largest covariance column, then two power steps.
  let e = max(D.x, max(D.y, D.z));
  let j = D == h3(e);
  let re = h(1.0) / max(e, h(1e-4));
  var v = select(select(h3(K.y, K.x, D.z), h3(K.z, D.y, K.x), j.y), h3(D.x, K.z, K.y), j.x) * re;
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * re;
  v = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
  v = (D * v + K.zxy * v.yzx + K.yzx * v.zxy) * re;
  let ax = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
  // Projections, in 1/16 of the unit range; the constant block has ax = 0.
  let t0 = dr0 * ax.x + dg0 * ax.y + db0 * ax.z;
  let t1 = dr1 * ax.x + dg1 * ax.y + db1 * ax.z;
  let t2 = dr2 * ax.x + dg2 * ax.y + db2 * ax.z;
  let t3 = dr3 * ax.x + dg3 * ax.y + db3 * ax.z;
  let tmin = bmin(t0, t1, t2, t3);
  let inv = h(1.0) / max(bmax(t0, t1, t2, t3) - tmin, h(0.03));
  let mv = vec3<f32>(m) * (255.0 / 16.0);
  let av = vec3<f32>(ax) * (255.0 / 16.0);
  // Candidate assignments (see header).
  var f = trial(t0, t1, t2, t3, tmin, inv, mv, av, h(-0.07), h(3.38));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, h(-0.43), h(3.07)));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, h(0.91), h(3.29)));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, h(-0.25), h(2.19)));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, h(0.96), h(2.17)));
  f = better(f, trial(t0, t1, t2, t3, tmin, inv, mv, av, h(-0.02), h(0.98)));
  // Every texel on level 1: a solid ⅔/⅓ mix at the mean.
  f = better(f, Fit(rounding(Normal(64.0 / 9.0, 32.0 / 9.0, 16.0 / 9.0, 0.0), mv, mv), h(0.0), h(1.0 / 3.0)));
  // The winner: least squares per channel, end point 0 rounded both ways
  // with end point 1 following.
  let l0 = levels(t0, f.k, f.o); let l1 = levels(t1, f.k, f.o);
  let l2 = levels(t2, f.k, f.o); let l3 = levels(t3, f.k, f.o);
  let sL = f32(bsum(l0, l1, l2, l3));
  let n = normal(sL, f32((dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3))));
  let sr = (dot(l0, dr0) + dot(l1, dr1)) + (dot(l2, dr2) + dot(l3, dr3));
  let sg = (dot(l0, dg0) + dot(l1, dg1)) + (dot(l2, dg2) + dot(l3, dg3));
  let sb = (dot(l0, db0) + dot(l1, db1)) + (dot(l2, db2) + dot(l3, db3));
  let s = vec3<f32>(h3(sr, sg, sb)) * (n.rden * (255.0 / 16.0));
  let e0 = mv - s * (sL * (1.0 / 16.0));
  let e1 = e0 + s * 3.0;
  let r = n.B / max(n.C, 0.1);
  let qa = floor(saturate(e0 * (1.0 / 255.0)) * CMAX);
  let qb = min(qa + 1.0, CMAX);
  let xa = dec565(qa) - e0;
  let xb = dec565(qb) - e0;
  let pa = enc565(e1 - xa * r);
  let pb = enc565(e1 - xb * r);
  let ya = dec565(pa) - e1;
  let yb = dec565(pb) - e1;
  let ca = (xa * n.A + ya * (2.0 * n.B)) * xa + ya * ya * n.C;
  let cb = (xb * n.A + yb * (2.0 * n.B)) * xb + yb * yb * n.C;
  let q0 = select(qa, qb, cb < ca);
  let q1 = select(pa, pb, cb < ca);
  // Nearest palette entry: the rounded position along the decoded line.
  let p0 = dec565(q0);
  let p1 = dec565(q1);
  let d = h3((p1 - p0) * (16.0 / 255.0));
  let kd = d * (h(1.0) / max(dot(d, d), h(1e-3)));
  let od = -dot(h3((p0 - mv) * (16.0 / 255.0)), kd);
  let i0 = levels3(dr0, dg0, db0, kd, od);
  let i1 = levels3(dr1, dg1, db1, kd, od);
  let i2 = levels3(dr2, dg2, db2, kd, od);
  let i3 = levels3(dr3, dg3, db3, kd, od);
  // Levels as 2-bit fields, texel 0 lowest; exact integers < 2^16.
  let ra = vec2<f32>(half_rows(i0) + half_rows(i1) * h(16.0));
  let rb = vec2<f32>(half_rows(i2) + half_rows(i3) * h(16.0));
  let lv = fu(ra.x + ra.y * 256.0) | (fu(rb.x + rb.y * 256.0) << 16u);
  // 4-colour mode needs color0 > color1: swapping them mirrors the levels
  // (L → 3 − L). Then level → BC1 index: 0→0, 1→2, 2→3, 3→1.
  let u0 = fu(dot(q0, vec3<f32>(2048.0, 32.0, 1.0)));
  let u1 = fu(dot(q1, vec3<f32>(2048.0, 32.0, 1.0)));
  let l = select(lv, ~lv, u0 < u1);
  let ix = ((l ^ (l << 1u)) & 0xAAAAAAAAu) | ((l >> 1u) & 0x55555555u);
  let w0 = max(u0, u1) | (min(u0, u1) << 16u);
  let w1 = select(ix, 0u, u0 == u1);

  let o = bi * 2u;
  dst[o] = w0;
  dst[o + 1u] = w1;
}
