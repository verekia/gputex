// etc2 rgb8 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback etc2.wgsl is the same text with `h` aliased to f32, and
// etc2_ref.ts's 'fast' mode is its CPU mirror.
//
// Every block gets a planar fit and an ETC1 fit; what neither handles goes on
// to T and H mode:
//
//   • ETC1 (individual / differential): two halves, each one colour plus a
//     per-texel LUMA offset from a table. PLANAR: a colour gradient. Neither
//     can hold two different colours in one half — a coloured edge, a
//     normal map's facets, text.
//   • T AND H MODE do: two RGB444 colours per block, one (T) or both (H) of
//     them with a luma offset. The previous kernel never emitted them, for
//     the cost of a clustering pass. One split is enough of a clustering;
//     on normal and packed maps it is nearly all of this kernel's gain
//     (+0.6..3.3 dB). On grayscale maps the gain is from TABLES and BASES.
//
// Everything is computed on DEVIATIONS from the block mean (in units of 16
// levels, one 8-bit level = LV), which keeps all sums and squared errors in
// f16. The mean is snapped to 1/64 so that f16 subtracts it exactly; what it
// is off by (dm) falls out of the sums. With an unsnapped mean f16 lost up to
// 0.35 dB on smooth maps.
//
//   • LUMA IS A SCALAR. An ETC1 modifier shifts all channels alike, so per
//     texel err(m) = |e|² − 2mu + 3m² for the luma deviation u. A half's
//     error is its variance + 8·|base − mean|² + the sum of the smaller of
//     3m² − 2mu over the table's two magnitudes, which collapses to
//       12(a² + b²) − (a + b)·Σu − (b − a)·Σ|u − 1.5(a + b)|:
//     one subtraction per texel and table.
//   • TABLES: three candidates — the first whose large magnitude reaches the
//     farthest texel, its lower neighbour, and the one whose small magnitude
//     matches the mean distance. The third is for halves that sit beside
//     their quantised base: +0.1..0.5 dB on smooth maps.
//   • BASES: the rounded half mean, and one code brighter or darker in all
//     channels, towards the middle of the luma range. The tables reach
//     equally far up and down, so the middle of the range is often a better
//     base than the mean: +0.2 dB on photo colour, +0.5..1 dB on smooth maps.
//     If the shifted pair leaves the differential range, neither is shifted.
//   • FLIP: the split leaving less within its halves, counting only a tenth
//     of the luma variance as error. Searching both flips would add
//     0.15 dB on rock albedo and nothing elsewhere.
//   • PLANAR: least-squares corners are three fixed combinations of Σx·d and
//     Σy·d and explain 0.05(gx² + gy²) of the variance. Rounding them costs a
//     quadratic form whose H·V term is large, so V is rounded with H's
//     rounding error taken into account (+0.03 dB on average, +0.18 dB on
//     smooth normals, free).
//   • T / H run only if the best error so far exceeds 1000 levels² (a PSNR
//     of about 35 dB within the block): two RGB444 colours cannot do much
//     better than that. Smooth blocks skip all of it.
//   • SPLIT at the mean along the largest column of the covariance with half
//     the luma removed (luma is what the offsets are for). Power steps on
//     that column and a k-means pass measured ≤ 0.1 dB.
//   • H's error is closed-form: both clusters ± d cost 48d² − 2d·Σu, so the
//     best distance is the one nearest Σu/48. T gives one cluster the
//     offsets 0, ±d and leaves the other flat; both ways round are priced.
//
// Against the previous kernel (ETC1 + planar, two tables, one base), RGB
// PSNR over 13 images: mean +1.9 dB, none worse.
//   color             19.97 → 30.48     rock-normal-1k        32.77 → 33.39
//   normal            33.34 → 36.85     rock-roughness-1k     40.14 → 40.58
//   packed-512        30.15 → 31.53     rock-ao-1k            42.13 → 42.70
//   packed-1024       32.01 → 33.36     rock-displacement-1k  47.46 → 48.41
//   wood-color-1k     39.21 → 40.17     wood-roughness-1k     41.96 → 43.34
//   wood-normal-1k    33.83 → 35.28     wood-displacement-1k  44.44 → 45.71
//   rock-color-1k     33.86 → 34.14
// (color is half two-colour checkerboards, which only T and H mode can hold.)
//
// Static cost from offline compilers (instruction or cycle counts, no
// timings): with the T / H code ×1.2–1.4 the previous kernel's arithmetic on
// Mali, ×1.4 the instructions on Adreno and RDNA3; the part every block runs
// is ×0.8–0.95 on all of them. The modifier tables are packed into words
// rather than arrays, which removed most of the load/store work on Mali.
//
// The host selects this module when the device reports shader-f16, falling
// back to etc2.wgsl otherwise.
enable f16;
alias h = f16;
alias h2 = vec2<f16>;
alias h3 = vec3<f16>;
alias h4 = vec4<f16>;
struct Params { blocks_x: u32, blocks_y: u32, width: u32, height: u32, y0: u32, };
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var smp: sampler;

// Float -> u32 for exact integers in [0, 2^23): x + 2^23 holds x in its
// mantissa, so bitcast(x + MAGIC) ^ MAGIC_BITS == x. WGSL's u32(float) is a
// SATURATING conversion (compares + selects around the convert).
const MAGIC = 8388608.0;
const MAGIC_BITS = 0x4B000000u;
fn fu(x: f32) -> u32 { return bitcast<u32>(x + MAGIC) ^ MAGIC_BITS; }
fn hu3(x: h3) -> vec3<u32> { return bitcast<vec3<u32>>(vec3<f32>(x) + MAGIC) ^ vec3<u32>(MAGIC_BITS); }

// One 8-bit level.
const LV = h(1.0 / 16.0);

fn sum2(v: h2) -> h { return v.x + v.y; }
fn sum3(v: h3) -> h { return v.x + v.y + v.z; }
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }
fn bsum(a: h4, b: h4, c: h4, d: h4) -> h { return hsum((a + b) + (c + d)); }

// Codes 0..top nearest to a colour.
fn encode3(v: h3, top: h3) -> h3 { return floor(clamp(v * h(16.0 / 255.0), h3(0.0), h3(1.0)) * top + h(0.5)); }

// Position of x among seven ascending thresholds.
fn rank7(x: h, a: h4, b: h3) -> u32 {
  let p = x > a.w;
  let q = x > select(a.y, b.y, p);
  let r = x > select(select(a.x, a.z, q), select(b.x, b.z, q), p);
  return select(0u, 4u, p) + select(0u, 2u, q) + select(0u, 1u, r);
}

// Byte t (0..7) of a table held in two words. A runtime-indexed constant
// array would live in memory on most GPUs.
fn byte_at(lo: u32, hi: u32, t: u32) -> h { return h((select(lo, hi, t > 3u) >> ((t & 3u) * 8u)) & 255u); }
// ETC1 modifiers: small 2 5 9 13 18 24 33 47, large 8 17 29 42 60 80 106 183.
fn mods(t: u32) -> h2 { return h2(byte_at(0x0D090502u, 0x2F211812u, t), byte_at(0x2A1D1108u, 0xB76A503Cu, t)) * LV; }
// T / H distances: 3 6 11 16 23 32 41 64, and the midpoints between them.
fn dist(t: u32) -> h { return byte_at(0x100B0603u, 0x40292017u, t) * LV; }
fn nearest_dist(x: h) -> u32 { return rank7(x, h4(4.5, 8.5, 13.5, 19.5) * LV, h3(27.5, 36.5, 52.5) * LV); }

// Error change of 8 texels under table t (see header): u = |luma deviation
// from the base|, su = Σu.
struct Tab { est: h, t: u32 };
fn table(u0: h4, u1: h4, su: h, t: u32) -> Tab {
  let m = mods(t);
  let s = m.x + m.y;
  let d = hsum(abs(u0 - h(1.5) * s) + abs(u1 - h(1.5) * s));
  return Tab(h(12.0) * dot(m, m) - s * su - (m.y - m.x) * d, t);
}
fn better(p: Tab, q: Tab) -> Tab {
  let c = q.est < p.est;
  return Tab(select(p.est, q.est, c), select(p.t, q.t, c));
}
// The best of three tables for 8 lumas in [lo, hi] against a base of luma o.
fn tables(l0: h4, l1: h4, lo: h, hi: h, o: h) -> Tab {
  let u0 = abs(l0 - o);
  let u1 = abs(l1 - o);
  let su = hsum(u0 + u1);
  // Three times the large modifiers; 24 times the midpoints of the small ones.
  let far = rank7(max(hi - o, o - lo), h4(24.0, 51.0, 87.0, 126.0) * LV, h3(180.0, 240.0, 318.0) * LV);
  let mid = rank7(su, h4(84.0, 168.0, 264.0, 372.0) * LV, h3(504.0, 684.0, 960.0) * LV);
  let r = better(table(u0, u1, su, far), table(u0, u1, su, max(far, 1u) - 1u));
  return better(r, table(u0, u1, su, mid));
}

// Decoded base colour: 5-bit codes expand to 8q + ⌊q/4⌋, 4-bit ones to 17q.
fn expand(c: h3, wide: bool) -> h3 { return select(c * h(17.0), c * h(8.0) + floor(c * h(0.25)), wide) * LV; }

// One half: lumas l0, l1 (two quads), colour mean mu (relative to m) and its
// codes c. Fields: the better of the two bases, then the unshifted one.
struct Half { est: h, t: u32, c: h3, lum: h, est0: h, t0: u32, lum0: h };
fn fit_half(l0: h4, l1: h4, mu: h3, m: h3, c: h3, wide: bool) -> Half {
  let mn = min(l0, l1);
  let mx = max(l0, l1);
  let lo = min(min(mn.x, mn.y), min(mn.z, mn.w));
  let hi = max(max(mx.x, mx.y), max(mx.z, mx.w));
  let b0 = expand(c, wide) - m;
  let e0 = b0 - mu;
  let lum0 = sum3(b0);
  let p = tables(l0, l1, lo, hi, lum0);
  let est0 = h(8.0) * dot(e0, e0) + p.est;
  let g = select(h(-1.0), h(1.0), lo + hi > lum0 + lum0);
  let c1 = clamp(c + g, h3(0.0), h3(select(h(15.0), h(31.0), wide)));
  let b1 = expand(c1, wide) - m;
  let e1 = b1 - mu;
  let lum1 = sum3(b1);
  let q = tables(l0, l1, lo, hi, lum1);
  let est1 = h(8.0) * dot(e1, e1) + q.est;
  let s = est1 < est0;
  return Half(select(est0, est1, s), select(p.t, q.t, s), select(c, c1, s), select(lum0, lum1, s), est0, p.t, lum0);
}

// One index plane: texel (x, y) of the block is bit 4x + y, so a quad fills
// bits 0, 1, 4 and 5 of its corner.
const BITS = h4(2.0, 32.0, 16.0, 1.0);
fn quad_bits(b: vec4<bool>) -> h { return hsum(select(h4(0.0), BITS, b)); }
fn plane(b0: vec4<bool>, b1: vec4<bool>, b2: vec4<bool>, b3: vec4<bool>) -> u32 {
  let q = vec4<f32>(h4(quad_bits(b0), quad_bits(b1), quad_bits(b2), quad_bits(b3)));
  return fu(dot(q, vec4<f32>(1.0, 256.0, 4.0, 1024.0)));
}

// A channel's 5-bit base and signed 3-bit delta in the ETC1 view, as x >> 3
// and x & 7: true if they sum below 0. (v ^ 4) − 4 is the signed delta.
fn below(x: u32) -> bool { return (x >> 3u) + ((x & 7u) ^ 4u) < 4u; }

fn bswap(x: u32) -> u32 {
  let t = ((x & 0x00ff00ffu) << 8u) | ((x >> 8u) & 0x00ff00ffu);
  return (t << 16u) | (t >> 16u);
}

// Edge blocks: one 2×2 quad from four clamped texel loads, in gather order.
struct Quad { r: h4, g: h4, b: h4 };
fn load_quad(p: vec2<i32>, mx: vec2<i32>) -> Quad {
  let x = textureLoad(src_tex, min(p + vec2<i32>(0, 1), mx), 0);
  let y = textureLoad(src_tex, min(p + vec2<i32>(1, 1), mx), 0);
  let z = textureLoad(src_tex, min(p + vec2<i32>(1, 0), mx), 0);
  let w = textureLoad(src_tex, min(p, mx), 0);
  return Quad(h4(vec4<f32>(x.r, y.r, z.r, w.r)), h4(vec4<f32>(x.g, y.g, z.g, w.g)), h4(vec4<f32>(x.b, y.b, z.b, w.b)));
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid_raw: vec3<u32>) {
  // Row-band encodes dispatch a slice of the block grid starting at row y0.
  let gid = vec3<u32>(gid_raw.x, gid_raw.y + params.y0, gid_raw.z);
  if (gid.x >= params.blocks_x || gid.y >= params.blocks_y) { return; }
  let bi = gid.y * params.blocks_x + gid.x;
  let base = vec2<i32>(i32(gid.x) * 4, i32(gid.y) * 4);

  // The block as four 2×2 quads per channel (quad 1 = top right, 2 = bottom
  // left, 3 = bottom right), components in gather order: x = (0,1),
  // y = (1,1), z = (1,0), w = (0,0). Interior blocks gather between each
  // quad's texel centres, normalised by the PHYSICAL (padded) texture size;
  // blocks straddling the source edge clamp instead.
  var r0: h4; var r1: h4; var r2: h4; var r3: h4;
  var g0: h4; var g1: h4; var g2: h4; var g3: h4;
  var b0: h4; var b1: h4; var b2: h4; var b3: h4;
  if (u32(base.x) + 4u <= params.width && u32(base.y) + 4u <= params.height) {
    let uv = (vec2<f32>(base) + 1.0) / vec2<f32>(textureDimensions(src_tex));
    r0 = h4(textureGather(0, src_tex, smp, uv));
    g0 = h4(textureGather(1, src_tex, smp, uv));
    b0 = h4(textureGather(2, src_tex, smp, uv));
    r1 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(2, 0)));
    g1 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(2, 0)));
    b1 = h4(textureGather(2, src_tex, smp, uv, vec2<i32>(2, 0)));
    r2 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(0, 2)));
    g2 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(0, 2)));
    b2 = h4(textureGather(2, src_tex, smp, uv, vec2<i32>(0, 2)));
    r3 = h4(textureGather(0, src_tex, smp, uv, vec2<i32>(2, 2)));
    g3 = h4(textureGather(1, src_tex, smp, uv, vec2<i32>(2, 2)));
    b3 = h4(textureGather(2, src_tex, smp, uv, vec2<i32>(2, 2)));
  } else {
    let mx = vec2<i32>(i32(params.width) - 1, i32(params.height) - 1);
    let q0 = load_quad(base, mx); r0 = q0.r; g0 = q0.g; b0 = q0.b;
    let q1 = load_quad(base + vec2<i32>(2, 0), mx); r1 = q1.r; g1 = q1.g; b1 = q1.b;
    let q2 = load_quad(base + vec2<i32>(0, 2), mx); r2 = q2.r; g2 = q2.g; b2 = q2.b;
    let q3 = load_quad(base + vec2<i32>(2, 2), mx); r3 = q3.r; g3 = q3.g; b3 = q3.b;
  }

  // Deviations from the mean, 255/16 of the unit range.
  let m = floor(h3(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3)) * h(63.75) + h(0.5)) * h(1.0 / 64.0);
  let dr0 = r0 * h(15.9375) - m.x; let dr1 = r1 * h(15.9375) - m.x; let dr2 = r2 * h(15.9375) - m.x; let dr3 = r3 * h(15.9375) - m.x;
  let dg0 = g0 * h(15.9375) - m.y; let dg1 = g1 * h(15.9375) - m.y; let dg2 = g2 * h(15.9375) - m.y; let dg3 = g3 * h(15.9375) - m.y;
  let db0 = b0 * h(15.9375) - m.z; let db1 = b1 * h(15.9375) - m.z; let db2 = b2 * h(15.9375) - m.z; let db3 = b3 * h(15.9375) - m.z;
  let l0 = dr0 + dg0 + db0; let l1 = dr1 + dg1 + db1; let l2 = dr2 + dg2 + db2; let l3 = dr3 + dg3 + db3;
  let vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
  let vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
  let vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
  let total = vrr + vgg + vbb;
  // Sums over the right and the bottom half, and what m is off by.
  let hr = dr1 + dr3; let hg = dg1 + dg3; let hb = db1 + db3;
  let vr = hr + (dr0 + dr2); let vg = hg + (dg0 + dg2); let vb = hb + (db0 + db2);
  let right = h3(hsum(hr), hsum(hg), hsum(hb));
  let bottom = h3(hsum(dr2 + dr3), hsum(dg2 + dg3), hsum(db2 + db3));
  let dm = h3(hsum(vr), hsum(vg), hsum(vb)) * h(1.0 / 16.0);

  // ------------------------------------------------------------ planar --
  // gx = Σx·d and gy = Σy·d about the true mean; corners O, H, V relative to
  // m; e* = rounding errors of the decoded corners.
  let gx = h3(vr.y + vr.z, vg.y + vg.z, vb.y + vb.z) + right * h(2.0) - dm * h(24.0);
  let gy = h3(vr.x + vr.y, vg.x + vg.y, vb.x + vb.y) + bottom * h(2.0) - dm * h(24.0);
  let so = dm - (gx + gy) * h(0.075);
  let sh = dm + gx * h(0.125) - gy * h(0.075);
  let sv = dm + gy * h(0.125) - gx * h(0.075);
  // 6-bit codes expand to 4q + ⌊q/16⌋, 7-bit ones to 2q + ⌊q/64⌋.
  let top = h3(63.0, 127.0, 63.0);
  let x1 = h3(4.0, 2.0, 4.0);
  let x0 = h3(1.0 / 16.0, 1.0 / 64.0, 1.0 / 16.0);
  let qo = encode3(m + so, top);
  let qh = encode3(m + sh, top);
  let eo = (qo * x1 + floor(qo * x0)) * LV - m - so;
  let eh = (qh * x1 + floor(qh * x0)) * LV - m - sh;
  let qv = encode3(m + sv - eh * h(4.5 / 7.0), top);
  let ev = (qv * x1 + floor(qv * x0)) * LV - m - sv;
  let pe = (eo * eo + eh * eh + ev * ev) * h(3.5) + eo * (eh + ev) * h(0.5) + eh * ev * h(4.5);
  // Plus 8 levels² for the rounding of the interpolated samples.
  let planar_est = total - (dot(gx, gx) + dot(gy, gy)) * h(0.05) + sum3(pe) + h(8.0) * LV * LV;

  // -------------------------------------------------------------- ETC1 --
  // Either flip's halves are pairs of whole quads: 0, 2 | 1, 3 or 0, 1 | 2, 3.
  let lr = sum3(right);
  let lb = sum3(bottom);
  let flip = h(0.9) * lb * lb - h(3.0) * dot(bottom, bottom) < h(0.9) * lr * lr - h(3.0) * dot(right, right);
  let mu1 = select(right, bottom, flip) * h(0.125);
  let mu0 = dm * h(2.0) - mu1;
  // Differential mode if the 5-bit codes are within the 3-bit delta range.
  let w0 = encode3(m + mu0, h3(31.0));
  let w1 = encode3(m + mu1, h3(31.0));
  let wd = w1 - w0;
  let wide = all(wd >= h3(-4.0)) && all(wd <= h3(3.0));
  let n0 = select(encode3(m + mu0, h3(15.0)), w0, wide);
  let n1 = select(encode3(m + mu1, h3(15.0)), w1, wide);
  let s0 = fit_half(l0, select(l2, l1, flip), mu0, m, n0, wide);
  let s1 = fit_half(select(l1, l2, flip), l3, mu1, m, n1, wide);
  // The shifted codes must still fit the delta.
  let sd = s1.c - s0.c;
  let ok = !wide || (all(sd >= h3(-4.0)) && all(sd <= h3(3.0)));
  let etc_est = total - (dot(mu0, mu0) + dot(mu1, mu1)) * h(8.0) + select(s0.est0 + s1.est0, s0.est + s1.est, ok);

  var hi: u32;
  var lo: u32;
  if (etc_est <= planar_est) {
    let c0 = select(n0, s0.c, ok);
    let c1 = select(n1, s1.c, ok);
    let t0 = select(s0.t0, s0.t, ok);
    let t1 = select(s1.t0, s1.t, ok);
    let lum0 = select(s0.lum0, s0.lum, ok);
    let lum1 = select(s1.lum0, s1.lum, ok);
    // A byte per channel: base5 · 8 + (delta & 7), or base4a · 16 + base4b.
    let cd = c1 - c0;
    let f = hu3(select(c0 * h(16.0) + c1, c0 * h(8.0) + select(cd, cd + h(8.0), cd < h3(0.0)), wide));
    hi = (f.x << 24u) | (f.y << 16u) | (f.z << 8u) | (t0 << 5u) | (t1 << 2u) | select(0u, 2u, wide) | select(0u, 1u, flip);
    // Low plane: large modifier. High plane: negative.
    let k0 = sum2(mods(t0)) * h(1.5);
    let k1 = sum2(mods(t1)) * h(1.5);
    let d0 = l0 - lum0;
    let d1 = l1 - select(lum1, lum0, flip);
    let d2 = l2 - select(lum0, lum1, flip);
    let d3 = l3 - lum1;
    lo = plane(abs(d0) > h4(k0), abs(d1) > h4(select(k1, k0, flip)), abs(d2) > h4(select(k0, k1, flip)), abs(d3) > h4(k1))
       | (plane(d0 < h4(0.0), d1 < h4(0.0), d2 < h4(0.0), d3 < h4(0.0)) << 16u);
  } else {
    let o = hu3(qo);
    let i = hu3(qh);
    let j = hu3(qv);
    // In the ETC1 view R and G must stay in range (bits 31 and 23 are free
    // for that) and B must not: bits 15-13 = 111 with bit 10 = 0, or 000
    // with bit 10 = 1, whichever overflows.
    let rx = (o.x << 1u) | (o.y >> 6u);
    let gx7 = ((o.y & 63u) << 1u) | (o.z >> 5u);
    hi = select(0u, 0x80000000u, below(rx)) | (o.x << 25u) | ((o.y + (o.y & 64u)) << 17u) | select(0u, 0x800000u, below(gx7))
       | ((o.z & 32u) << 11u) | ((o.z & 24u) << 8u) | ((o.z & 7u) << 7u)
       | select(0x400u, 0xE000u, ((o.z >> 3u) & 3u) + ((o.z >> 1u) & 3u) >= 4u) | (i.x + (i.x & 62u)) | 2u;
    lo = (i.y << 25u) | (i.z << 19u) | (j.x << 13u) | (j.y << 6u) | j.z;
  }

  // ------------------------------------------------------------- T / H --
  let best = min(etc_est, planar_est);
  if (best > h(1000.0) * LV * LV) {
    // Covariance of p − luma/6: with cl = C·1/6 it is C − cl_i − cl_j + Σcl/6.
    let vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
    let vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
    let vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
    let cl = h3(vrr + vrg + vrb, vrg + vgg + vgb, vrb + vgb + vbb) * h(1.0 / 6.0);
    let cc = sum3(cl) * h(1.0 / 6.0);
    let vd = h3(vrr, vgg, vbb) - cl * h(2.0) + cc;
    let vm = max(vd.x, max(vd.y, vd.z));
    // Its largest column, turned into weights for p itself.
    let zr = vd.x == vm;
    let zg = vd.y == vm;
    let col = select(select(h3(vrb, vgb, vbb) - cl.z, h3(vrg, vgg, vgb) - cl.y, zg), h3(vrr, vrg, vrb) - cl.x, zr) - cl + cc;
    let cn = col * (h(1.0) / max(vm, h(0.01)));
    let ax = cn - sum3(cn) * h(1.0 / 6.0);
    // Cluster A is the texels beyond the mean, B the others.
    let p0 = dr0 * ax.x + dg0 * ax.y + db0 * ax.z > h4(0.0);
    let p1 = dr1 * ax.x + dg1 * ax.y + db1 * ax.z > h4(0.0);
    let p2 = dr2 * ax.x + dg2 * ax.y + db2 * ax.z > h4(0.0);
    let p3 = dr3 * ax.x + dg3 * ax.y + db3 * ax.z > h4(0.0);
    let f0 = select(h4(0.0), h4(1.0), p0); let f1 = select(h4(0.0), h4(1.0), p1);
    let f2 = select(h4(0.0), h4(1.0), p2); let f3 = select(h4(0.0), h4(1.0), p3);
    let nA = bsum(f0, f1, f2, f3);
    let nB = h(16.0) - nA;
    let sA = h3((dot(dr0, f0) + dot(dr1, f1)) + (dot(dr2, f2) + dot(dr3, f3)),
                (dot(dg0, f0) + dot(dg1, f1)) + (dot(dg2, f2) + dot(dg3, f3)),
                (dot(db0, f0) + dot(db1, f1)) + (dot(db2, f2) + dot(db3, f3)));
    let iA = h(1.0) / max(nA, h(1.0));
    let iB = h(1.0) / max(nB, h(1.0));
    let mA = sA * iA;
    let mB = -sA * iB;
    // Their means as RGB444 codes, decoded colours, and the variance left.
    let cA = encode3(m + mA, h3(15.0));
    let cB = encode3(m + mB, h3(15.0));
    let zA = cA * (h(17.0) * LV) - m;
    let zB = cB * (h(17.0) * LV) - m;
    let eA = zA - mA;
    let eB = zB - mB;
    let left = total - dot(sA, mA - mB) + (nA * dot(eA, eA) + nB * dot(eB, eB));
    // Luma deviations from the own cluster's colour.
    let yA = h4(sum3(zA));
    let yB = h4(sum3(zB));
    let d0 = l0 - select(yB, yA, p0); let d1 = l1 - select(yB, yA, p1);
    let d2 = l2 - select(yB, yA, p2); let d3 = l3 - select(yB, yA, p3);
    let u0 = abs(d0); let u1 = abs(d1); let u2 = abs(d2); let u3 = abs(d3);
    let uA = (dot(u0, f0) + dot(u1, f1)) + (dot(u2, f2) + dot(u3, f3));
    let uB = bsum(u0, u1, u2, u3) - uA;
    // H: both clusters ± one distance.
    let tH = nearest_dist((uA + uB) * h(1.0 / 48.0));
    let xH = dist(tH);
    let estH = (h(48.0) * xH - h(2.0) * (uA + uB)) * xH;
    // T: one cluster on 0, ± a distance (1.2 times its mean deviation; the
    // texels nearer 0 take 0), the other one flat.
    let tA = nearest_dist(uA * iA * h(0.4));
    let tB = nearest_dist(uB * iB * h(0.4));
    let xA = dist(tA);
    let xB = dist(tB);
    let kA = h4(h(1.5) * xA);
    let kB = h4(h(1.5) * xB);
    let v0 = max(u0 - select(kB, kA, p0), h4(0.0)); let v1 = max(u1 - select(kB, kA, p1), h4(0.0));
    let v2 = max(u2 - select(kB, kA, p2), h4(0.0)); let v3 = max(u3 - select(kB, kA, p3), h4(0.0));
    let vA = (dot(v0, f0) + dot(v1, f1)) + (dot(v2, f2) + dot(v3, f3));
    let vB = bsum(v0, v1, v2, v3) - vA;
    let estA = h(-2.0) * xA * vA;
    let estB = h(-2.0) * xB * vB;
    let useA = estA < estB;
    let estT = min(estA, estB);
    if (left + min(estH, estT) < best) {
      let isT = estT < estH;
      let a = hu3(cA);
      let b = hu3(cB);
      // T: colour 1 is the flat cluster (index 0), colour 2's indices are
      // 1, 2, 3 = +, 0, −. H: indices 0, 1 are colour 1 +, −, and 2, 3
      // colour 2 +, −; the distance's low bit is colour 1 ≥ colour 2.
      let a_ge_b = ((a.x << 8u) | (a.y << 4u) | a.z) >= ((b.x << 8u) | (b.y << 4u) | b.z);
      let aSecond = select(a_ge_b != ((tH & 1u) == 1u), useA, isT);
      let c1 = select(a, b, aSecond);
      let c2 = select(b, a, aSecond);
      // Same trick as for planar: R has to leave the ETC1 range for T; for H
      // R has to stay and G to leave.
      if (isT) {
        let t = select(tB, tA, useA);
        hi = select(0x04000000u, 0xE0000000u, (c1.x >> 2u) + (c1.x & 3u) >= 4u) | ((c1.x & 12u) << 25u) | ((c1.x & 3u) << 24u) | (c1.y << 20u) | (c1.z << 16u)
           | (c2.x << 12u) | (c2.y << 8u) | (c2.z << 4u) | ((t & 6u) << 1u) | 2u | (t & 1u);
      } else {
        hi = select(0u, 0x80000000u, below((c1.x << 3u) | (c1.y >> 1u))) | (c1.x << 27u) | ((c1.y >> 1u) << 24u)
           | select(0x40000u, 0xE00000u, ((c1.y & 1u) << 1u) + (c1.z >> 3u) + ((c1.z >> 1u) & 3u) >= 4u)
           | ((c1.y & 1u) << 20u) | ((c1.z & 8u) << 16u) | ((c1.z & 7u) << 15u)
           | (c2.x << 11u) | (c2.y << 7u) | (c2.z << 3u) | (tH & 4u) | 2u | ((tH >> 1u) & 1u);
      }
      let k = select(h4(0.0), select(kB, kA, useA), isT);
      let two = vec4<bool>(aSecond);
      let o0 = p0 == two; let o1 = p1 == two; let o2 = p2 == two; let o3 = p3 == two;
      let q = vec4<bool>(isT);
      lo = plane(select(d0 < k, o0 & (u0 > k), q), select(d1 < k, o1 & (u1 > k), q), select(d2 < k, o2 & (u2 > k), q), select(d3 < k, o3 & (u3 > k), q))
         | (plane(select(o0, o0 & (d0 <= k), q), select(o1, o1 & (d1 <= k), q), select(o2, o2 & (d2 <= k), q), select(o3, o3 & (d3 <= k), q)) << 16u);
    }
  }

  dst[bi] = vec2<u32>(bswap(hi), bswap(lo));
}
