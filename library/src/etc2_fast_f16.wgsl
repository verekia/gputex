// etc2 rgb8 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback etc2.wgsl is the same text with `h` aliased to f32, and
// etc2_ref.ts's 'fast' mode is its CPU mirror.
//
// Every block gets a planar fit (a colour gradient) and an ETC1 fit (two
// halves, each one colour plus a per-texel luma offset from a table), and
// takes the one with the lower estimated error. Everything is computed
// relative to the block mean in units of 16 levels (one 8-bit level = LV),
// which keeps all sums and squared errors in f16; the block's own variance is
// left out of both estimates.
//
//   • LUMA IS A SCALAR. An ETC1 modifier shifts all channels alike, so per
//     texel err(m) = |e|² − 2mu + 3m² for the luma deviation u. A half's
//     error is its variance + 8·|base − mean|² + the sum of the smaller of
//     3m² − 2mu over the table's two magnitudes, which collapses to
//       12(a² + b²) − (a + b)·Σu − (b − a)·Σ|u − 1.5(a + b)|:
//     one subtraction per texel and table. The texels' colours are only
//     needed as sums over halves, never one by one.
//   • TABLES: two candidates — the first whose large magnitude reaches the
//     farthest texel and its lower neighbour. One alone loses 0.7 dB or more;
//     a third (small magnitude matching the mean distance) gains 0.02 dB.
//   • FLIP: the split leaving less within its halves, counting only a tenth
//     of the luma variance as error. Gray blocks have no chroma to steer that
//     choice, so they price both flips (0.3 dB on roughness maps), on one
//     channel. They are recognised by their channel sums, which costs next to
//     nothing; a coloured block with equal sums merely takes the same detour.
//   • PLANAR: least-squares corners are three fixed combinations of Σx·d and
//     Σy·d and explain 0.05(gx² + gy²) of the variance. Rounding them costs a
//     quadratic form whose H·V term is large, so V is rounded with H's
//     rounding error taken into account (free: +0.1 dB on smooth normals,
//     +0.2 dB on displacement).
//   • The modifier tables are packed into words rather than arrays, which
//     GPUs without indexable registers would keep in memory.
//
// SPEED comes first. The kernel before it made the same decisions with f32
// sums, one array of lumas per column and separate gray and colour paths from
// the first load on. This one gives the same PSNR (RGB, 13 images: +0.03 dB
// on average, −0.03..+0.17) for ×0.65–0.77 the static cost on Mali and
// ×0.85–0.87 on Adreno; gray blocks ×0.66–0.85 and ×0.97. The f32 module is at
// ×0.71–1.00. (Arm malioc, Mesa ir3: compiler estimates, not timings.)
//
// T AND H MODE — two colours per block, for coloured edges, facets and text —
// are never emitted. Together with a second base colour per half they gained
// 1.9 dB on average, but doubled the arithmetic of a colour block.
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
const LV = h(16.0 / 255.0);

fn sum2(v: h2) -> h { return v.x + v.y; }
fn sum3(v: h3) -> h { return v.x + v.y + v.z; }
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }


// Codes 0..top nearest to a colour.
fn encode3(v: h3, top: h3) -> h3 { return floor(clamp(v * h(1.0 / 16.0), h3(0.0), h3(1.0)) * top + h(0.5)); }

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
// The better of two tables for 8 lumas against a base of luma o: the first
// whose large modifier (three times it, on the luma scale) reaches the
// farthest texel, and its lower neighbour.
fn tables(l0: h4, l1: h4, o: h) -> Tab {
  let u0 = abs(l0 - o);
  let u1 = abs(l1 - o);
  let su = hsum(u0 + u1);
  let mx = max(u0, u1);
  let far = rank7(max(max(mx.x, mx.y), max(mx.z, mx.w)), h4(24.0, 51.0, 87.0, 126.0) * LV, h3(180.0, 240.0, 318.0) * LV);
  return better(table(u0, u1, su, far), table(u0, u1, su, max(far, 1u) - 1u));
}

// Decoded base colour: 5-bit codes expand to 8q + ⌊q/4⌋, 4-bit ones to 17q.
fn expand(c: h3, wide: bool) -> h3 { return select(c * h(17.0), c * h(8.0) + floor(c * h(0.25)), wide) * LV; }

// ETC1 fit of the block split into halves of two quads each: 0, 2 | 1, 3, or
// 0, 1 | 2, 3 when flipped. est = its error less the block's variance, c =
// base codes, lum = luma of the decoded bases; m, right and bottom as below.
struct Fit { est: h, c0: h3, c1: h3, wide: bool, flip: bool, t0: u32, t1: u32, lum0: h, lum1: h };
fn fit(l0: h4, l1: h4, l2: h4, l3: h4, m: h3, right: h3, bottom: h3, flip: bool) -> Fit {
  let mu1 = select(right, bottom, flip) * h(0.125);
  // Differential mode if the 5-bit codes are within the 3-bit delta range.
  let w0 = encode3(m - mu1, h3(31.0));
  let w1 = encode3(m + mu1, h3(31.0));
  let wd = w1 - w0;
  let wide = all(wd >= h3(-4.0)) && all(wd <= h3(3.0));
  let c0 = select(encode3(m - mu1, h3(15.0)), w0, wide);
  let c1 = select(encode3(m + mu1, h3(15.0)), w1, wide);
  let b0 = expand(c0, wide) - m;
  let b1 = expand(c1, wide) - m;
  let e0 = b0 + mu1;
  let e1 = b1 - mu1;
  let lum0 = sum3(b0);
  let lum1 = sum3(b1);
  let p = tables(l0, select(l2, l1, flip), lum0);
  let q = tables(select(l1, l2, flip), l3, lum1);
  let est = h(8.0) * (dot(e0, e0) + dot(e1, e1)) - h(16.0) * dot(mu1, mu1) + (p.est + q.est);
  return Fit(est, c0, c1, wide, flip, p.t, q.t, lum0, lum1);
}
// The same for a gray block, on one channel: halves l0, l1 | l2, l3; mu1 =
// the second half's mean relative to m.
fn fit_gray(l0: h4, l1: h4, l2: h4, l3: h4, m: h, mu1: h, flip: bool) -> Fit {
  let mu = h2(-mu1, mu1);
  let u = clamp((m + mu) * h(1.0 / 16.0), h2(0.0), h2(1.0));
  let w = floor(u * h(31.0) + h(0.5));
  let wd = w.y - w.x;
  let wide = wd >= h(-4.0) && wd <= h(3.0);
  let c = select(floor(u * h(15.0) + h(0.5)), w, wide);
  let b = select(c * h(17.0), c * h(8.0) + floor(c * h(0.25)), wide) * LV - m;
  let e = b - mu;
  let lum = b * h(3.0);
  let p = tables(l0, l1, lum.x);
  let q = tables(l2, l3, lum.y);
  let est = h(24.0) * dot(e, e) - h(48.0) * mu1 * mu1 + (p.est + q.est);
  return Fit(est, h3(c.x), h3(c.y), wide, flip, p.t, q.t, lum.x, lum.y);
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

  // Sums over the right half, the bottom half and the block, per channel. m
  // is the mean ×16; everything else is relative to it, in the same units.
  let hr = r1 + r3; let hg = g1 + g3; let hb = b1 + b3;
  let vr = hr + (r0 + r2); let vg = hg + (g0 + g2); let vb = hb + (b0 + b2);
  let m = h3(hsum(vr), hsum(vg), hsum(vb));
  let m8 = m * h(8.0);
  let right = h3(hsum(hr), hsum(hg), hsum(hb)) * h(16.0) - m8;
  let bottom = h3(hsum(r2 + r3), hsum(g2 + g3), hsum(b2 + b3)) * h(16.0) - m8;
  // Lumas.
  let lm = sum3(m);
  let l0 = (r0 + g0 + b0) * h(16.0) - lm;
  let l1 = (r1 + g1 + b1) * h(16.0) - lm;
  let l2 = (r2 + g2 + b2) * h(16.0) - lm;
  let l3 = (r3 + g3 + b3) * h(16.0) - lm;

  // ------------------------------------------------------------ planar --
  // gx = Σx·d and gy = Σy·d for d = colour − mean; corners O, H, V relative
  // to m; e* = rounding errors of the decoded corners.
  let gx = h3(vr.y + vr.z, vg.y + vg.z, vb.y + vb.z) * h(16.0) - m8 + right * h(2.0);
  let gy = h3(vr.x + vr.y, vg.x + vg.y, vb.x + vb.y) * h(16.0) - m8 + bottom * h(2.0);
  let so = (gx + gy) * h(-0.075);
  let sh = gx * h(0.125) - gy * h(0.075);
  let sv = gy * h(0.125) - gx * h(0.075);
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
  // Less the block's variance, as for ETC1; plus 8 levels² for the rounding
  // of the interpolated samples.
  let planar_est = sum3(pe) - (dot(gx, gx) + dot(gy, gy)) * h(0.05) + h(8.0) * LV * LV;

  // -------------------------------------------------------------- ETC1 --
  var f: Fit;
  if (all(m.xy == m.yz) && all(right.xy == right.yz) && all(bottom.xy == bottom.yz)) {
    // Gray (or as good as): both flips.
    f = fit_gray(l0, l2, l1, l3, m.x, right.x * h(0.125), false);
    let g = fit_gray(l0, l1, l2, l3, m.x, bottom.x * h(0.125), true);
    if (g.est < f.est) { f = g; }
  } else {
    let lr = sum3(right);
    let lb = sum3(bottom);
    f = fit(l0, l1, l2, l3, m, right, bottom, h(0.9) * lb * lb - h(3.0) * dot(bottom, bottom) < h(0.9) * lr * lr - h(3.0) * dot(right, right));
  }

  var hi: u32;
  var lo: u32;
  if (f.est <= planar_est) {
    // A byte per channel: base5 · 8 + (delta & 7), or base4a · 16 + base4b.
    let cd = f.c1 - f.c0;
    let c = hu3(select(f.c0 * h(16.0) + f.c1, f.c0 * h(8.0) + select(cd, cd + h(8.0), cd < h3(0.0)), f.wide));
    hi = (c.x << 24u) | (c.y << 16u) | (c.z << 8u) | (f.t0 << 5u) | (f.t1 << 2u) | select(0u, 2u, f.wide) | select(0u, 1u, f.flip);
    // Low plane: large modifier. High plane: negative.
    let k0 = sum2(mods(f.t0)) * h(1.5);
    let k1 = sum2(mods(f.t1)) * h(1.5);
    let d0 = l0 - f.lum0;
    let d1 = l1 - select(f.lum1, f.lum0, f.flip);
    let d2 = l2 - select(f.lum0, f.lum1, f.flip);
    let d3 = l3 - f.lum1;
    lo = plane(abs(d0) > h4(k0), abs(d1) > h4(select(k1, k0, f.flip)), abs(d2) > h4(select(k0, k1, f.flip)), abs(d3) > h4(k1))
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

  dst[bi] = vec2<u32>(bswap(hi), bswap(lo));
}
