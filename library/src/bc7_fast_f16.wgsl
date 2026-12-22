// bc7 encoder — f16 variant (requires the shader-f16 feature). The f32
// fallback bc7.wgsl is the same text with `h` aliased to f32.
//
// TWO BC7 MODES, chosen per block from the covariance, then encoded ONCE by
// the same per-texel code:
//   • mode 6: one RGBA line, 16 levels, 7-bit + p-bit endpoints — the best
//     single-subset mode when the block's colours lie near one line.
//   • mode 4: "rotation": one channel (ch) becomes its own scalar plane with
//     6-bit endpoints, the other three share a 5-bit line; a 2-bit and a
//     3-bit index set, the 3-bit set going to whichever plane carries more
//     variance (idxMode). Decorrelated channels — normal maps, channel-packed
//     atlases, noisy chroma in photos, independent alpha — are exactly where
//     any single 4-D line fails.
//
// MODE DECISION (closed form, no trial encodes): score = variance a
// candidate explains net of its quantisation.
//   mode 6:  (224/225)·λ                       (λ = principal eigenvalue)
//   mode 4:  Q3·max(λc, σ²c) + Q2·min(λc, σ²c) − N4
// with σ²c the split channel's variance and λc the principal eigenvalue of
// the other three. Eigenvalues are ½(T + √(2S − T²)) from the trace T and
// squared-entry sum S of the covariance; removing a channel updates both by
// subtraction, so all four candidates cost a few vec4 operations.
//   Q3 = 0.982, Q2 = 0.9375: explained fractions of 8- and 4-level index
//     sets (48/49 and 8/9 for uniform data; the refit follows clusters, so
//     4 levels do better than that — 8/9 cost up to 0.4 dB).
//   N4: flat charge for mode 4's coarser endpoint codes, ×256 covariance
//     units. It is 0.15 for opaque blocks but 0.45 for translucent ones: on
//     opaque blocks mode 6 also has to spend its p-bits on keeping alpha at
//     255, which mode 4 gets for free. (One shared value loses 0.8 dB on
//     soft-alpha sprites or 0.4 dB on smooth normal maps.)
//
// FIT: project on the axis (for mode 4 the split channel is its own
// coordinate), assign levels over a slightly inset range, and regress the
// coordinates on the levels — three moments give the least-squares end
// points of each plane, no second pass over the texels. 30% of endpoint 0's
// rounding error is passed on to endpoint 1 with opposite sign, centring
// the error on the texels in between.
//   Against the previous kernel (extents end points, no refit), RGBA PSNR:
//   colour +0.06..0.55 dB, normal maps +0.25..0.9, packed ORM
//   +0.05..0.6, alpha +0.4..0.85; gray maps ±0.01.
//
// SHAPE: the block is sixteen vec4s (one per channel per 2×2 quad) in
// registers, every per-texel pass is four vec4 operations; no texel array,
// no loops, and both modes run the same instructions up to the final bit
// packing — content that benefits from mode 4 mixes it with mode 6 in nearly
// every SIMD group, so separate passes would cost every warp both.
//   • One quantiser covers both endpoint formats (7-bit + p / 5- and 6-bit).
//   • The anchor rule (texel 0's index must lie in the lower half) is
//     applied BEFORE indexing by mirroring the plane's map.
//   • Index rows accumulate as float fields (≤ 2^16, exact).
//   Static cost against the previous kernel, which had no refit (Mesa ir3 /
//   ACO, Arm malioc; all branches): ×0.96 (Adreno), ×1.0–1.12 (Mali),
//   ×1.04 (RDNA3). Compiler estimates, not timings.
//
// GRAY + opaque blocks (every texel R == G == B, A == 1) are a 1-D problem
// and take their own tail in the integer domain:
//   – span ≤ 15: LOSSLESS. With integer endpoints ≤ 15 apart, mode 6's
//     rounded palette covers every integer between them and
//     round(15·(v − e0)/d) selects it (exhaustively verified, either tie
//     rounding). Even endpoints step outward while the span stays ≤ 15 so
//     both p-bits are 1 and alpha decodes to exactly 255 — free for RGB
//     (alpha = 254 + p is otherwise wrong on up to half the texels, which
//     capped RGBA PSNR at ~51 dB on smooth maps).
//   – span > 15: closed-form scalar least squares, with all four p-bit
//     combinations priced INCLUDING the alpha term, accept-if-better.
//
// An exhaustive oracle over modes 6/4/5 is 0.1–0.5 dB away on most content.
// Refitting both planes first and comparing the variance they really explain
// (what astc4x4_fast_f16.wgsl does, where it pays) gained 0.07 dB on average
// here and 0.3 dB on cut-outs, for 11–19% more code: not adopted.
// Mode 1 (two subsets) bought ~+1.3 dB on multi-modal content for up to 3×
// the pass. The CPU reference decoder handles modes 1, 4 and 6 (bc7_ref.ts).
//
// MODE 6 BIT LAYOUT (LSB-first):
//   bits 0..6    mode field      (0b1000000 — only bit 6 is 1)
//   bits 7..13   R0 (7-bit)   bits 14..20 R1   bits 21..27 G0   bits 28..34 G1
//   bits 35..41  B0   bits 42..48 B1   bits 49..55 A0   bits 56..62 A1
//   bit  63      P0   bit 64 P1        endpoint = 2·(7 bits) + P
//   bits 65..67  pixel 0 index (3 bits; anchor, MSB implicit 0)
//   bits 68..71  pixel 1 index (4 bits) ... bits 124..127 pixel 15 index
// MODE 4 BIT LAYOUT (LSB-first): mode 0b10000 (bit 4), rotation @5 (channel
// swapped with alpha), idxMode @7 (0 = colour → 2-bit set, scalar → 3-bit
// set), colour endpoints 6×5 bits @8, alpha endpoints 2×6 @38, 31-bit 2-bit
// index field @50 (pixel 0 anchored to 1 bit), 47-bit 3-bit index field @81
// (pixel 0 anchored to 2 bits). Validated bit-exact against hardware
// bc7-rgba-unorm sampling; decode reference in bc7_ref.ts.
//
// The host selects this module when the device reports shader-f16, falling
// back to bc7.wgsl otherwise.
enable f16;
alias h = f16;
alias h2 = vec2<f16>;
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
fn hu(x: h) -> u32 { return bitcast<u32>(f32(x) + MAGIC) ^ MAGIC_BITS; }
fn hu4(x: h4) -> vec4<u32> { return bitcast<vec4<u32>>(vec4<f32>(x) + MAGIC) ^ vec4<u32>(MAGIC_BITS); }
fn fu(x: f32) -> u32 { return bitcast<u32>(x + MAGIC) ^ MAGIC_BITS; }

// Horizontal reductions of one quad, and of a block given as four quads.
fn hmin(v: h4) -> h { return min(min(v.x, v.y), min(v.z, v.w)); }
fn hmax(v: h4) -> h { return max(max(v.x, v.y), max(v.z, v.w)); }
fn hsum(v: h4) -> h { return (v.x + v.y) + (v.z + v.w); }
fn bmin(a: h4, b: h4, c: h4, d: h4) -> h { return hmin(min(min(a, b), min(c, d))); }
fn bmax(a: h4, b: h4, c: h4, d: h4) -> h { return hmax(max(max(a, b), max(c, d))); }
fn bsum(a: h4, b: h4, c: h4, d: h4) -> h { return hsum((a + b) + (c + d)); }
fn fsum(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 { let s = (a + b) + (c + d); return (s.x + s.y) + (s.z + s.w); }

// One 2×2 quad, one vec4 per channel, in textureGather component order:
// x = (0,1), y = (1,1), z = (1,0), w = (0,0).
struct Quad { r: h4, g: h4, b: h4, a: h4, };
fn load_quad(x: vec2<i32>, y: vec2<i32>) -> Quad {
  let p = h4(textureLoad(src_tex, vec2<i32>(x.x, y.y), 0));
  let q = h4(textureLoad(src_tex, vec2<i32>(x.y, y.y), 0));
  let r = h4(textureLoad(src_tex, vec2<i32>(x.y, y.x), 0));
  let s = h4(textureLoad(src_tex, vec2<i32>(x.x, y.x), 0));
  return Quad(h4(p.x, q.x, r.x, s.x), h4(p.y, q.y, r.y, s.y), h4(p.z, q.z, r.z, s.z), h4(p.w, q.w, r.w, s.w));
}

// One-dimensional least squares for one plane. t = projections relative to
// their mean, tmin / tmax their extremes. Levels L come from the range
// inset by δ/2 = 0.2 of a level at each end (they stay in [0, lmax] without
// a clamp); the regression line t ≈ a + b·L gives the end points. All
// texels on one level: keep the extremes.
fn refit(t0: h4, t1: h4, t2: h4, t3: h4, tmin: h, tmax: h, lmax: h) -> h2 {
  let k = (lmax + h(0.4)) / max(tmax - tmin, h(0.02));
  let o = h(0.3) - tmin * k;
  let l0 = floor(t0 * k + o); let l1 = floor(t1 * k + o);
  let l2 = floor(t2 * k + o); let l3 = floor(t3 * k + o);
  let sL = bsum(l0, l1, l2, l3);
  let sLL = (dot(l0, l0) + dot(l1, l1)) + (dot(l2, l2) + dot(l3, l3));
  let sLt = (dot(l0, t0) + dot(l1, t1)) + (dot(l2, t2) + dot(l3, t3));
  let den = sLL - sL * sL * h(1.0 / 16.0);
  let b = sLt / max(den, h(0.5));
  let a = sL * b * h(-1.0 / 16.0); // Σt = 0
  return select(h2(tmin, tmax), h2(a, a + b * lmax), den > h(0.7));
}

// One quad's indices as two half-rows: x = texels (0,0) (1,0), y = (0,1)
// (1,1), fields st apart; four quads of them as the block's four rows.
fn half_rows(w: h4, st: h) -> vec2<f32> { return vec2<f32>(h2(w.w + w.z * st, w.x + w.y * st)); }
fn pack_rows(i0: h4, i1: h4, i2: h4, i3: h4, st: h) -> vec4<u32> {
  let p = vec4<f32>(half_rows(i0, st), half_rows(i2, st));
  let q = vec4<f32>(half_rows(i1, st), half_rows(i3, st));
  return bitcast<vec4<u32>>(p + q * f32(st * st) + MAGIC) ^ vec4<u32>(MAGIC_BITS);
}

// Endpoint quantiser for both modes. x ∈ [0, 255] → lev, the level the
// decoder reconstructs, and code. one = one-hot mask of the split channel.
struct Quant { lev: h4, code: h4, p: h };
fn quant(x: h4, dual: bool, one: h4) -> Quant {
  // Mode 6: 7 bits + a p-bit shared by the four channels, the p with the
  // lower error (alpha included): level 2·code + p.
  let a = min(floor(x * h(0.5) + h(0.5)), h4(127.0));
  let b = floor(x * h(0.5));
  let ea = a * h(2.0) - x;
  let eb = b * h(2.0) + h(1.0) - x;
  let odd = dot(eb, eb) < dot(ea, ea);
  let c6 = select(a, b, odd);
  let p = select(h(0.0), h(1.0), odd);
  // Mode 4: 5 bits, 6 for the split channel, high bits replicated below.
  let c4 = floor(x * (one * h(32.0 / 255.0) + h(31.0 / 255.0)) + h(0.5));
  let l4 = floor(c4 * (h4(8.25) - one * h(4.1875)));
  var o: Quant;
  o.lev = select(c6 * h(2.0) + p, l4, dual);
  o.code = select(c6, c4, dual);
  o.p = p;
  return o;
}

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
  let c0 = load_quad(xs.xy, ys.xy); let r0 = c0.r; let g0 = c0.g; let b0 = c0.b; let a0 = c0.a;
  let c1 = load_quad(xs.zw, ys.xy); let r1 = c1.r; let g1 = c1.g; let b1 = c1.b; let a1 = c1.a;
  let c2 = load_quad(xs.xy, ys.zw); let r2 = c2.r; let g2 = c2.g; let b2 = c2.b; let a2 = c2.a;
  let c3 = load_quad(xs.zw, ys.zw); let r3 = c3.r; let g3 = c3.g; let b3 = c3.b; let a3 = c3.a;
  let opaque = all(min(min(a0, a1), min(a2, a3)) == h4(1.0));
  let gray = opaque && all(r0 == g0) && all(r0 == b0) && all(r1 == g1) && all(r1 == b1) && all(r2 == g2) && all(r2 == b2) && all(r3 == g3) && all(r3 == b3);

  var w0: u32; var w1: u32; var w2: u32; var w3: u32;

  if (gray) {
    // ---------------- GRAY + opaque: mode 6, integer domain ----------------
    // 8-bit endpoints E = 2q + p; RGB share q, alpha is 254 + p.
    let v0 = floor(vec4<f32>(r0) * 255.0 + 0.5); let v1 = floor(vec4<f32>(r1) * 255.0 + 0.5);
    let v2 = floor(vec4<f32>(r2) * 255.0 + 0.5); let v3 = floor(vec4<f32>(r3) * 255.0 + 0.5);
    let vmin = floor(f32(bmin(r0, r1, r2, r3)) * 255.0 + 0.5);
    let vmax = floor(f32(bmax(r0, r1, r2, r3)) * 255.0 + 0.5);
    var e0 = vmin;
    var e1 = vmax;
    if (vmax - vmin <= 15.0) {
      // Lossless (see header): even endpoints step outward while they can.
      if (fract(e0 * 0.5) == 0.0 && e0 > 0.0 && e1 - e0 < 15.0) { e0 = e0 - 1.0; }
      if (fract(e1 * 0.5) == 0.0 && e1 < 255.0 && e1 - e0 < 15.0) { e1 = e1 + 1.0; }
    } else {
      // Least squares: seed levels L = round(15·(v − vmin)/d), then the pair
      // minimising Σ(v − (1−t)e0 − t·e1)² (t = L/15).
      let ks = 15.0 / (vmax - vmin);
      let os = 0.5 - vmin * ks;
      let l0 = floor(v0 * ks + os); let l1 = floor(v1 * ks + os);
      let l2 = floor(v2 * ks + os); let l3 = floor(v3 * ks + os);
      let sL = fsum(l0, l1, l2, l3);
      let sLL = dot(l0, l0) + dot(l1, l1) + dot(l2, l2) + dot(l3, l3);
      let sv = fsum(v0, v1, v2, v3);
      let sLv = dot(l0, v0) + dot(l1, v1) + dot(l2, v2) + dot(l3, v3);
      let C = sLL * (1.0 / 225.0);
      let B = sL * (1.0 / 15.0) - C;
      let A = 16.0 - sL * (2.0 / 15.0) + C;
      let Y = sLv * (1.0 / 15.0);
      let X = sv - Y;
      let det = A * C - B * B;
      if (det > 1e-3) {
        let f0 = clamp((C * X - B * Y) / det, 0.0, 255.0);
        let f1 = clamp((A * Y - B * X) / det, 0.0, 255.0);
        // Price all p-bit combinations, lanes (p0, p1) = 00 10 01 11, and the
        // seed: squared error − Σv²·3, RGB ×3 plus alpha (254 + p vs 255).
        let p0 = vec4<f32>(0.0, 1.0, 0.0, 1.0);
        let p1 = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        let c0 = 2.0 * clamp(floor((f0 - p0) * 0.5 + 0.5), vec4<f32>(0.0), vec4<f32>(127.0)) + p0;
        let c1 = 2.0 * clamp(floor((f1 - p1) * 0.5 + 0.5), vec4<f32>(0.0), vec4<f32>(127.0)) + p1;
        let pr = 3.0 * (A * c0 * c0 + 2.0 * B * c0 * c1 + C * c1 * c1 - 2.0 * (X * c0 + Y * c1))
          + A * (1.0 - p0) + 2.0 * B * (1.0 - p0) * (1.0 - p1) + C * (1.0 - p1);
        let n0 = 1.0 - 2.0 * fract(vmin * 0.5);
        let n1 = 1.0 - 2.0 * fract(vmax * 0.5);
        let seed = 3.0 * (A * vmin * vmin + 2.0 * B * vmin * vmax + C * vmax * vmax - 2.0 * (X * vmin + Y * vmax))
          + A * n0 + 2.0 * B * n0 * n1 + C * n1;
        let best = min(min(pr.x, pr.y), min(pr.z, pr.w));
        if (best < seed) {
          e0 = select(select(select(c0.w, c0.z, pr.z == best), c0.y, pr.y == best), c0.x, pr.x == best);
          e1 = select(select(select(c1.w, c1.z, pr.z == best), c1.y, pr.y == best), c1.x, pr.x == best);
        }
      }
    }
    // Index map, mirrored up front if texel 0 (v0.w) lands in the upper half.
    var k1 = select(0.0, 15.0 / (e1 - e0), e1 != e0);
    var k0 = 0.5 - e0 * k1;
    if (v0.w * k1 + k0 >= 8.0) {
      let t = e0; e0 = e1; e1 = t;
      k0 = 16.0 - k0;
      k1 = -k1;
    }
    let i0 = h4(clamp(floor(v0 * k1 + k0), vec4<f32>(0.0), vec4<f32>(15.0, 15.0, 15.0, 7.0)));
    let i1 = h4(clamp(floor(v1 * k1 + k0), vec4<f32>(0.0), vec4<f32>(15.0)));
    let i2 = h4(clamp(floor(v2 * k1 + k0), vec4<f32>(0.0), vec4<f32>(15.0)));
    let i3 = h4(clamp(floor(v3 * k1 + k0), vec4<f32>(0.0), vec4<f32>(15.0)));
    let rows = pack_rows(i0, i1, i2, i3, h(16.0));
    let u0 = fu(e0); let u1 = fu(e1);
    let q0 = u0 >> 1u; let q1 = u1 >> 1u;
    let ilo = rows.x | (rows.y << 16u);
    w0 = 0x40u | (q0 << 7u) | (q1 << 14u) | (q0 << 21u) | (q1 << 28u);
    w1 = (q1 >> 4u) | (q0 << 3u) | (q1 << 10u) | (127u << 17u) | (127u << 24u) | (u0 << 31u);
    w2 = (u1 & 1u) | ((ilo & 7u) << 1u) | (ilo & 0xFFFFFFF0u);
    w3 = rows.z | (rows.w << 16u);
  } else {
    // ---------------- Colour: mode 6 or mode 4 ----------------
    // Deviations from the mean, ×16.
    let m = h4(bsum(r0, r1, r2, r3), bsum(g0, g1, g2, g3), bsum(b0, b1, b2, b3), bsum(a0, a1, a2, a3));
    let dr0 = r0 * h(16.0) - m.x; let dr1 = r1 * h(16.0) - m.x; let dr2 = r2 * h(16.0) - m.x; let dr3 = r3 * h(16.0) - m.x;
    let dg0 = g0 * h(16.0) - m.y; let dg1 = g1 * h(16.0) - m.y; let dg2 = g2 * h(16.0) - m.y; let dg3 = g3 * h(16.0) - m.y;
    let db0 = b0 * h(16.0) - m.z; let db1 = b1 * h(16.0) - m.z; let db2 = b2 * h(16.0) - m.z; let db3 = b3 * h(16.0) - m.z;
    let da0 = a0 * h(16.0) - m.w; let da1 = a1 * h(16.0) - m.w; let da2 = a2 * h(16.0) - m.w; let da3 = a3 * h(16.0) - m.w;
    // Covariance.
    let vrr = (dot(dr0, dr0) + dot(dr1, dr1)) + (dot(dr2, dr2) + dot(dr3, dr3));
    let vgg = (dot(dg0, dg0) + dot(dg1, dg1)) + (dot(dg2, dg2) + dot(dg3, dg3));
    let vbb = (dot(db0, db0) + dot(db1, db1)) + (dot(db2, db2) + dot(db3, db3));
    let vaa = (dot(da0, da0) + dot(da1, da1)) + (dot(da2, da2) + dot(da3, da3));
    let vrg = (dot(dr0, dg0) + dot(dr1, dg1)) + (dot(dr2, dg2) + dot(dr3, dg3));
    let vba = (dot(db0, da0) + dot(db1, da1)) + (dot(db2, da2) + dot(db3, da3));
    let vrb = (dot(dr0, db0) + dot(dr1, db1)) + (dot(dr2, db2) + dot(dr3, db3));
    let vga = (dot(dg0, da0) + dot(dg1, da1)) + (dot(dg2, da2) + dot(dg3, da3));
    let vra = (dot(dr0, da0) + dot(dr1, da1)) + (dot(dr2, da2) + dot(dr3, da3));
    let vgb = (dot(dg0, db0) + dot(dg1, db1)) + (dot(dg2, db2) + dot(dg3, db3));
    let nr = h(1.0) / max(max(max(vrr, vgg), max(vbb, vaa)), h(1e-3));
    // C as its diagonal D and the off-diagonal pairs A = (rg, ba),
    // B = (rb, ga), C = (ra, gb), so that C·v is
    // D·v + A.xxyy·v.yxwz + B.xyxy·v.zwxy + C.xyyx·v.wzyx.
    let D = h4(vrr, vgg, vbb, vaa) * nr;
    let A = h2(vrg, vba) * nr;
    let B = h2(vrb, vga) * nr;
    let C = h2(vra, vgb) * nr;
    // Diagonal of its square.
    let D2 = (D * D + A.xxyy * A.xxyy) + (B.xyxy * B.xyxy + C.xyyx * C.xyyx);
    // Plane decision (see header): lam = variance on the best single line,
    // lc[c] = on the best line with channel c removed.
    let T = D.x + D.y + D.z + D.w;
    let S = D2.x + D2.y + D2.z + D2.w;
    let lam = h(0.5) * (T + sqrt(max(h(2.0) * S - T * T, h(0.0))));
    let Tc = h4(T) - D;
    let Sc = (h4(S) - h(2.0) * D2) + D * D;
    let lc = h(0.5) * (Tc + sqrt(max(h(2.0) * Sc - Tc * Tc, h4(0.0))));
    let ex = max(lc, D) * h(0.982) + min(lc, D) * h(0.9375);
    let em = max(max(ex.x, ex.y), max(ex.z, ex.w));
    let dual = em - select(h(0.45), h(0.15), opaque) * nr > lam * h(224.0 / 225.0);
    var ch = select(0u, 1u, ex.y == em);
    ch = select(ch, 2u, ex.z == em);
    ch = select(ch, 3u, ex.w == em);
    // one = one-hot mask of the split channel, 0 for a single plane.
    let one = select(h4(0.0), h4(1.0), vec4<bool>(dual) & (vec4<u32>(ch) == vec4<u32>(0u, 1u, 2u, 3u)));
    let rest = h4(1.0) - one;
    // Axis of the remaining channels: their largest covariance column, then
    // two power steps. All are rescaled by that channel's variance, which
    // keeps a faint line next to a dominant split channel in f16's range.
    let Dr = D * rest;
    let e = max(max(Dr.x, Dr.y), max(Dr.z, Dr.w));
    let j = Dr == h4(e);
    let re = h(1.0) / max(e, h(1e-4));
    var v = select(select(select(h4(C.x, B.y, A.y, D.w), h4(B.x, C.y, D.z, A.y), j.z), h4(A.x, D.y, C.y, B.y), j.y), h4(D.x, A.x, B.x, C.x), j.x) * rest * re;
    v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
    v = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
    v = ((D * v + A.xxyy * v.yxwz) + (B.xyxy * v.zwxy + C.xyyx * v.wzyx)) * rest * re;
    let ax = v * inverseSqrt(max(dot(v, v), h(6.2e-5)));
    // Plane coordinates (t = first plane, s = split channel), then the refit.
    let t0 = (dr0 * ax.x + dg0 * ax.y) + (db0 * ax.z + da0 * ax.w);
    let t1 = (dr1 * ax.x + dg1 * ax.y) + (db1 * ax.z + da1 * ax.w);
    let t2 = (dr2 * ax.x + dg2 * ax.y) + (db2 * ax.z + da2 * ax.w);
    let t3 = (dr3 * ax.x + dg3 * ax.y) + (db3 * ax.z + da3 * ax.w);
    let s0 = (dr0 * one.x + dg0 * one.y) + (db0 * one.z + da0 * one.w);
    let s1 = (dr1 * one.x + dg1 * one.y) + (db1 * one.z + da1 * one.w);
    let s2 = (dr2 * one.x + dg2 * one.y) + (db2 * one.z + da2 * one.w);
    let s3 = (dr3 * one.x + dg3 * one.y) + (db3 * one.z + da3 * one.w);
    // idx1: the 3-bit index set goes to the line, the 2-bit set to the split
    // channel. (Single plane: 16 levels, s is unused.)
    let idx1 = dot(lc - D, one) > h(0.0);
    let Lt = select(h(15.0), select(h(3.0), h(7.0), idx1), dual);
    let Ls = select(h(7.0), h(3.0), idx1);
    let et = refit(t0, t1, t2, t3, bmin(t0, t1, t2, t3), bmax(t0, t1, t2, t3), Lt);
    let es = refit(s0, s1, s2, s3, bmin(s0, s1, s2, s3), bmax(s0, s1, s2, s3), Ls);
    // End points in [0, 255], quantised one after the other (see header).
    let mv = m * h(255.0 / 16.0);
    let axv = ax * h(255.0 / 16.0);
    let onv = one * h(255.0 / 16.0);
    let x0 = clamp(mv + et.x * axv + es.x * onv, h4(0.0), h4(255.0));
    let q0 = quant(x0, dual, one);
    let x1 = clamp(mv + et.y * axv + es.y * onv - (q0.lev - x0) * h(0.3), h4(0.0), h4(255.0));
    let q1 = quant(x1, dual, one);
    // Index maps from the stored coordinates, i = round(saturate(t·k + o)·L),
    // using the decoded end points' positions on the axis.
    let e0 = (q0.lev - mv) * h(16.0 / 255.0);
    let de = (q1.lev - q0.lev) * h(16.0 / 255.0);
    let dt = dot(de, ax);
    let ds = dot(de, one);
    var kt = select(h(0.0), h(1.0) / dt, abs(dt) > h(0.03));
    var ks = select(h(0.0), h(1.0) / ds, abs(ds) > h(0.03));
    var ot = -dot(e0, ax) * kt;
    var os = -dot(e0, one) * ks;
    // Anchor rule: mirror a plane whose texel 0 (t0.w) lands in the upper half.
    let ft = t0.w * kt + ot >= h(0.5);
    let fs = s0.w * ks + os >= h(0.5);
    kt = select(kt, -kt, ft); ot = select(ot, h(1.0) - ot, ft);
    ks = select(ks, -ks, fs); os = select(os, h(1.0) - os, fs);
    let sw = select(vec4<bool>(ft), vec4<bool>(fs), one > h4(0.5));
    let I0 = hu4(select(q0.code, q1.code, sw));
    let I1 = hu4(select(q1.code, q0.code, sw));
    // (min on the anchor: a tie or rounding noise can still reach the half.)
    let i0 = min(floor(saturate(t0 * kt + ot) * Lt + h(0.5)), h4(Lt, Lt, Lt, floor(Lt * h(0.5))));
    let i1 = floor(saturate(t1 * kt + ot) * Lt + h(0.5));
    let i2 = floor(saturate(t2 * kt + ot) * Lt + h(0.5));
    let i3 = floor(saturate(t3 * kt + ot) * Lt + h(0.5));
    let j0 = min(floor(saturate(s0 * ks + os) * Ls + h(0.5)), h4(Ls, Ls, Ls, floor(Ls * h(0.5))));
    let j1 = floor(saturate(s1 * ks + os) * Ls + h(0.5));
    let j2 = floor(saturate(s2 * ks + os) * Ls + h(0.5));
    let j3 = floor(saturate(s3 * ks + os) * Ls + h(0.5));
    let rt = pack_rows(i0, i1, i2, i3, Lt + h(1.0));
    let rs = pack_rows(j0, j1, j2, j3, Ls + h(1.0));
    if (dual) {
      // Mode 4. 2-bit field ← the split channel (idx1) or the line; 3-bit
      // field ← the other. Both drop the anchor's MSB: 31 and 47 bits.
      let r2 = select(rt, rs, idx1);
      let r3 = select(rs, rt, idx1);
      let c2 = r2.x | (r2.y << 8u) | (r2.z << 16u) | (r2.w << 24u);
      let f2 = (c2 & 1u) | ((c2 >> 2u) << 1u);
      let ia = r3.x | (r3.y << 12u);
      let ib = r3.z | (r3.w << 12u);
      let f3 = (ia & 3u) | ((ia >> 3u) << 2u) | (ib << 23u);
      // Rotated-space RGB: position ch carries the original alpha.
      let R0 = select(I0.x, I0.w, ch == 0u); let R1 = select(I1.x, I1.w, ch == 0u);
      let G0 = select(I0.y, I0.w, ch == 1u); let G1 = select(I1.y, I1.w, ch == 1u);
      let B0 = select(I0.z, I0.w, ch == 2u); let B1 = select(I1.z, I1.w, ch == 2u);
      let A0 = select(select(select(I0.w, I0.z, ch == 2u), I0.y, ch == 1u), I0.x, ch == 0u);
      let A1 = select(select(select(I1.w, I1.z, ch == 2u), I1.y, ch == 1u), I1.x, ch == 0u);
      w0 = 0x10u | (((ch + 1u) & 3u) << 5u) | (select(0u, 1u, idx1) << 7u) | (R0 << 8u) | (R1 << 13u) | (G0 << 18u) | (G1 << 23u) | (B0 << 28u);
      w1 = (B0 >> 4u) | (B1 << 1u) | (A0 << 6u) | (A1 << 12u) | ((f2 & 0x3FFFu) << 18u);
      w2 = (f2 >> 14u) | (f3 << 17u);
      w3 = (f3 >> 15u) | ((ib >> 9u) << 17u);
    } else {
      // Mode 6.
      let P0 = hu(select(q0.p, q1.p, ft));
      let P1 = hu(select(q1.p, q0.p, ft));
      let ilo = rt.x | (rt.y << 16u);
      w0 = 0x40u | (I0.x << 7u) | (I1.x << 14u) | (I0.y << 21u) | (I1.y << 28u);
      w1 = (I1.y >> 4u) | (I0.z << 3u) | (I1.z << 10u) | (I0.w << 17u) | (I1.w << 24u) | (P0 << 31u);
      w2 = P1 | ((ilo & 7u) << 1u) | (ilo & 0xFFFFFFF0u);
      w3 = rt.z | (rt.w << 16u);
    }
  }

  let o = bi * 4u;
  dst[o] = w0; dst[o + 1u] = w1; dst[o + 2u] = w2; dst[o + 3u] = w3;
}
