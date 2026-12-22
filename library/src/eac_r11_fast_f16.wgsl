// EAC R11 (unsigned) encoder — f16 variant (requires the shader-f16
// feature). The f32 fallback eac_r11.wgsl is the same text with `h` aliased
// to f32.
//
// Each invocation encodes one 4x4 block of the source's R channel into an
// 8-byte EAC R11 block. The mobile-side analogue of BC4: 4 bpp, one channel,
// 11-bit reconstruction.
//
// Block layout (big-endian bit order):
//   byte 0     : base codeword
//   byte 1     : multiplier (high nibble) | modifier table (low nibble)
//   bytes 2..7 : 16 × 3-bit modifier indices, pixel 0 in the TOP three
//                bits; pixels are COLUMN-major (pixel = x·4 + y)
// Decode, in 11-bit units: clamp(base·8 + 4 + modifier·M, 0, 2047) with
// M = multiplier·8, or 1 when the multiplier is 0; the sampler returns
// value/2047. Every table is symmetric about −½: its eight modifiers are
// −½ ± (p + ½) for the four positive entries p, so the palette is a centre
// C = base·8 + 4 − M/2 plus/minus four magnitudes (2p + 1)·M/2.
//
// Everything is EXACT 11-bit integer (or half-integer) arithmetic, so the
// f16 and f32 modules, the WebGL port and the CPU reference (eac_r11_ref.ts)
// agree byte for byte. Per-texel values, residuals (< 400) and sums of four
// residuals fit f16; only the squares are summed in f32.
//
//   • TARGETS: each texel's 8-bit value v maps to T = round(v·2047/255)
//     (0 → 0 and 255 → 2047 exactly), held relative to the block minimum.
//   • THREE PICKS per block from a table indexed by its 8-bit span s and its
//     shape. The span bucket is the exponent and top three mantissa bits of
//     s + 8: every span below 8, then eight buckets per octave, the last one
//     for spans of 248 and up. The shape is the mean distance from the
//     mid-range as a fraction of the half-span, in quarters: low for blocks
//     that sit near their middle, high for two-level ones.
//     A pick is a modifier table, a multiplier rule (round(half-span /
//     largest magnitude) — the table just covers the block — or that ± 1, or
//     multiplier 0, whose 1/8 steps suit spans of a few levels), and a phase:
//     where the centre starts, −4.5..6 half-multipliers off the mid-range.
//     The base step below only finds the nearest local optimum, so where it
//     starts matters as much as which table it uses.
//   • SCORE: per texel, the magnitude whose threshold interval holds its
//     distance from the centre (thresholds are midpoints of neighbouring
//     magnitudes). The pass sums the squared residuals E and the SIGNED
//     residuals S. The decoder's clamp to [0, 2047] is ignored here
//     (≤ 0.01 dB).
//   • BASE: S / 16 is the mean residual, so stepping the base by
//     round(S / 128) zeroes it, and with the texels' magnitudes unchanged
//     that leaves an error of E − 16·step·S + 1024·step². The pick with the
//     lowest predicted error wins, at its stepped base. (An over-reaching
//     palette stays over-reaching on both sides after the step, so masks
//     keep true black and white.)
//   • INDICES: the same thresholds against the final palette, but with the
//     outermost magnitude clamped to [0, 2047] on the texel's side, so an
//     over-reaching palette matches texels at 0 and 255 exactly.
//
// The table was fitted offline per cell (best three picks on this kernel's
// own policy) on roughness / AO / displacement / mask / normal textures,
// every texture weighted alike, plus synthetic ramps, noise, outliers and
// mask edges and a small weight on the neighbouring cells; without those last
// two it was worse on textures it had not seen.
//
// Against the previous kernel (two picks, no phase, 41 × 4 cells with other
// bucket edges), PSNR over 16 textures: mean +0.41 dB, none worse. Fitted
// on one family of textures and tested on others it still gains 0.27 dB.
//   rock-roughness-1k     46.00 → 46.33     packed-1024 (R)    47.90 → 48.33
//   rock-ao-1k            48.68 → 48.98     rock-normal-1k (R) 46.00 → 46.30
//   rock-displacement-1k  55.74 → 56.08     color (R)          40.12 → 40.96
//   wood-roughness-1k     47.89 → 48.23     wood-roughness-4k  50.25 → 50.54
//   wood-displacement-1k  51.35 → 51.95     rock-displ.-4k     64.80 → 65.60
// Compiler estimates of the static cost: ×1.0–1.2 on Mali-G78 / G720,
// Adreno and RDNA3, ×1.3 on Mali-G76; a pick is a quarter to a third of the
// kernel. A fourth pick would be worth another 0.2 dB, two picks 0.35 dB
// less.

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

// 2p + 1 for the four positive modifiers p of each table, one per byte,
// smallest first.
const Q = array<u32, 16>(
  0x1d110b05u, 0x19130d05u, 0x190f0903u, 0x190b0703u, 0x170f0b05u, 0x15110d05u, 0x150f0d07u, 0x150f0905u,
  0x130f0b03u, 0x130f0903u, 0x130f0703u, 0x130d0903u, 0x130d0705u, 0x13050301u, 0x110f0b07u, 0x110d0905u);

// (Span, shape) → three picks of 9 bits, low first: table in bits 0..3, rule
// in bits 4..5 (0..2 = covering multiplier − 1, + 0, + 1; 3 = multiplier 0),
// phase code k in bits 6..8 (the centre starts (3k − 9) / 2 half-multipliers
// off the mid-range). Index = span bucket · 4 + shape bucket.
const LUT = array<u32, 164>(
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
fn magnitudes(tab: u32) -> h4 {
  return h4((vec4<u32>(Q[tab]) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u));
}

// Signed residuals of four texels: how far beyond their magnitude they are,
// along the axis.
fn residuals(t: h4, c: h, m: h4, th: h3) -> h4 {
  let d = t - c;
  let a = abs(d);
  var s = select(h4(m.x), h4(m.y), a > h4(th.x));
  s = select(s, h4(m.z), a > h4(th.y));
  s = select(s, h4(m.w), a > h4(th.z));
  let r = a - s;
  return select(-r, r, d >= h4(0.0));
}

// Targets relative to the block minimum, that minimum, and the span.
struct Block { t0: h4, t1: h4, t2: h4, t3: h4, low: f32, span: f32 };

// One scored pick: predicted error, table, multiplier and stepped base.
struct Pick { err: f32, tab: u32, mul: f32, base: f32 };
fn try_pick(b: Block, c: u32) -> Pick {
  let tab = c & 15u;
  let rule = (c >> 4u) & 3u;
  let q = magnitudes(tab);
  // round(span / 8q) with the ties (which are up) nudged off the boundary:
  // no input is within 0.002 of one otherwise.
  let cover = max(floor(b.span / (8.0 * f32(q.w)) + 0.501), 1.0);
  let fine = rule == 3u;
  let mul = select(clamp(cover + f32(rule) - 1.0, 1.0, 15.0), 0.0, fine);
  let half_m = select(4.0 * mul, 0.5, fine);
  let start = 2.0 * b.low + b.span + half_m * (3.0 * f32((c >> 6u) & 7u) - 7.0);
  let base = clamp(floor(start * 0.0625), 0.0, 255.0);
  let cen = h(8.0 * base + 4.0 - half_m - b.low);
  let m = q * h(half_m);
  let th = (m.xyz + m.yzw) * h(0.5);
  let r0 = residuals(b.t0, cen, m, th);
  let r1 = residuals(b.t1, cen, m, th);
  let r2 = residuals(b.t2, cen, m, th);
  let r3 = residuals(b.t3, cen, m, th);
  let e0 = vec4<f32>(r0);
  let e1 = vec4<f32>(r1);
  let e2 = vec4<f32>(r2);
  let e3 = vec4<f32>(r3);
  let e = (dot(e0, e0) + dot(e1, e1)) + (dot(e2, e2) + dot(e3, e3));
  let s4 = vec4<f32>((r0 + r1) + (r2 + r3));
  let s = (s4.x + s4.y) + (s4.z + s4.w);
  // Base step that zeroes the mean residual, and the error it predicts.
  let stepped = clamp(base + floor((s + 64.0) * 0.0078125), 0.0, 255.0);
  let db = stepped - base;
  return Pick(e - 16.0 * db * s + 1024.0 * db * db, tab, mul, stepped);
}
fn better(p: Pick, q: Pick) -> Pick {
  let c = q.err < p.err;
  return Pick(select(p.err, q.err, c), select(p.tab, q.tab, c), select(p.mul, q.mul, c), select(p.base, q.base, c));
}

// Wire indices of one quad, as two pairs of vertical neighbours (upper · 8 +
// lower): the left column, then the right one. Negative side: 0..3, positive
// side: 4..7, counting outwards. up / down = the outermost threshold per side.
fn indices(t: h4, c: h, th: h2, up: h, down: h) -> h2 {
  let d = t - c;
  let a = abs(d);
  let pos = d >= h4(0.0);
  var i = select(h4(0.0), h4(1.0), a > h4(th.x));
  i = select(i, h4(2.0), a > h4(th.y));
  i = select(i, h4(3.0), a > select(h4(down), h4(up), pos)) + select(h4(0.0), h4(4.0), pos);
  return i.wz * h(8.0) + i.xy;
}

// Edge blocks: one quad's R from four clamped texel loads, in gather order.
fn load_quad(p: vec2<i32>, mx: vec2<i32>) -> vec4<f32> {
  return vec4<f32>(textureLoad(src_tex, min(p + vec2<i32>(0, 1), mx), 0).r,
                   textureLoad(src_tex, min(p + vec2<i32>(1, 1), mx), 0).r,
                   textureLoad(src_tex, min(p + vec2<i32>(1, 0), mx), 0).r,
                   textureLoad(src_tex, min(p, mx), 0).r);
}

@compute @workgroup_size(8, 8, 1)
fn encode(@builtin(global_invocation_id) gid_raw: vec3<u32>) {
  // Row-band encodes dispatch a slice of the block grid starting at row y0.
  let gid = vec3<u32>(gid_raw.x, gid_raw.y + params.y0, gid_raw.z);
  if (gid.x >= params.blocks_x || gid.y >= params.blocks_y) { return; }
  let bi = gid.y * params.blocks_x + gid.x;
  let org = vec2<i32>(i32(gid.x) * 4, i32(gid.y) * 4);

  // R as four 2×2 quads (0 = top left, 1 = top right, 2 = bottom left, 3 =
  // bottom right), components in gather order: x = (0,1), y = (1,1),
  // z = (1,0), w = (0,0). Interior blocks gather between each quad's texel
  // centres, normalised by the PHYSICAL (padded) texture size; blocks
  // straddling the source edge clamp instead.
  var v0: vec4<f32>; var v1: vec4<f32>; var v2: vec4<f32>; var v3: vec4<f32>;
  if (u32(org.x) + 4u <= params.width && u32(org.y) + 4u <= params.height) {
    let uv = (vec2<f32>(org) + 1.0) / vec2<f32>(textureDimensions(src_tex));
    v0 = textureGather(0, src_tex, smp, uv);
    v1 = textureGather(0, src_tex, smp, uv, vec2<i32>(2, 0));
    v2 = textureGather(0, src_tex, smp, uv, vec2<i32>(0, 2));
    v3 = textureGather(0, src_tex, smp, uv, vec2<i32>(2, 2));
  } else {
    let last = vec2<i32>(i32(params.width) - 1, i32(params.height) - 1);
    v0 = load_quad(org, last);
    v1 = load_quad(org + vec2<i32>(2, 0), last);
    v2 = load_quad(org + vec2<i32>(0, 2), last);
    v3 = load_quad(org + vec2<i32>(2, 2), last);
  }

  // round(v·2047/255) = floor(unorm·2047 + ½): the nearest a product gets to
  // a rounding boundary is 0.002, far above f32 error.
  let u0 = floor(v0 * 2047.0 + 0.5);
  let u1 = floor(v1 * 2047.0 + 0.5);
  let u2 = floor(v2 * 2047.0 + 0.5);
  let u3 = floor(v3 * 2047.0 + 0.5);
  let mn = min(min(u0, u1), min(u2, u3));
  let mx = max(max(u0, u1), max(u2, u3));
  let low = min(min(mn.x, mn.y), min(mn.z, mn.w));
  let span = max(max(mx.x, mx.y), max(mx.z, mx.w)) - low;
  let b = Block(h4(u0 - low), h4(u1 - low), h4(u2 - low), h4(u3 - low), low, span);

  // Shape: floor(4 · Σ|T − mid| / (8 · span + ½)). The quotient is never
  // within 1e-5 of an integer, so the division's rounding cannot matter.
  let half_span = h(span * 0.5);
  let f = vec4<f32>(abs(b.t0 - half_span) + abs(b.t1 - half_span)) + vec4<f32>(abs(b.t2 - half_span) + abs(b.t3 - half_span));
  let shape = fu(floor(8.0 * ((f.x + f.y) + (f.z + f.w)) / (16.0 * span + 1.0)));
  let bucket = (bitcast<u32>(floor(span * (255.0 / 2047.0) + 0.5) + 8.0) >> 20u) - 1040u;
  let lut = LUT[bucket * 4u + shape];
  let p = better(better(try_pick(b, lut & 511u), try_pick(b, (lut >> 9u) & 511u)), try_pick(b, lut >> 18u));

  // The index pass.
  let fine = p.mul == 0.0;
  let half_m = select(4.0 * p.mul, 0.5, fine);
  let centre = 8.0 * p.base + 4.0 - half_m;
  let m = magnitudes(p.tab) * h(half_m);
  let th = (m.xy + m.yz) * h(0.5);
  // Distances are integers unless the multiplier is 0, so a half-integer
  // threshold can be floored, which keeps it exact in f16.
  let outer = min(vec2<f32>(f32(m.w)), vec2<f32>(2047.0 - centre, centre));
  let raw = (f32(m.z) + outer) * 0.5;
  let end = select(floor(raw), raw, fine);
  let cen = h(centre - low);
  let i0 = indices(b.t0, cen, th, h(end.x), h(end.y));
  let i1 = indices(b.t1, cen, th, h(end.x), h(end.y));
  let i2 = indices(b.t2, cen, th, h(end.x), h(end.y));
  let i3 = indices(b.t3, cen, th, h(end.x), h(end.y));
  // Two columns are 24 bits, first pixel on top: exact in f32.
  let weights = vec4<f32>(262144.0, 64.0, 4096.0, 1.0);
  let left = u32(dot(vec4<f32>(h4(i0, i2)), weights));
  let right = u32(dot(vec4<f32>(h4(i1, i3)), weights));

  // Bytes 0..7 as two little-endian words.
  let head = fu(p.base) | (p.tab << 8u) | (fu(p.mul) << 12u);
  let lo = head | (left & 0xff0000u) | ((left & 0xff00u) << 16u);
  let hi = (left & 255u) | ((right >> 8u) & 0xff00u) | ((right << 8u) & 0xff0000u) | (right << 24u);
  dst[bi] = vec2<u32>(lo, hi);
}
