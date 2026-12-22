import { ASTC4x4Encoder } from '../ASTC4x4Encoder.js'
import { BC1Encoder } from '../BC1Encoder.js'
import { BC4Encoder } from '../BC4Encoder.js'
import { BC5Encoder } from '../BC5Encoder.js'
import { BC7Encoder } from '../BC7Encoder.js'
import { _internal as _eacInternal } from '../eac_r11_ref.js'
import { EACR11Encoder } from '../EACR11Encoder.js'
import { ETC2Encoder } from '../ETC2Encoder.js'
import { TextureFormat, WebGPUFeature } from '../TextureFormat.js'

// Meta-inspect an encoder class without instantiating it (instantiation
// needs a real GPUDevice and compiles the shader). These tests assert the
// format-selection layer can read everything it needs statically.
//
// `Object.create(prototype)` gives an object that inherits the class's
// getters and methods but skips the constructor. We cast to `any` so the
// test can invoke prototype methods without TypeScript tracking the
// (deliberately incomplete) instance shape.
//
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyProto = any

// The f16 and f32 modules are one text apart from the header comment and the
// `h` type aliases, which precede `struct Params`.
const moduleBody = (src: string): string => src.slice(src.indexOf('struct Params'))

describe('BC1Encoder metadata', () => {
  it('declares its required feature and formats', () => {
    expect(BC1Encoder.requiredFeature).toBe(WebGPUFeature.BC)
    expect(BC1Encoder.textureFormats).toEqual([TextureFormat.BC1, TextureFormat.BC1_SRGB])
  })

  it('loads its WGSL shader source (bc1.wgsl imported via ?raw)', () => {
    const view: AnyProto = Object.create(BC1Encoder.prototype)
    expect(view.label).toBe('bc1')
    expect(view.bytesPerBlock).toBe(8)
    expect(view.supportsSrgb).toBe(true)
    const src: string = view.wgslSource()
    expect(typeof src).toBe('string')
    expect(src).toContain('@compute')
    expect(src).toContain('@workgroup_size')
    // Sanity: the shader exposes the BC1-specific helpers by name.
    expect(src).toContain('fn trial')
    expect(src).toContain('fn enc565')
  })

  it('keeps the f16 and f32 modules textually identical below the header', () => {
    const view: AnyProto = Object.create(BC1Encoder.prototype)
    expect(moduleBody(view.wgslSourceFastF16())).toBe(moduleBody(view.wgslSource()))
  })

  it('expands 565 codes in float exactly like the integer decoder', () => {
    const view: AnyProto = Object.create(BC1Encoder.prototype)
    expect(view.wgslSource()).toContain(
      'floor(q * vec3<f32>(8.234375, 4.046875, 8.234375) + vec3<f32>(0.359375, 0.515625, 0.359375))',
    )
    for (let q = 0; q < 32; q++) expect(Math.floor(q * 8.234375 + 0.359375)).toBe((q * 527 + 23) >> 6)
    for (let q = 0; q < 64; q++) expect(Math.floor(q * 4.046875 + 0.515625)).toBe((q * 259 + 33) >> 6)
  })
})

describe('f16 fast shader variants', () => {
  it('every encoder ships an f16 fast module', () => {
    for (const cls of [BC1Encoder, BC4Encoder, BC5Encoder, BC7Encoder, ASTC4x4Encoder, ETC2Encoder, EACR11Encoder]) {
      const view: AnyProto = Object.create(cls.prototype)
      const src: string | null = view.wgslSourceFastF16()
      expect(typeof src).toBe('string')
      expect(src).toContain('enable f16')
      expect(src).toContain('@compute')
    }
  })

  it("ETC2's f16 and f32 modules are one text", () => {
    const view: AnyProto = Object.create(ETC2Encoder.prototype)
    const body = (src: string): string => src.slice(src.indexOf('struct Params'))
    expect(view.wgslSource()).toContain('alias h = f32;')
    expect(view.wgslSourceFastF16()).toContain('alias h = f16;')
    expect(body(view.wgslSource())).toBe(body(view.wgslSourceFastF16()))
  })
})

describe('opaque-source kernels', () => {
  it('ASTC ships one: three-channel gathers, no translucent class', () => {
    const view: AnyProto = Object.create(ASTC4x4Encoder.prototype)
    const src: string = view.wgslSourceOpaqueF16()
    expect(src).toContain('enable f16')
    expect(src).toContain('@binding(3) var smp: sampler;')
    expect(src).toContain('textureGather(2, src_tex')
    expect(src).not.toContain('textureGather(3, src_tex')
    // CEM 0 and CEM 8 layouts only (block mode | CEM << 13) — no CEM 12.
    expect(src).toContain('0x253u')
    expect(src).toContain('0x10242u')
    expect(src).toContain('0x10053u')
    expect(src).toContain('0x10442u')
    expect(src).not.toContain('0x18053u')
    expect(src).not.toContain('0x18442u')
  })

  it('the other encoders have none (the promise is ignored there)', () => {
    for (const cls of [BC1Encoder, BC4Encoder, BC5Encoder, BC7Encoder, ETC2Encoder, EACR11Encoder]) {
      const view: AnyProto = Object.create(cls.prototype)
      expect(view.wgslSourceOpaqueF16()).toBeNull()
    }
  })
})

describe('BC4Encoder', () => {
  it('declares its metadata', () => {
    expect(BC4Encoder.requiredFeature).toBe(WebGPUFeature.BC)
    expect(BC4Encoder.textureFormats).toEqual([TextureFormat.BC4])
    const view: AnyProto = Object.create(BC4Encoder.prototype)
    expect(view.label).toBe('bc4')
    expect(view.bytesPerBlock).toBe(8)
    expect(view.supportsSrgb).toBe(false)
    expect(view.srcTextureFormat).toBe('r8unorm')
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('bc4-r-unorm')
  })

  it('loads both WGSL modules, reading R through four gathers', () => {
    const view: AnyProto = Object.create(BC4Encoder.prototype)
    for (const src of [view.wgslSource(), view.wgslSourceFastF16()] as string[]) {
      expect(src).toContain('@compute')
      expect(src).toContain('@binding(3) var smp: sampler;')
      expect(src.match(/textureGather\(0, src_tex/g)?.length).toBe(4)
      expect(src).not.toContain('textureGather(1, src_tex')
      // 8-byte blocks: two u32 per block.
      expect(src).toContain('let o = bi * 2u;')
    }
  })

  it('shares its channel encoder with BC5, and one text between f16 and f32', () => {
    const bc4: AnyProto = Object.create(BC4Encoder.prototype)
    const bc5: AnyProto = Object.create(BC5Encoder.prototype)
    expect(moduleBody(bc4.wgslSourceFastF16())).toBe(moduleBody(bc4.wgslSource()))
    expect(moduleBody(bc5.wgslSourceFastF16())).toBe(moduleBody(bc5.wgslSource()))
    // From the index remap up to the entry point: a BC4 block must stay
    // byte-identical to the R half of a BC5 block.
    const core = (src: string): string => src.slice(src.indexOf('fn lvl_to_idx'), src.indexOf('@compute'))
    expect(core(bc4.wgslSource())).toContain('fn encode_channel')
    expect(core(bc4.wgslSource())).toBe(core(bc5.wgslSource()))
  })
})

describe('EACR11Encoder', () => {
  it('declares its metadata', () => {
    expect(EACR11Encoder.requiredFeature).toBe(WebGPUFeature.ETC2)
    expect(EACR11Encoder.textureFormats).toEqual([TextureFormat.EAC_R11])
    const view: AnyProto = Object.create(EACR11Encoder.prototype)
    expect(view.label).toBe('eac-r11')
    expect(view.bytesPerBlock).toBe(8)
    expect(view.supportsSrgb).toBe(false)
    expect(view.srcTextureFormat).toBe('r8unorm')
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('eac-r11unorm')
  })

  it('both WGSL modules carry the same candidate table as the CPU reference', () => {
    const view: AnyProto = Object.create(EACR11Encoder.prototype)
    const want = _eacInternal.CANDIDATES.map(c => `0x${c.toString(16).padStart(5, '0')}u`)
    for (const src of [view.wgslSource(), view.wgslSourceFastF16()] as string[]) {
      expect(src).toContain('@compute')
      const lut = src.slice(src.indexOf('const LUT = array<u32, 164>('))
      expect(lut.slice(0, lut.indexOf(');')).match(/0x[0-9a-f]{5}u/g)).toEqual(want)
    }
  })

  it('the f16 and f32 modules are one text, with the squares summed in f32', () => {
    const view: AnyProto = Object.create(EACR11Encoder.prototype)
    const body = (src: string): string => src.slice(src.indexOf('struct Params'))
    expect(view.wgslSource()).toContain('alias h = f32;')
    expect(view.wgslSourceFastF16()).toContain('alias h = f16;')
    expect(body(view.wgslSource())).toBe(body(view.wgslSourceFastF16()))
    expect(view.wgslSourceFastF16()).toContain('let e0 = vec4<f32>(r0);')
  })
})

describe('BC5Encoder', () => {
  it('declares its metadata', () => {
    expect(BC5Encoder.requiredFeature).toBe(WebGPUFeature.BC)
    expect(BC5Encoder.textureFormats).toEqual([TextureFormat.BC5])
    const view: AnyProto = Object.create(BC5Encoder.prototype)
    expect(view.label).toBe('bc5')
    expect(view.bytesPerBlock).toBe(16)
    expect(view.supportsSrgb).toBe(false)
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('bc5-rg-unorm')
  })

  it('loads its WGSL shader source (bc5.wgsl imported via ?raw)', () => {
    const view: AnyProto = Object.create(BC5Encoder.prototype)
    const src: string = view.wgslSource()
    expect(typeof src).toBe('string')
    expect(src).toContain('@compute')
    expect(src).toContain('@workgroup_size')
    // Sanity: the shader mentions the BC5-specific concepts.
    expect(src).toContain('BC4')
    expect(src).toMatch(/6-interp/i)
  })
})

describe('BC7Encoder', () => {
  it('declares its metadata', () => {
    expect(BC7Encoder.requiredFeature).toBe(WebGPUFeature.BC)
    expect(BC7Encoder.textureFormats).toEqual([TextureFormat.BC7, TextureFormat.BC7_SRGB])
    const view: AnyProto = Object.create(BC7Encoder.prototype)
    expect(view.label).toBe('bc7')
    expect(view.bytesPerBlock).toBe(16)
    expect(view.supportsSrgb).toBe(true)
    expect(view.gpuTextureFormat({ colorSpace: 'srgb' })).toBe('bc7-rgba-unorm-srgb')
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('bc7-rgba-unorm')
  })

  it('loads its WGSL shader source (bc7.wgsl imported via ?raw)', () => {
    const view: AnyProto = Object.create(BC7Encoder.prototype)
    const src: string = view.wgslSource()
    expect(typeof src).toBe('string')
    expect(src).toContain('@compute')
    expect(src).toContain('@workgroup_size')
    // Sanity: the shader exposes the BC7-specific helpers by name.
    expect(src).toContain('fn refit')
    expect(src).toMatch(/Mode 6/i)
    expect(src).toMatch(/Mode 4/i)
  })

  it('keeps the f16 and f32 modules textually identical below the header', () => {
    const view: AnyProto = Object.create(BC7Encoder.prototype)
    expect(moduleBody(view.wgslSourceFastF16())).toBe(moduleBody(view.wgslSource()))
  })
})

describe('ETC2Encoder', () => {
  it('declares its metadata', () => {
    expect(ETC2Encoder.requiredFeature).toBe(WebGPUFeature.ETC2)
    expect(ETC2Encoder.textureFormats).toEqual([TextureFormat.ETC2_RGB8, TextureFormat.ETC2_RGB8_SRGB])
    const view: AnyProto = Object.create(ETC2Encoder.prototype)
    expect(view.label).toBe('etc2')
    expect(view.bytesPerBlock).toBe(8)
    expect(view.supportsSrgb).toBe(true)
    expect(view.gpuTextureFormat({ colorSpace: 'srgb' })).toBe('etc2-rgb8unorm-srgb')
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('etc2-rgb8unorm')
  })

  it('loads its WGSL shader source (etc2.wgsl imported via ?raw)', () => {
    const view: AnyProto = Object.create(ETC2Encoder.prototype)
    const src: string = view.wgslSource()
    expect(typeof src).toBe('string')
    expect(src).toContain('@compute')
    expect(src).toContain('@workgroup_size')
    // Sanity: the shader exposes the ETC2-specific helpers by name.
    expect(src).toContain('fn fit_gray')
    expect(src).toContain('fn tables')
    expect(src).toMatch(/planar/i)
  })
})

describe('ASTC4x4Encoder', () => {
  it('declares its metadata', () => {
    expect(ASTC4x4Encoder.requiredFeature).toBe(WebGPUFeature.ASTC)
    expect(ASTC4x4Encoder.textureFormats).toEqual([TextureFormat.ASTC_4x4, TextureFormat.ASTC_4x4_SRGB])
    const view: AnyProto = Object.create(ASTC4x4Encoder.prototype)
    expect(view.label).toBe('astc4x4')
    expect(view.bytesPerBlock).toBe(16)
    expect(view.supportsSrgb).toBe(true)
    expect(view.gpuTextureFormat({ colorSpace: 'srgb' })).toBe('astc-4x4-unorm-srgb')
    expect(view.gpuTextureFormat({ colorSpace: 'linear' })).toBe('astc-4x4-unorm')
  })

  it('loads its WGSL shader source (astc4x4.wgsl imported via ?raw)', () => {
    const view: AnyProto = Object.create(ASTC4x4Encoder.prototype)
    const src: string = view.wgslSource()
    expect(typeof src).toBe('string')
    expect(src).toContain('@compute')
    expect(src).toContain('@workgroup_size')
    // Sanity: the shader exposes the ASTC-specific helpers by name.
    expect(src).toContain('fn quant(')
    expect(src).toContain('fn quint_enc(')
    // Every layout is packed by the shader (block mode | CEM << 13).
    for (const head of ['0x253u', '0x10242u', '0x10053u', '0x10442u', '0x18053u', '0x18442u'])
      expect(src).toContain(head)
  })

  it('keeps the f16 and f32 modules textually identical below the header', () => {
    const view: AnyProto = Object.create(ASTC4x4Encoder.prototype)
    expect(moduleBody(view.wgslSourceFastF16())).toBe(moduleBody(view.wgslSource()))
  })
})
