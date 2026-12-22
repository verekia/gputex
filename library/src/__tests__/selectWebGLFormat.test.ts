import { describe, expect, it, spyOn } from 'bun:test'

import { TextureFormat } from '../TextureFormat.js'
import { ASTC4x4WebGLEncoder } from '../webgl/ASTC4x4WebGLEncoder.js'
import { BC1WebGLEncoder } from '../webgl/BC1WebGLEncoder.js'
import { BC4WebGLEncoder } from '../webgl/BC4WebGLEncoder.js'
import { BC5WebGLEncoder } from '../webgl/BC5WebGLEncoder.js'
import { BC7WebGLEncoder } from '../webgl/BC7WebGLEncoder.js'
import { EACR11WebGLEncoder } from '../webgl/EACR11WebGLEncoder.js'
import { ETC2WebGLEncoder } from '../webgl/ETC2WebGLEncoder.js'
import { selectWebGLFormat } from '../webgl/selectWebGLFormat.js'

import type { WebGLCapabilities } from '../webgl/webglCapabilities.js'

function caps(partial: Partial<WebGLCapabilities>): WebGLCapabilities {
  return { bptc: false, rgtc: false, s3tc: false, s3tcSrgb: false, astc: false, etc: false, ...partial }
}

describe('selectWebGLFormat: BPTC (BC7) path', () => {
  it('returns BC7_SRGB for color (sRGB default)', () => {
    const sel = selectWebGLFormat(caps({ bptc: true }), 'color')
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7WebGLEncoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns BC7 (linear) when colorSpace=linear', () => {
    const sel = selectWebGLFormat(caps({ bptc: true }), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.BC7)
  })

  it('returns BC7_SRGB for colorWithAlpha', () => {
    const sel = selectWebGLFormat(caps({ bptc: true }), 'colorWithAlpha')
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7WebGLEncoder)
  })

  it('prefers BC7 over ASTC when both are present', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, astc: true }), 'color')
    expect(sel.encoderClass).toBe(BC7WebGLEncoder)
  })
})

describe('selectWebGLFormat: normal hint', () => {
  it('returns BC5 when RGTC is present', () => {
    const sel = selectWebGLFormat(caps({ rgtc: true }), 'normal', { colorSpace: 'srgb' })
    expect(sel.format).toBe(TextureFormat.BC5)
    expect(sel.encoderClass).toBe(BC5WebGLEncoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('prefers BC5 over ASTC for normals when both present', () => {
    const sel = selectWebGLFormat(caps({ rgtc: true, astc: true }), 'normal')
    expect(sel.encoderClass).toBe(BC5WebGLEncoder)
  })

  it('falls back to linear ASTC with astcNormalRemap=true when only ASTC is present', () => {
    const sel = selectWebGLFormat(caps({ astc: true }), 'normal')
    expect(sel.format).toBe(TextureFormat.ASTC_4x4)
    expect(sel.encoderClass).toBe(ASTC4x4WebGLEncoder)
    expect(sel.astcNormalRemap).toBe(true)
  })

  it('returns no format for normals when only s3tc is present (BC1 is unsuitable)', () => {
    const sel = selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true }), 'normal')
    expect(sel.format).toBe(null)
    expect(sel.encoderClass).toBe(null)
  })
})

describe('selectWebGLFormat: ASTC path', () => {
  it('returns ASTC_4x4_SRGB for color', () => {
    const sel = selectWebGLFormat(caps({ astc: true }), 'color')
    expect(sel.format).toBe(TextureFormat.ASTC_4x4_SRGB)
    expect(sel.encoderClass).toBe(ASTC4x4WebGLEncoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns ASTC_4x4 (linear) when colorSpace=linear', () => {
    const sel = selectWebGLFormat(caps({ astc: true }), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.ASTC_4x4)
  })
})

describe('selectWebGLFormat: BC1 last-resort (s3tc)', () => {
  it('returns BC1_SRGB for opaque color when sRGB s3tc is present', () => {
    const sel = selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true }), 'color')
    expect(sel.format).toBe(TextureFormat.BC1_SRGB)
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('returns BC1 (linear) for opaque color when only linear s3tc is present', () => {
    const sel = selectWebGLFormat(caps({ s3tc: true }), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.BC1)
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('does NOT use BC1 for sRGB color when the sRGB s3tc extension is missing', () => {
    // DXT1 sRGB needs WEBGL_compressed_texture_s3tc_srgb specifically.
    const sel = selectWebGLFormat(caps({ s3tc: true }), 'color', { colorSpace: 'srgb' })
    expect(sel.format).toBe(null)
  })

  it('does NOT use BC1 for colorWithAlpha (DXT1 has only 1-bit alpha)', () => {
    const sel = selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true }), 'colorWithAlpha')
    expect(sel.format).toBe(null)
    expect(sel.encoderClass).toBe(null)
  })
})

describe('selectWebGLFormat: preferredFormat bc1', () => {
  it('picks BC1 over BC7 when s3tc is present alongside bptc', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true, s3tcSrgb: true }), 'color', {
      preferredFormat: 'bc1',
    })
    expect(sel.format).toBe(TextureFormat.BC1_SRGB)
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('picks linear BC1 when colorSpace=linear', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true }), 'color', {
      colorSpace: 'linear',
      preferredFormat: 'bc1',
    })
    expect(sel.format).toBe(TextureFormat.BC1)
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('falls back to BC7 when the sRGB s3tc extension is missing', () => {
    // sRGB BC1 needs WEBGL_compressed_texture_s3tc_srgb specifically; plain
    // s3tc isn't enough, so the preference falls through to bptc.
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true }), 'color', { preferredFormat: 'bc1' })
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7WebGLEncoder)
  })

  it('falls back to ASTC on astc-only contexts', () => {
    const sel = selectWebGLFormat(caps({ astc: true }), 'color', { preferredFormat: 'bc1' })
    expect(sel.format).toBe(TextureFormat.ASTC_4x4_SRGB)
    expect(sel.encoderClass).toBe(ASTC4x4WebGLEncoder)
  })

  it('ignores the preference (with a warning) for colorWithAlpha', () => {
    const warn = spyOn(console, 'warn').mockImplementation(() => {})
    try {
      const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true, s3tcSrgb: true }), 'colorWithAlpha', {
        preferredFormat: 'bc1',
      })
      expect(sel.format).toBe(TextureFormat.BC7_SRGB)
      expect(sel.encoderClass).toBe(BC7WebGLEncoder)
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      warn.mockRestore()
    }
  })
})

describe('selectWebGLFormat: quality low', () => {
  it('picks BC1 over BC7 for opaque color when s3tc is present', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true, s3tcSrgb: true }), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.BC1_SRGB)
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('keeps BC7 when the matching s3tc extension is missing and there is no ETC', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true }), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
  })

  it('picks ETC2 RGB8 on ETC-class devices (no s3tc)', () => {
    const sel = selectWebGLFormat(caps({ astc: true, etc: true }), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8_SRGB)
    expect(sel.encoderClass).toBe(ETC2WebGLEncoder)
    const lin = selectWebGLFormat(caps({ astc: true, etc: true }), 'color', { quality: 'low', colorSpace: 'linear' })
    expect(lin.format).toBe(TextureFormat.ETC2_RGB8)
  })

  it('prefers BC1 over ETC2 when both are present', () => {
    const sel = selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true, etc: true }), 'color', { quality: 'low' })
    expect(sel.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('keeps ASTC for colorWithAlpha on ETC-class devices', () => {
    const sel = selectWebGLFormat(caps({ astc: true, etc: true }), 'colorWithAlpha', { quality: 'low' })
    expect(sel.encoderClass).toBe(ASTC4x4WebGLEncoder)
  })

  it('keeps the high-quality selection for colorWithAlpha', () => {
    const sel = selectWebGLFormat(caps({ bptc: true, s3tc: true, s3tcSrgb: true }), 'colorWithAlpha', {
      quality: 'low',
    })
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7WebGLEncoder)
  })

  it('keeps BC5 for normal maps', () => {
    const sel = selectWebGLFormat(caps({ rgtc: true, s3tc: true, s3tcSrgb: true }), 'normal', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.BC5)
    expect(sel.encoderClass).toBe(BC5WebGLEncoder)
  })
})

describe('selectWebGLFormat: ETC2 last resort', () => {
  it('uses ETC2 RGB8 for opaque colour when only ETC is present', () => {
    const sel = selectWebGLFormat(caps({ etc: true }), 'color')
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8_SRGB)
    expect(sel.encoderClass).toBe(ETC2WebGLEncoder)
  })

  it('ranks BPTC, ASTC and BC1 ahead of ETC2', () => {
    expect(selectWebGLFormat(caps({ bptc: true, etc: true }), 'color').encoderClass).toBe(BC7WebGLEncoder)
    expect(selectWebGLFormat(caps({ astc: true, etc: true }), 'color').encoderClass).toBe(ASTC4x4WebGLEncoder)
    expect(selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true, etc: true }), 'color').encoderClass).toBe(
      BC1WebGLEncoder,
    )
  })

  it('never uses ETC2 for alpha or normals', () => {
    expect(selectWebGLFormat(caps({ etc: true }), 'colorWithAlpha').format).toBe(null)
    expect(selectWebGLFormat(caps({ etc: true }), 'normal').format).toBe(null)
  })
})

describe('selectWebGLFormat: singleChannel hint', () => {
  it('returns BC4 when RGTC is present, whatever the colorSpace', () => {
    for (const colorSpace of ['srgb', 'linear'] as const) {
      const sel = selectWebGLFormat(caps({ rgtc: true, bptc: true }), 'singleChannel', { colorSpace })
      expect(sel.format).toBe(TextureFormat.BC4)
      expect(sel.encoderClass).toBe(BC4WebGLEncoder)
      expect(sel.astcNormalRemap).toBe(false)
    }
  })

  it('returns EAC R11 on ETC-class devices, ahead of ASTC', () => {
    const sel = selectWebGLFormat(caps({ etc: true, astc: true }), 'singleChannel')
    expect(sel.format).toBe(TextureFormat.EAC_R11)
    expect(sel.encoderClass).toBe(EACR11WebGLEncoder)
  })

  it('prefers BC4 over EAC R11 when both are present', () => {
    const sel = selectWebGLFormat(caps({ rgtc: true, etc: true }), 'singleChannel')
    expect(sel.format).toBe(TextureFormat.BC4)
  })

  it('falls back to the LINEAR colour formats without rgtc or etc', () => {
    expect(selectWebGLFormat(caps({ bptc: true }), 'singleChannel').format).toBe(TextureFormat.BC7)
    expect(selectWebGLFormat(caps({ astc: true }), 'singleChannel').format).toBe(TextureFormat.ASTC_4x4)
    const bc1 = selectWebGLFormat(caps({ s3tc: true, s3tcSrgb: true }), 'singleChannel')
    expect(bc1.format).toBe(TextureFormat.BC1)
    expect(bc1.encoderClass).toBe(BC1WebGLEncoder)
  })

  it('returns no format when nothing is supported', () => {
    expect(selectWebGLFormat(caps({}), 'singleChannel').format).toBeNull()
  })
})

describe('selectWebGLFormat: no compressed path', () => {
  it('returns null format + null encoder when nothing is supported', () => {
    const sel = selectWebGLFormat(caps({}), 'color')
    expect(sel.format).toBe(null)
    expect(sel.encoderClass).toBe(null)
    expect(sel.astcNormalRemap).toBe(false)
  })
})
