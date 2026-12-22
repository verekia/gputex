import { describe, expect, it, spyOn } from 'bun:test'

import { ASTC4x4Encoder } from '../ASTC4x4Encoder.js'
import { BC1Encoder } from '../BC1Encoder.js'
import { BC4Encoder } from '../BC4Encoder.js'
import { BC5Encoder } from '../BC5Encoder.js'
import { BC7Encoder } from '../BC7Encoder.js'
import { EACR11Encoder } from '../EACR11Encoder.js'
import { ETC2Encoder } from '../ETC2Encoder.js'
import { selectFormat } from '../selectFormat.js'
import { TextureFormat, WebGPUFeature } from '../TextureFormat.js'

// Build a minimal FeatureProvider stub. `detectCapabilities` only touches
// `features.has(name)`, matching the structural type.
function stubAdapter(features: readonly GPUFeatureName[]) {
  const set = new Set(features)
  return { features: { has: (name: string) => set.has(name as GPUFeatureName) } }
}

describe('selectFormat: BC path', () => {
  it('returns BC7_SRGB + BC7Encoder for color hint (sRGB default)', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'color')
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns BC7 (linear) when colorSpace=linear is requested', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.BC7)
    expect(sel.encoderClass).toBe(BC7Encoder)
  })

  it('returns BC7_SRGB for colorWithAlpha — same path as color', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'colorWithAlpha')
    expect(sel.format).toBe(TextureFormat.BC7_SRGB)
    expect(sel.encoderClass).toBe(BC7Encoder)
  })

  it('returns BC5 for normal hint regardless of colorSpace option', () => {
    // BC5 has no sRGB variant; the `colorSpace` option is ignored for normals.
    const withSrgb = selectFormat(stubAdapter([WebGPUFeature.BC]), 'normal', { colorSpace: 'srgb' })
    const withoutSrgb = selectFormat(stubAdapter([WebGPUFeature.BC]), 'normal', { colorSpace: 'linear' })
    expect(withSrgb.format).toBe(TextureFormat.BC5)
    expect(withSrgb.encoderClass).toBe(BC5Encoder)
    expect(withoutSrgb.format).toBe(TextureFormat.BC5)
    expect(withSrgb.astcNormalRemap).toBe(false)
  })
})

describe('selectFormat: ASTC path', () => {
  it('returns ASTC_4x4_SRGB + ASTC4x4Encoder for color hint', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'color')
    expect(sel.format).toBe(TextureFormat.ASTC_4x4_SRGB)
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns ASTC_4x4 (linear) when colorSpace=linear', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.ASTC_4x4)
  })

  it('returns linear ASTC_4x4 with astcNormalRemap=true for normal hint', () => {
    // ASTC has no 2-channel mode; normal maps are stored as plain RGB. Never
    // sRGB, although that is the default colour space: the sampler would
    // gamma-decode the vectors.
    const srgb = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'normal', { colorSpace: 'srgb' })
    expect(srgb.format).toBe(TextureFormat.ASTC_4x4)
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'normal')
    expect(sel.format).toBe(TextureFormat.ASTC_4x4)
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
    expect(sel.astcNormalRemap).toBe(true)
  })
})

describe('selectFormat: preferredFormat bc1', () => {
  it('returns BC1_SRGB + BC1Encoder for color hint on a BC adapter', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'color', { preferredFormat: 'bc1' })
    expect(sel.format).toBe(TextureFormat.BC1_SRGB)
    expect(sel.encoderClass).toBe(BC1Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns BC1 (linear) when colorSpace=linear', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'color', {
      colorSpace: 'linear',
      preferredFormat: 'bc1',
    })
    expect(sel.format).toBe(TextureFormat.BC1)
    expect(sel.encoderClass).toBe(BC1Encoder)
  })

  it('falls back to ASTC when the adapter lacks BC', () => {
    // The preference is a wish, not a demand — ASTC-only (mobile) devices
    // proceed through the normal selection.
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'color', { preferredFormat: 'bc1' })
    expect(sel.format).toBe(TextureFormat.ASTC_4x4_SRGB)
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
  })

  it('ignores the preference (with a warning) for colorWithAlpha', () => {
    // BC1 has only 1-bit punch-through alpha; silently dropping the alpha
    // channel would be a footgun, so the preference is ignored.
    const warn = spyOn(console, 'warn').mockImplementation(() => {})
    try {
      const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'colorWithAlpha', { preferredFormat: 'bc1' })
      expect(sel.format).toBe(TextureFormat.BC7_SRGB)
      expect(sel.encoderClass).toBe(BC7Encoder)
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      warn.mockRestore()
    }
  })

  it('ignores the preference (with a warning) for normal maps', () => {
    const warn = spyOn(console, 'warn').mockImplementation(() => {})
    try {
      const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'normal', { preferredFormat: 'bc1' })
      expect(sel.format).toBe(TextureFormat.BC5)
      expect(sel.encoderClass).toBe(BC5Encoder)
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      warn.mockRestore()
    }
  })

  it('still returns null when no compressed format is supported', () => {
    const sel = selectFormat(stubAdapter([]), 'color', { preferredFormat: 'bc1' })
    expect(sel.format).toBe(null)
    expect(sel.encoderClass).toBe(null)
  })
})

describe('selectFormat: BC takes precedence over ASTC', () => {
  it('picks BC when both features are reported', () => {
    // Unusual but possible on a driver that exposes both. BC is what
    // our desktop path wants; ASTC stays reserved for mobile.
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC, WebGPUFeature.ASTC]), 'color')
    expect(sel.encoderClass).toBe(BC7Encoder)
  })
})

describe('selectFormat: ETC2 last resort', () => {
  it('returns ETC2_RGB8_SRGB for color on an ETC2-only adapter', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ETC2]), 'color')
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8_SRGB)
    expect(sel.encoderClass).toBe(ETC2Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('returns ETC2_RGB8 (linear) when colorSpace=linear', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ETC2]), 'color', { colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8)
  })

  it('is NOT used for colorWithAlpha or normal (RGB8 carries neither)', () => {
    for (const hint of ['colorWithAlpha', 'normal'] as const) {
      const sel = selectFormat(stubAdapter([WebGPUFeature.ETC2]), hint)
      expect(sel.format).toBe(null)
      expect(sel.encoderClass).toBe(null)
    }
  })

  it('loses to ASTC when both are present (at default quality)', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC, WebGPUFeature.ETC2]), 'color')
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
  })
})

describe('selectFormat: quality low', () => {
  it('returns BC1_SRGB for color on a BC adapter', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.BC1_SRGB)
    expect(sel.encoderClass).toBe(BC1Encoder)
  })

  it('prefers BC1 over ETC2 when the adapter has both (desktop-class)', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC, WebGPUFeature.ETC2]), 'color', { quality: 'low' })
    expect(sel.encoderClass).toBe(BC1Encoder)
  })

  it('returns ETC2_RGB8_SRGB for color on a BC-less adapter, beating ASTC', () => {
    // The point of 'low' on mobile: 4-bpp ETC2 over 8-bpp ASTC.
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC, WebGPUFeature.ETC2]), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8_SRGB)
    expect(sel.encoderClass).toBe(ETC2Encoder)
  })

  it('returns linear ETC2_RGB8 when colorSpace=linear', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ETC2]), 'color', { quality: 'low', colorSpace: 'linear' })
    expect(sel.format).toBe(TextureFormat.ETC2_RGB8)
  })

  it('keeps the high-quality selection for colorWithAlpha (no warning — documented)', () => {
    const warn = spyOn(console, 'warn').mockImplementation(() => {})
    try {
      const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'colorWithAlpha', { quality: 'low' })
      expect(sel.format).toBe(TextureFormat.BC7_SRGB)
      expect(sel.encoderClass).toBe(BC7Encoder)
      expect(warn).not.toHaveBeenCalled()
    } finally {
      warn.mockRestore()
    }
  })

  it('keeps BC5 for normal maps', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'normal', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.BC5)
    expect(sel.encoderClass).toBe(BC5Encoder)
  })

  it('falls back to ASTC when no 4-bpp format is available', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'color', { quality: 'low' })
    expect(sel.format).toBe(TextureFormat.ASTC_4x4_SRGB)
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
  })
})

describe('selectFormat: singleChannel hint', () => {
  it('returns BC4 + BC4Encoder on a BC adapter, whatever the colorSpace', () => {
    for (const colorSpace of ['srgb', 'linear'] as const) {
      const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'singleChannel', { colorSpace })
      expect(sel.format).toBe(TextureFormat.BC4)
      expect(sel.encoderClass).toBe(BC4Encoder)
      expect(sel.astcNormalRemap).toBe(false)
    }
  })

  it('returns EAC_R11 + EACR11Encoder on a BC-less adapter, ahead of ASTC', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC, WebGPUFeature.ETC2]), 'singleChannel')
    expect(sel.format).toBe(TextureFormat.EAC_R11)
    expect(sel.encoderClass).toBe(EACR11Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('prefers BC4 when the adapter has every family (e.g. Apple GPUs)', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.BC, WebGPUFeature.ASTC, WebGPUFeature.ETC2]), 'singleChannel')
    expect(sel.format).toBe(TextureFormat.BC4)
  })

  it('is unaffected by quality low (already 4 bpp)', () => {
    const bc = selectFormat(stubAdapter([WebGPUFeature.BC]), 'singleChannel', { quality: 'low' })
    const etc = selectFormat(stubAdapter([WebGPUFeature.ETC2]), 'singleChannel', { quality: 'low' })
    expect(bc.format).toBe(TextureFormat.BC4)
    expect(etc.format).toBe(TextureFormat.EAC_R11)
  })

  it('falls back to LINEAR ASTC when neither BC nor ETC2 is present', () => {
    const sel = selectFormat(stubAdapter([WebGPUFeature.ASTC]), 'singleChannel')
    expect(sel.format).toBe(TextureFormat.ASTC_4x4)
    expect(sel.encoderClass).toBe(ASTC4x4Encoder)
    expect(sel.astcNormalRemap).toBe(false)
  })

  it('ignores preferredFormat bc1 (with a warning)', () => {
    const warn = spyOn(console, 'warn').mockImplementation(() => {})
    try {
      const sel = selectFormat(stubAdapter([WebGPUFeature.BC]), 'singleChannel', { preferredFormat: 'bc1' })
      expect(sel.format).toBe(TextureFormat.BC4)
      expect(warn).toHaveBeenCalledTimes(1)
    } finally {
      warn.mockRestore()
    }
  })

  it('returns null when no compressed format is supported', () => {
    const sel = selectFormat(stubAdapter([]), 'singleChannel')
    expect(sel.format).toBeNull()
    expect(sel.encoderClass).toBeNull()
  })
})

describe('selectFormat: fallback', () => {
  it('returns null format + null encoder when no feature is present', () => {
    const sel = selectFormat(stubAdapter([]), 'color')
    expect(sel.format).toBe(null)
    expect(sel.encoderClass).toBe(null)
    expect(sel.astcNormalRemap).toBe(false)
  })
})
