// BC1 (DXT1) GPU encoder. The simplest format in the suite — 4 bpp,
// RGB-only with punch-through alpha. The format-selection layer picks
// it only when the caller opts in via `preferredFormat: 'bc1'` (BC7 is
// the default desktop choice — see selectFormat.ts); it also remains
// available for callers that want BC1 directly.
//
// The kernel scores several ways of assigning the block's texels to the four
// palette levels, each priced in closed form including the 565 rounding of
// its end points, and keeps the best; see the header of
// `bc1_fast_f16.wgsl`. There is no quality toggle. Devices with shader-f16
// run that module, others the f32 build of the same text (`bc1.wgsl`).
//
// See `Encoder.ts` for the shared encode pipeline. This file only declares
// the format metadata and loads the WGSL sources.

import shaderSource from './bc1.wgsl'
import shaderSourceFastF16 from './bc1_fast_f16.wgsl'
import { Encoder, type FormatVariant } from './Encoder.js'
import { TextureFormat, WebGPUFeature } from './TextureFormat.js'

export class BC1Encoder extends Encoder {
  static override readonly requiredFeature: GPUFeatureName = WebGPUFeature.BC
  static readonly textureFormats: readonly TextureFormat[] = [TextureFormat.BC1, TextureFormat.BC1_SRGB]

  override get label(): string {
    return 'bc1'
  }
  override get bytesPerBlock(): number {
    return 8
  }
  override get supportsSrgb(): boolean {
    return true
  }

  override wgslSource(): string {
    return shaderSource
  }

  override wgslSourceFastF16(): string | null {
    return shaderSourceFastF16
  }

  override gpuTextureFormat({ colorSpace }: FormatVariant): GPUTextureFormat {
    // Three.js's WebGPU backend uses 'bc1-rgba-unorm(-srgb)' for DXT1,
    // even though the shader emits RGB-only blocks with alpha forced to 1.
    return colorSpace === 'srgb' ? 'bc1-rgba-unorm-srgb' : 'bc1-rgba-unorm'
  }
}
