# gputex

Compress textures on the GPU at runtime, in the browser.

Give it a regular image (PNG, JPG, WebP, AVIF, SVG) and get back a GPU-compressed texture that uses 4–8× less video memory. gputex picks the right format for the user's hardware (BC7, BC5, BC4, BC1, ASTC, ETC2 or EAC) and encodes it in a few milliseconds using WebGPU, with a WebGL2 fallback. No build step, no format variants to ship.

Works with Three.js and React Three Fiber out of the box.

🚀 Used in production on [Mana Blade](https://manablade.com).

## Install

```sh
npm install gputex
```

## Usage

### Three.js

```ts
import { compressTexture } from 'gputex/three'

const { texture } = await compressTexture('/cobblestone.avif', {
  mipmaps: true,
})
material.map = texture
```

Or as a loader:

```ts
import { GputexLoader } from 'gputex/three'

const loader = new GputexLoader()
loader.hint = 'normal'
loader.mipmaps = true
material.normalMap = await loader.loadAsync('/brick_normal.png')
```

### React Three Fiber

```tsx
import { useLoader } from '@react-three/fiber'
import { GputexLoader } from 'gputex/three'

function Ground() {
  const texture = useLoader(GputexLoader, '/cobblestone.avif', loader => {
    loader.mipmaps = true
  })

  return (
    <mesh>
      <planeGeometry args={[10, 10]} />
      <meshStandardMaterial map={texture} />
    </mesh>
  )
}
```

## Options

| Option       | Default   | Description                                                                             |
| ------------ | --------- | --------------------------------------------------------------------------------------- |
| `hint`       | `'color'` | What the texture is for: `'color'`, `'colorWithAlpha'`, `'normal'` or `'singleChannel'` |
| `quality`    | `'high'`  | `'low'` halves the memory of opaque color textures at a visible quality cost            |
| `colorSpace` | `'srgb'`  | `'srgb'` or `'linear'`                                                                  |
| `mipmaps`    | `false`   | Generate mipmaps                                                                        |
| `flipY`      | `true`    | Flip vertically (Three.js convention)                                                   |
| `svgSize`    | intrinsic | Size to rasterize SVGs at: a number (longest side) or `{ width, height }`               |
| `cache`      | `false`   | Remember compressed textures for the session so loading the same image again is instant |
| `device`     | —         | Encode on an existing WebGPU device (e.g. your renderer's) instead of creating one      |

Sources can be a URL, a `Blob`/`File`, an `ImageBitmap`, an `<img>`, a canvas, `ImageData`, or an inline SVG string.

The result also exposes `format`, `backend` (`'webgpu'`, `'webgl'` or `'none'`), `width`, `height`, `mipLevels`, timings, and `destroy()`.

### Grayscale maps

Ambient occlusion, height maps, masks, roughness or metalness only need one channel. `hint: 'singleChannel'` stores the image's red channel in a one-channel format (BC4 on desktop, EAC R11 on mobile) that takes half the memory of the color formats. The texture samples as `(r, 0, 0, 1)` and is always linear.

```ts
const { texture } = await compressTexture('/rock_ao.jpg', {
  hint: 'singleChannel',
  mipmaps: true,
})
material.aoMap = texture
```

Only the red channel exists, so with Three.js's built-in materials use it for the maps they read from red: `aoMap`, `displacementMap` and `bumpMap`. `roughnessMap`, `metalnessMap` and `alphaMap` are read from green or blue — for those, sample `.r` yourself in a node material or custom shader.

### Normal maps on mobile

ASTC has no two-channel format, so on ASTC devices a `'normal'` texture keeps all three channels of your image. Read X and Y from `.rg` as you would on desktop; there is nothing to swizzle. `result.astcNormalRemap` is `true` on those devices, for code that packs X and Y differently before compressing.

## Tips

**Prewarm shaders** at app boot so the first texture doesn't pay ~100 ms of shader compilation:

```ts
import { prewarmCompressTexture } from 'gputex'

prewarmCompressTexture([{ hint: 'color', mipmaps: true }, { hint: 'normal' }])
```

**Reuse your renderer's WebGPU device** with the `device` option to avoid creating a second one.

**Prefer image files without an alpha channel** for opaque textures on mobile. When the file itself rules out transparency (JPEG, PNG saved as RGB, WebP without alpha), ASTC encoding takes a dedicated path with the same quality and less GPU work. An RGBA PNG takes the general path even if every pixel is opaque.

## Without Three.js

The root `gputex` entry has no Three.js dependency and returns raw compressed bytes you can upload with any engine:

```ts
import { compressTextureToBytes } from 'gputex'

const { levels, format } = await compressTextureToBytes('/cobblestone.avif', {
  mipmaps: true,
})
// levels[i] = { data: Uint8Array, width, height }
```

Individual encoders (`BC7Encoder`, `BC5Encoder`, `BC4Encoder`, `BC1Encoder`, `ASTC4x4Encoder`, `ETC2Encoder`, `EACR11Encoder`) are exported too. When you feed them your own pixels and know they are fully opaque, say so — `encoder.encodeToBytes(source, { opaque: true })` — to get the same dedicated path.

## Browser support

Any browser with WebGPU or WebGL2. Compressed output needs a GPU with at least one compressed texture format, which is essentially all of them; if none is available, gputex returns an uncompressed texture so your app keeps working.

## Acknowledgements

The idea of compressing textures on the GPU on the fly was first introduced by [spark.js](https://ludicon.com/sparkjs/). gputex is not derived from Spark: its encoders were implemented from scratch from the official format specifications. For serious production use of GPU-compressed textures, Spark is the recommended choice.

## License

MIT
