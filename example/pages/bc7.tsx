import { BC7Encoder } from 'gputex'

import CompareView from '../components/CompareView'

const Bc7Page = () => (
  <CompareView
    current="/bc7"
    title="BC7"
    subtitle="RGBA · sRGB · 16 bytes/block · 4:1 vs RGBA8"
    description="BPTC — each block picks mode 6 (one RGBA line, 16 levels) or mode 4 (one channel gets its own line). Near-lossless on most of this test card; flip to /bc1 (same source image) to see how much the older format gives up."
    url="/textures/color.png"
    encoder={BC7Encoder}
    colorSpace="srgb"
  />
)

export default Bc7Page
