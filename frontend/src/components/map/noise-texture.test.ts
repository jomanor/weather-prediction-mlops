import { describe, expect, it, vi } from 'vitest'

import {
  NOISE_TEX_SIZE,
  acquireSharedNoiseTexture,
  getNoiseTexturePixels,
  releaseSharedNoiseTexture,
} from '@/components/map/noise-texture'

function createFakeGl() {
  return {
    TEXTURE_2D: 0x0de1,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    REPEAT: 0x2901,
    CLAMP_TO_EDGE: 0x812f,
    LINEAR: 0x2601,
    LINEAR_MIPMAP_LINEAR: 0x2703,
    UNPACK_ALIGNMENT: 0x0cf5,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    createTexture: vi.fn(() => ({ id: 'noise-tex' })),
    deleteTexture: vi.fn(),
    bindTexture: vi.fn(),
    pixelStorei: vi.fn(),
    texImage2D: vi.fn(),
    texParameteri: vi.fn(),
    generateMipmap: vi.fn(),
  } as unknown as WebGL2RenderingContext
}

describe('noise-texture shared 256x256 periodic FBM generator', () => {
  it('generates a deterministic, cached, seamlessly tileable 256x256 RGBA8 buffer', () => {
    const a = getNoiseTexturePixels()
    const b = getNoiseTexturePixels()
    expect(a).toBe(b)
    expect(a.length).toBe(NOISE_TEX_SIZE * NOISE_TEX_SIZE * 4)

    /* Every RGBA channel has non-degenerate dynamic range (not flat 0 or 255). */
    for (let ch = 0; ch < 4; ch += 1) {
      let min = 255
      let max = 0
      for (let i = ch; i < a.length; i += 4) {
        if (a[i] < min) min = a[i]
        if (a[i] > max) max = a[i]
      }
      expect(max - min).toBeGreaterThan(60)
    }

    /* Opposite edges wrap smoothly with zero seam discontinuity. */
    const stride = NOISE_TEX_SIZE * 4
    let maxHorizJump = 0
    let maxVertJump = 0
    for (let y = 0; y < NOISE_TEX_SIZE; y += 1) {
      const left = a[y * stride]
      const right = a[y * stride + (NOISE_TEX_SIZE - 1) * 4]
      maxHorizJump = Math.max(maxHorizJump, Math.abs(left - right))
    }
    for (let x = 0; x < NOISE_TEX_SIZE; x += 1) {
      const top = a[x * 4]
      const bot = a[(NOISE_TEX_SIZE - 1) * stride + x * 4]
      maxVertJump = Math.max(maxVertJump, Math.abs(top - bot))
    }
    expect(maxHorizJump).toBeLessThan(40)
    expect(maxVertJump).toBeLessThan(40)
  })

  it('uploads once per WebGL context with REPEAT + LINEAR_MIPMAP_LINEAR and ref-counts release', () => {
    const gl = createFakeGl()
    const t1 = acquireSharedNoiseTexture(gl)
    const t2 = acquireSharedNoiseTexture(gl)
    expect(t1).toBe(t2)
    expect(gl.createTexture).toHaveBeenCalledTimes(1)
    expect(gl.texImage2D).toHaveBeenCalledTimes(1)
    expect(gl.generateMipmap).toHaveBeenCalledWith(gl.TEXTURE_2D)
    expect(gl.texParameteri).toHaveBeenCalledWith(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT)
    expect(gl.texParameteri).toHaveBeenCalledWith(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT)
    expect(gl.texParameteri).toHaveBeenCalledWith(
      gl.TEXTURE_2D,
      gl.TEXTURE_MIN_FILTER,
      gl.LINEAR_MIPMAP_LINEAR,
    )

    /* First release keeps texture alive for the second owner; second release deletes it. */
    releaseSharedNoiseTexture(gl)
    expect(gl.deleteTexture).not.toHaveBeenCalled()
    releaseSharedNoiseTexture(gl)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(1)
  })
})
