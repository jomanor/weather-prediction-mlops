import type maplibregl from 'maplibre-gl'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CloudsGlLayer } from '@/components/map/clouds-gl-layer'
import { buildWeatherField } from '@/components/map/weather-field'

function createFakeGl() {
  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    DYNAMIC_DRAW: 0x88e8,
    FLOAT: 0x1406,
    TEXTURE_2D: 0x0de1,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    LINEAR: 0x2601,
    LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    BLEND: 0x0be2,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TRIANGLES: 0x0004,
    createShader: vi.fn(() => ({})),
    shaderSource: vi.fn(),
    compileShader: vi.fn(),
    getShaderParameter: vi.fn(() => true),
    deleteShader: vi.fn(),
    createProgram: vi.fn(() => ({})),
    attachShader: vi.fn(),
    linkProgram: vi.fn(),
    getProgramParameter: vi.fn(() => true),
    deleteProgram: vi.fn(),
    getAttribLocation: vi.fn(() => 0),
    getUniformLocation: vi.fn(() => ({})),
    createBuffer: vi.fn(() => ({})),
    deleteBuffer: vi.fn(),
    createTexture: vi.fn(() => ({})),
    deleteTexture: vi.fn(),
    createVertexArray: vi.fn(() => ({})),
    bindVertexArray: vi.fn(),
    deleteVertexArray: vi.fn(),
    bindBuffer: vi.fn(),
    bufferData: vi.fn(),
    bufferSubData: vi.fn(),
    enableVertexAttribArray: vi.fn(),
    disableVertexAttribArray: vi.fn(),
    vertexAttribPointer: vi.fn(),
    activeTexture: vi.fn(),
    bindTexture: vi.fn(),
    texParameteri: vi.fn(),
    generateMipmap: vi.fn(),
    pixelStorei: vi.fn(),
    texImage2D: vi.fn(),
    useProgram: vi.fn(),
    uniformMatrix4fv: vi.fn(),
    uniform1i: vi.fn(),
    uniform1f: vi.fn(),
    uniform2f: vi.fn(),
    uniform4f: vi.fn(),
    enable: vi.fn(),
    blendFunc: vi.fn(),
    drawArrays: vi.fn(),
  }
  return gl as unknown as WebGL2RenderingContext
}

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
])

function setVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state })
}

afterEach(() => {
  setVisibility('visible')
  vi.restoreAllMocks()
})

describe('CloudsGlLayer', () => {
  it('uploads shared noise + cloud/wind textures, early-outs on clear sky, never self-repaints in render(), and cleans up GL resources', () => {
    const gl = createFakeGl()
    const triggerRepaint = vi.fn()
    const map = { triggerRepaint, getZoom: () => 6.2 } as unknown as maplibregl.Map
    const field = buildWeatherField([
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 18,
        relative_humidity: 70,
        precipitation: 0,
        cloud_cover: 82,
        weather_code: 3,
        wind_speed: 14,
        wind_direction: 240,
        is_day: 1,
      },
    ])

    const layer = new CloudsGlLayer({ visible: true, animated: true, opacity: 0.72 })
    layer.onAdd(map, gl)
    /* Shared 256x256 periodic noise texture uploaded once onAdd. */
    expect(gl.texImage2D).toHaveBeenCalledTimes(1)

    layer.setField(field)
    triggerRepaint.mockClear()

    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    /* 1 shared noise + 2 field textures (texA + windTex). */
    expect(gl.texImage2D).toHaveBeenCalledTimes(3)
    expect(gl.drawArrays).toHaveBeenCalledWith(gl.TRIANGLES, 0, 6)
    /* Repaints are driven by MapAnimationPacer, never self-looped in render(). */
    expect(triggerRepaint).not.toHaveBeenCalled()

    /* Clear-sky field (hasClouds === false) early-outs in JS with 0 drawArrays calls. */
    const clearField = buildWeatherField([
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 26,
        relative_humidity: 30,
        precipitation: 0,
        cloud_cover: 0,
        weather_code: 0,
        wind_speed: 5,
        wind_direction: 180,
        is_day: 1,
      },
    ])
    expect(clearField.hasClouds).toBe(false)
    vi.mocked(gl.drawArrays).mockClear()
    layer.setField(clearField)
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.drawArrays).not.toHaveBeenCalled()

    layer.onRemove(map, gl)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(3)
    expect(gl.deleteProgram).toHaveBeenCalledTimes(1)
  })

  it('uses 4 pre-baked noise texture lookups (0 procedural hashes, 0 exp/atan) with bounded periodic flow uniforms', () => {
    const gl = createFakeGl()
    const uFlowLoc = { name: 'uFlowParams' }
    vi.mocked(gl.getUniformLocation).mockImplementation((_prog, name) =>
      name === 'uFlowParams'
        ? (uFlowLoc as unknown as WebGLUniformLocation)
        : ({} as WebGLUniformLocation),
    )
    const map = { triggerRepaint: vi.fn(), getZoom: () => 10 } as unknown as maplibregl.Map
    const field = buildWeatherField([
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 18,
        relative_humidity: 70,
        precipitation: 0,
        cloud_cover: 82,
        weather_code: 3,
        wind_speed: 25,
        wind_direction: 240,
        is_day: 1,
      },
    ])

    const layer = new CloudsGlLayer({ visible: true, animated: true, opacity: 0.72 })
    layer.onAdd(map, gl)
    layer.setField(field)

    const shaderCalls = vi.mocked(gl.shaderSource).mock.calls
    const fragSource = shaderCalls.map(([, src]) => src).find((src) => src.includes('gl_FragColor')) ?? ''
    const noiseTaps = fragSource.match(/texture2D\(\s*uNoiseTex/g) ?? []
    expect(noiseTaps).toHaveLength(4)
    expect(fragSource).toContain('if (coverage < 0.04 || conf < 0.01) discard;')
    expect(fragSource).not.toContain('hash21')
    expect(fragSource).not.toContain('fbm4')
    expect(fragSource).not.toContain('atan(')
    expect(fragSource).not.toContain('exp(')
    expect(fragSource).not.toContain('driftDir * uTime')

    /* Simulate > 1 hour of 50 ms frames: elapsed time wraps cleanly below 3600 s and flow offsets stay bounded in [-4..4]. */
    let lastTime = -1
    let sawWrap = false
    let prevTime = -1
    let maxAbsOffset = 0
    const origUniform4f = gl.uniform4f
    gl.uniform4f = ((loc: WebGLUniformLocation | null, x: number, y: number, _z: number, w: number) => {
      if (loc === uFlowLoc) {
        maxAbsOffset = Math.max(maxAbsOffset, Math.abs(x), Math.abs(y))
        if (prevTime > 3500 && w < 100) sawWrap = true
        prevTime = w
        lastTime = w
      }
    }) as typeof gl.uniform4f
    const noop = () => {}
    gl.useProgram = noop
    gl.bindVertexArray = noop
    gl.activeTexture = noop
    gl.bindTexture = noop
    gl.uniformMatrix4fv = noop
    gl.uniform1i = noop
    gl.uniform1f = noop
    gl.uniform2f = noop
    gl.enable = noop
    gl.blendFunc = noop
    gl.drawArrays = noop
    gl.bindBuffer = noop

    let fakeNow = 1000
    vi.spyOn(performance, 'now').mockImplementation(() => fakeNow)
    for (let i = 0; i < 73000; i += 1) {
      fakeNow += 50
      layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    }
    gl.uniform4f = origUniform4f
    expect(sawWrap).toBe(true)
    expect(maxAbsOffset).toBeLessThanOrEqual(4.0001)
    expect(Number.isFinite(lastTime)).toBe(true)
    expect(lastTime).toBeGreaterThanOrEqual(0)
    expect(lastTime).toBeLessThan(3600)

    layer.onRemove(map, gl)
  })

  it('renders at 0.5x resolution into an offscreen FBO with LINEAR blit, resizes cleanly, and falls back when incomplete', () => {
    const prevFbo = { name: 'maplibre-fbo' } as unknown as WebGLFramebuffer
    let viewport: [number, number, number, number] = [0, 0, 1280, 720]
    let fboStatus = 0x8cd5 // FRAMEBUFFER_COMPLETE
    const base = createFakeGl()
    const gl = Object.assign(base, {
      STATIC_DRAW: 0x88e4,
      FRAMEBUFFER: 0x8d40,
      COLOR_ATTACHMENT0: 0x8ce0,
      FRAMEBUFFER_COMPLETE: 0x8cd5,
      FRAMEBUFFER_BINDING: 0x8ca6,
      VIEWPORT: 0x0ba2,
      COLOR_BUFFER_BIT: 0x4000,
      createFramebuffer: vi.fn(() => ({})),
      bindFramebuffer: vi.fn(),
      framebufferTexture2D: vi.fn(),
      checkFramebufferStatus: vi.fn(() => fboStatus),
      deleteFramebuffer: vi.fn(),
      getParameter: vi.fn((pname: number) => {
        if (pname === 0x0ba2) return new Int32Array(viewport)
        if (pname === 0x8ca6) return prevFbo
        return null
      }),
      viewport: vi.fn(),
      clear: vi.fn(),
      clearColor: vi.fn(),
      disable: vi.fn(),
    }) as unknown as WebGL2RenderingContext

    const map = { triggerRepaint: vi.fn(), getZoom: () => 6.2 } as unknown as maplibregl.Map
    const field = buildWeatherField([
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 18,
        relative_humidity: 70,
        precipitation: 0,
        cloud_cover: 82,
        weather_code: 3,
        wind_speed: 14,
        wind_direction: 240,
        is_day: 1,
      },
    ])

    const layer = new CloudsGlLayer({ visible: true, animated: true, opacity: 0.72 })
    layer.onAdd(map, gl)
    layer.setField(field)

    /* First render creates 640x360 half-res FBO + draws 2 passes (cloud pass + blit pass). */
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.createFramebuffer).toHaveBeenCalledTimes(1)
    expect(gl.texImage2D).toHaveBeenCalledWith(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      640,
      360,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    )
    expect(gl.viewport).toHaveBeenCalledWith(0, 0, 640, 360)
    expect(gl.viewport).toHaveBeenLastCalledWith(0, 0, 1280, 720)
    expect(gl.bindFramebuffer).toHaveBeenLastCalledWith(gl.FRAMEBUFFER, prevFbo)
    expect(gl.drawArrays).toHaveBeenCalledTimes(2)

    /* Same viewport reuses FBO without reallocation. */
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.createFramebuffer).toHaveBeenCalledTimes(1)
    expect(gl.deleteFramebuffer).not.toHaveBeenCalled()

    /* Viewport resize recreates FBO at 800x450 and frees the previous FBO. */
    viewport = [0, 0, 1600, 900]
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.deleteFramebuffer).toHaveBeenCalledTimes(1)
    expect(gl.createFramebuffer).toHaveBeenCalledTimes(2)
    expect(gl.viewport).toHaveBeenCalledWith(0, 0, 800, 450)
    expect(gl.viewport).toHaveBeenLastCalledWith(0, 0, 1600, 900)

    layer.onRemove(map, gl)
    expect(gl.deleteFramebuffer).toHaveBeenCalledTimes(2)
    expect(gl.deleteProgram).toHaveBeenCalledTimes(2)

    /* Incomplete FBO status falls back cleanly to single-pass direct draw. */
    fboStatus = 0x8cd6
    vi.mocked(gl.drawArrays).mockClear()
    const fallbackLayer = new CloudsGlLayer({ visible: true, animated: true, opacity: 0.72 })
    fallbackLayer.onAdd(map, gl)
    fallbackLayer.setField(field)
    fallbackLayer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.drawArrays).toHaveBeenCalledTimes(1)
    fallbackLayer.onRemove(map, gl)
  })
})
