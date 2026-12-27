import type maplibregl from 'maplibre-gl'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { buildWeatherField } from '@/components/map/weather-field'
import { WEATHER_MESH_VERTEX_COUNT, WeatherFxGlLayer } from '@/components/map/weather-gl-layer'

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
    TEXTURE2: 0x84c2,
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

describe('WeatherFxGlLayer', () => {
  it('uploads shared noise + 3 atmospheric textures, skips render when all channels are inactive, reads map.getPixelRatio(), and never self-repaints', () => {
    const gl = createFakeGl()
    const triggerRepaint = vi.fn()
    const getPixelRatio = vi.fn(() => 1.5)
    const map = { triggerRepaint, getZoom: () => 14.5, getPixelRatio } as unknown as maplibregl.Map
    const field = buildWeatherField(
      [
        {
          lat: 43.26,
          lon: -2.93,
          temperature: 14,
          relative_humidity: 92,
          precipitation: 3.4,
          cloud_cover: 90,
          weather_code: 95,
          wind_speed: 35,
          wind_direction: 280,
          is_day: 1,
        },
      ],
      'storm',
    )

    const layer = new WeatherFxGlLayer({ visible: true, animated: true, opacity: 0.8 })
    layer.onAdd(map, gl)
    /* Shared 256x256 periodic noise texture uploaded once onAdd. */
    expect(gl.texImage2D).toHaveBeenCalledTimes(1)

    layer.setField(field)
    triggerRepaint.mockClear()

    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    /* 1 shared noise + 3 atmospheric field textures. */
    expect(gl.texImage2D).toHaveBeenCalledTimes(4)
    expect(gl.drawArrays).toHaveBeenCalledWith(gl.TRIANGLES, 0, WEATHER_MESH_VERTEX_COUNT)
    expect(getPixelRatio).toHaveBeenCalled()
    /* External MapAnimationPacer drives repaints (zero self-repaint inside render). */
    expect(triggerRepaint).not.toHaveBeenCalled()

    /* Dry night station (all channels below threshold) skips render() with 0 GPU work. */
    const inactiveField = buildWeatherField([
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 12,
        relative_humidity: 45,
        precipitation: 0,
        cloud_cover: 10,
        weather_code: 0,
        wind_speed: 6,
        wind_direction: 180,
        is_day: 0,
      },
    ])
    expect(inactiveField.hasActiveFx).toBe(false)
    vi.mocked(gl.drawArrays).mockClear()
    layer.setField(inactiveField)
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.drawArrays).not.toHaveBeenCalled()

    /* Even if hasActiveFx were forced true on below-threshold textures, CPU scan skips drawArrays. */
    const spoofedInactive = { ...inactiveField, hasActiveFx: true }
    layer.setField(spoofedInactive)
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.drawArrays).not.toHaveBeenCalled()

    layer.onRemove(map, gl)
    expect(gl.deleteTexture).toHaveBeenCalledTimes(4)
    expect(gl.deleteProgram).toHaveBeenCalledTimes(1)
  })

  it('computes CPU active-channel uniforms (uActiveChannels & uActiveStorm) per phenomenon', () => {
    const gl = createFakeGl()
    const locs = new Map<string, WebGLUniformLocation>()
    vi.mocked(gl.getUniformLocation).mockImplementation((_prog, name) => {
      const loc = { name } as unknown as WebGLUniformLocation
      locs.set(name, loc)
      return loc
    })
    const map = { triggerRepaint: vi.fn(), getZoom: () => 11.5 } as unknown as maplibregl.Map
    const layer = new WeatherFxGlLayer({ visible: true, animated: true, opacity: 0.8 })
    layer.onAdd(map, gl)

    const sample = [
      {
        lat: 40.42,
        lon: -3.7,
        temperature: 16,
        relative_humidity: 60,
        precipitation: 0,
        cloud_cover: 20,
        weather_code: 0,
        wind_speed: 10,
        wind_direction: 200,
        is_day: 1,
      },
    ]

    /* Sunny preview -> only sun channel (z=1), storm=0. */
    layer.setField(buildWeatherField(sample, 'sunny'))
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.uniform4f).toHaveBeenCalledWith(locs.get('uActiveChannels'), 0, 0, 1, 0)
    expect(gl.uniform1f).toHaveBeenCalledWith(locs.get('uActiveStorm'), 0)

    /* Storm preview -> rain=1, mist=1, sun=0, snow=0, storm=1. */
    vi.mocked(gl.uniform4f).mockClear()
    vi.mocked(gl.uniform1f).mockClear()
    layer.setField(buildWeatherField(sample, 'storm'))
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.uniform4f).toHaveBeenCalledWith(locs.get('uActiveChannels'), 1, 1, 0, 0)
    expect(gl.uniform1f).toHaveBeenCalledWith(locs.get('uActiveStorm'), 1)

    /* Snow preview -> rain=0, mist=1, sun=0, snow=1, storm=0. */
    vi.mocked(gl.uniform4f).mockClear()
    vi.mocked(gl.uniform1f).mockClear()
    layer.setField(buildWeatherField(sample, 'snow'))
    layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    expect(gl.uniform4f).toHaveBeenCalledWith(locs.get('uActiveChannels'), 0, 1, 0, 1)
    expect(gl.uniform1f).toHaveBeenCalledWith(locs.get('uActiveStorm'), 0)

    layer.onRemove(map, gl)
  })

  it('moves bounds/uv/edgeFade to vertex shader, gates branches on uActiveChannels, removes hash21/exp/atan, and wraps uTime cleanly', () => {
    const gl = createFakeGl()
    const uTimeLoc = { name: 'uTime' }
    vi.mocked(gl.getUniformLocation).mockImplementation((_prog, name) =>
      name === 'uTime' ? (uTimeLoc as unknown as WebGLUniformLocation) : ({} as WebGLUniformLocation),
    )
    const map = { triggerRepaint: vi.fn(), getZoom: () => 10 } as unknown as maplibregl.Map
    const field = buildWeatherField(
      [
        {
          lat: 40.42,
          lon: -3.7,
          temperature: 9,
          relative_humidity: 97,
          precipitation: 0,
          cloud_cover: 80,
          weather_code: 45,
          wind_speed: 12,
          wind_direction: 200,
          is_day: 1,
        },
      ],
      'mist',
    )

    const layer = new WeatherFxGlLayer({ visible: true, animated: true, opacity: 0.8 })
    layer.onAdd(map, gl)
    layer.setField(field)

    const shaderCalls = vi.mocked(gl.shaderSource).mock.calls
    const vertSource = shaderCalls.map(([, src]) => src).find((src) => src.includes('gl_Position')) ?? ''
    const fragSource = shaderCalls.map(([, src]) => src).find((src) => src.includes('gl_FragColor')) ?? ''

    /* Bounds math lives in vertex shader; fragment receives varying vUv & vEdgeFade. */
    expect(vertSource).toContain('varying vec2 vUv;')
    expect(vertSource).toContain('varying float vEdgeFade;')
    expect(vertSource).toContain('uMercBounds')
    expect(fragSource).toContain('varying vec2 vUv;')
    expect(fragSource).toContain('varying float vEdgeFade;')
    expect(fragSource).not.toContain('uMercBounds')

    /* Immediate all-inactive early-out before sampling wind or noise textures. */
    const earlyDiscardIdx = fragSource.indexOf(
      'if (conf < 0.01 || (a.r <= 0.04 && a.b <= 0.05 && b.r <= 0.08 && b.g <= 0.04 && b.b <= 0.12))',
    )
    const windSampleIdx = fragSource.indexOf('texture2D(uWindTex, vUv)')
    expect(earlyDiscardIdx).toBeGreaterThan(-1)
    expect(windSampleIdx).toBeGreaterThan(earlyDiscardIdx)

    /* Uniform-gated branches, single-tap LUT cellNoise, ground splash at zoom >= 10.5, zero hash/exp/atan. */
    expect(fragSource).toContain('uActiveChannels')
    expect(fragSource).toContain('uActiveStorm')
    expect(fragSource).toContain('uZoom >= 10.5')
    expect(fragSource).not.toContain('hash21')
    expect(fragSource).not.toContain('exp(')
    expect(fragSource).not.toContain('fbm3')
    expect(fragSource).not.toContain('vnoise')
    expect(fragSource).not.toContain('atan(')
    expect(fragSource).not.toContain('mistDrift * uTime')

    /* Simulate > 1.3 hours of 50 ms frames: uTime wraps cleanly below 4600 s. */
    let lastTime = -1
    let sawWrap = false
    let prevTime = -1
    const origUniform1f = gl.uniform1f
    gl.uniform1f = ((loc: WebGLUniformLocation | null, val: number) => {
      if (loc === uTimeLoc) {
        if (prevTime > 4500 && val < 100) sawWrap = true
        prevTime = val
        lastTime = val
      }
    }) as typeof gl.uniform1f
    const noop = () => {}
    gl.useProgram = noop
    gl.bindVertexArray = noop
    gl.activeTexture = noop
    gl.bindTexture = noop
    gl.uniformMatrix4fv = noop
    gl.uniform1i = noop
    gl.uniform2f = noop
    gl.uniform4f = noop
    gl.enable = noop
    gl.blendFunc = noop
    gl.drawArrays = noop
    gl.bindBuffer = noop

    let fakeNow = 1000
    vi.spyOn(performance, 'now').mockImplementation(() => fakeNow)
    for (let i = 0; i < 93000; i += 1) {
      fakeNow += 50
      layer.render(gl, { defaultProjectionData: { mainMatrix: IDENTITY } } as never)
    }
    gl.uniform1f = origUniform1f
    expect(sawWrap).toBe(true)
    expect(Number.isFinite(lastTime)).toBe(true)
    expect(lastTime).toBeGreaterThanOrEqual(0)
    expect(lastTime).toBeLessThan(4600)

    layer.onRemove(map, gl)
  })
})
