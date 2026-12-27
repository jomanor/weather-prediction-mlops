import type maplibregl from 'maplibre-gl'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { buildWindField } from '@/components/map/wind-field'
import { WindGlLayer } from '@/components/map/wind-gl-layer'

function createFakeGl() {
  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STREAM_DRAW: 0x88e0,
    DYNAMIC_DRAW: 0x88e8,
    STATIC_DRAW: 0x88e4,
    FLOAT: 0x1406,
    BLEND: 0x0be2,
    DEPTH_TEST: 0x0b71,
    LEQUAL: 0x0203,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TRIANGLES: 0x0004,
    UNSIGNED_SHORT: 0x1403,
    canvas: { width: 800, height: 600 },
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
    createVertexArray: vi.fn(() => ({})),
    bindVertexArray: vi.fn(),
    deleteVertexArray: vi.fn(),
    bindBuffer: vi.fn(),
    bufferData: vi.fn(),
    bufferSubData: vi.fn(),
    enableVertexAttribArray: vi.fn(),
    disableVertexAttribArray: vi.fn(),
    vertexAttribPointer: vi.fn(),
    useProgram: vi.fn(),
    uniformMatrix4fv: vi.fn(),
    uniform2f: vi.fn(),
    uniform1f: vi.fn(),
    uniform3f: vi.fn(),
    enable: vi.fn(),
    disable: vi.fn(),
    depthFunc: vi.fn(),
    depthMask: vi.fn(),
    blendFunc: vi.fn(),
    drawElements: vi.fn(),
  }
  return gl as unknown as WebGL2RenderingContext
}

function createFakeMap(zoom = 5.2, movingRef = { value: false }) {
  const triggerRepaint = vi.fn()
  const getPixelRatio = vi.fn(() => 1.5)
  const map = {
    triggerRepaint,
    getPixelRatio,
    isMoving: () => movingRef.value,
    getPitch: () => (zoom >= 13 ? 52 : 0),
    getZoom: () => zoom,
    getCenter: () => ({ lng: -3.7, lat: 40.42 }),
    getBounds: () => ({
      getWest: () => (zoom >= 13 ? -3.71 : -9.5),
      getSouth: () => (zoom >= 13 ? 40.415 : 35.5),
      getEast: () => (zoom >= 13 ? -3.7 : 4),
      getNorth: () => (zoom >= 13 ? 40.425 : 44),
    }),
  }
  return { map: map as unknown as maplibregl.Map, triggerRepaint, getPixelRatio }
}

const IDENTITY_MATRIX = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
])

function setVisibilityState(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    get: () => state,
  })
}

afterEach(() => {
  setVisibilityState('visible')
  vi.restoreAllMocks()
})

describe('WindGlLayer zero-stall WebGL2 rendering & 3D occlusion', () => {
  it('uses STREAM_DRAW with VBO orphaning, freezes advection during map.isMoving(), avoids pow(), and never self-repaints', () => {
    const gl = createFakeGl()
    const movingRef = { value: false }
    const { map, triggerRepaint, getPixelRatio } = createFakeMap(5.2, movingRef)
    const field = buildWindField([
      { lat: 40.42, lon: -3.7, speed: 14, direction: 225 },
      { lat: 37.39, lon: -5.98, speed: 10, direction: 210 },
      { lat: 41.38, lon: 2.17, speed: 16, direction: 240 },
    ])

    const layer = new WindGlLayer({ particleCount: 32, visible: true, animated: true })
    layer.onAdd(map, gl)
    expect(gl.bufferData).toHaveBeenCalledWith(gl.ARRAY_BUFFER, expect.any(Number), gl.STREAM_DRAW)

    /* Fragment shader uses algebraic t * sqrt(t) instead of transcendental pow(). */
    const fragSource =
      vi
        .mocked(gl.shaderSource)
        .mock.calls.map(([, src]) => src)
        .find((src) => src.includes('gl_FragColor')) ?? ''
    expect(fragSource).toContain('t * sqrt(t)')
    expect(fragSource).not.toContain('pow(')

    layer.setField(field)
    triggerRepaint.mockClear()
    vi.mocked(gl.bufferData).mockClear()
    vi.mocked(gl.bufferSubData).mockClear()

    /* Render while stationary: orphans VBO and uploads ribbons, zero self-triggerRepaint. */
    setVisibilityState('visible')
    layer.render(gl, {
      defaultProjectionData: { mainMatrix: IDENTITY_MATRIX },
    } as unknown as Parameters<WindGlLayer['render']>[1])
    expect(gl.bufferData).toHaveBeenCalledWith(gl.ARRAY_BUFFER, expect.any(Number), gl.STREAM_DRAW)
    expect(gl.bufferSubData).toHaveBeenCalledTimes(1)
    expect(gl.drawElements).toHaveBeenCalledTimes(1)
    expect(getPixelRatio).toHaveBeenCalled()
    expect(triggerRepaint).not.toHaveBeenCalled()

    /* While map is actively panning/zooming: skips VBO upload (0.0 ms advection) and still redraws! */
    movingRef.value = true
    vi.mocked(gl.bufferData).mockClear()
    vi.mocked(gl.bufferSubData).mockClear()
    vi.mocked(gl.drawElements).mockClear()

    layer.render(gl, {
      defaultProjectionData: { mainMatrix: IDENTITY_MATRIX },
    } as unknown as Parameters<WindGlLayer['render']>[1])
    expect(gl.bufferData).not.toHaveBeenCalled()
    expect(gl.bufferSubData).not.toHaveBeenCalled()
    expect(gl.drawElements).toHaveBeenCalledTimes(1)
    expect(triggerRepaint).not.toHaveBeenCalled()

    layer.onRemove(map, gl)
    expect(gl.deleteProgram).toHaveBeenCalledTimes(1)
  })

  it('uses renderingMode 3d with depth-buffer occlusion (LEQUAL + depthMask false/true) at urban zoom >= 13', () => {
    const gl = createFakeGl()
    const { map } = createFakeMap(15.2)
    const field = buildWindField([
      { lat: 40.42, lon: -3.7, speed: 16, direction: 270 },
      { lat: 40.45, lon: -3.65, speed: 16, direction: 270 },
    ])

    const layer = new WindGlLayer({ particleCount: 24, visible: true, animated: false })
    expect(layer.renderingMode).toBe('3d')
    layer.onAdd(map, gl)
    layer.setField(field)

    layer.render(gl, {
      defaultProjectionData: { mainMatrix: IDENTITY_MATRIX },
    } as unknown as Parameters<WindGlLayer['render']>[1])

    expect(gl.enable).toHaveBeenCalledWith(gl.DEPTH_TEST)
    expect(gl.depthFunc).toHaveBeenCalledWith(gl.LEQUAL)
    expect(gl.depthMask).toHaveBeenNthCalledWith(1, false)
    expect(gl.depthMask).toHaveBeenNthCalledWith(2, true)
    layer.onRemove(map, gl)
  })
})
