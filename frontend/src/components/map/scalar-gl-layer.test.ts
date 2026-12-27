import type maplibregl from 'maplibre-gl'
import { describe, expect, it, vi } from 'vitest'

import { ScalarGlLayer } from '@/components/map/scalar-gl-layer'
import { buildScalarField } from '@/components/map/spatial-field'

function createFakeGl() {
  const shaderSources: Array<{ type: number; source: string }> = []
  const shaderTypes = new WeakMap<object, number>()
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
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    RGBA: 0x1908,
    UNSIGNED_BYTE: 0x1401,
    BLEND: 0x0be2,
    ONE: 1,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    TRIANGLES: 0x0004,
    createShader: vi.fn((type: number) => {
      const token = {}
      shaderTypes.set(token, type)
      return token
    }),
    shaderSource: vi.fn((shader: object, source: string) => {
      shaderSources.push({ type: shaderTypes.get(shader) ?? 0, source })
    }),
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
    pixelStorei: vi.fn(),
    texImage2D: vi.fn(),
    useProgram: vi.fn(),
    uniformMatrix4fv: vi.fn(),
    uniform1i: vi.fn(),
    uniform4f: vi.fn(),
    uniform2f: vi.fn(),
    uniform3f: vi.fn(),
    uniform1f: vi.fn(),
    enable: vi.fn(),
    blendFunc: vi.fn(),
    drawArrays: vi.fn(),
  }
  return { gl: gl as unknown as WebGL2RenderingContext, raw: gl, shaderSources }
}

const IDENTITY_MATRIX = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
])

describe('ScalarGlLayer ocean edge feathering & lifecycle', () => {
  it('feathers the outer uBounds edges smoothly in the fragment shader to prevent hard rectangular cutoffs', () => {
    const { gl, raw, shaderSources } = createFakeGl()
    const map = { triggerRepaint: vi.fn() } as unknown as maplibregl.Map
    const layer = new ScalarGlLayer({
      id: 'meteoml-layer-thermal',
      domain: [-5, 42],
      stops: [],
      visible: true,
      opacity: 0.45,
    })

    layer.onAdd(map, gl)
    const frag = shaderSources.find((entry) => entry.type === raw.FRAGMENT_SHADER)?.source ?? ''
    expect(frag).toContain('smoothstep(0.0, 0.12, min(u, 1.0 - u))')
    expect(frag).toContain('smoothstep(0.0, 0.12, min(v, 1.0 - v))')
    expect(frag).toContain('float alpha = supportFade * edgeFade * uOpacity;')

    const field = buildScalarField([
      { lat: 40.42, lon: -3.7, value: 18 },
      { lat: 37.39, lon: -5.98, value: 21 },
    ])
    layer.setField(field, [-5, 42], false)
    layer.render(gl, {
      defaultProjectionData: { mainMatrix: IDENTITY_MATRIX },
    } as unknown as Parameters<ScalarGlLayer['render']>[1])

    expect(raw.texImage2D).toHaveBeenCalledTimes(1)
    expect(raw.drawArrays).toHaveBeenCalledWith(raw.TRIANGLES, 0, 6)

    layer.onRemove(map, gl)
    expect(raw.deleteVertexArray).toHaveBeenCalledTimes(1)
    expect(raw.deleteBuffer).toHaveBeenCalledTimes(1)
    expect(raw.deleteTexture).toHaveBeenCalledTimes(1)
    expect(raw.deleteProgram).toHaveBeenCalledTimes(1)
  })
})
