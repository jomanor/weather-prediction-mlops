import type maplibregl from 'maplibre-gl'
import type { CustomLayerInterface, CustomRenderMethodInput } from 'maplibre-gl'

import type { RgbTuple } from '@/lib/ramps'

import {
  FLOATS_PER_VERTEX,
  TRAIL_LEN,
  WindAdvectionEngine,
} from './wind-advection'
import { urbanBlendWeight, type UrbanWindGrid } from './urban-wind-grid'
import type { WindBounds, WindField } from './wind-field'

/**
 * Native MapLibre GL JS WebGL `CustomLayerInterface` living wind filament layer.
 *
 * Inserted directly below `STATION_HALO_LAYER` inside MapLibre's GPU render
 * pass so wind ribbons glide naturally *under* crisp station markers, clusters
 * and city labels with zero DOM sibling Canvas2D, zero `destination-out`
 * station hole-punching, and zero pan/zoom flicker.
 *
 * Compatible with both WebGL2 (MapLibre v5 default, isolated via dedicated VAO)
 * and WebGL1 contexts, and outputs premultiplied alpha matching MapLibre's
 * `gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)` blend state.
 */

export const WIND_GL_LAYER_ID = 'meteoml-layer-wind'

const VERTEX_SHADER = `
precision highp float;

attribute vec2 aPos;
attribute vec2 aNext;
attribute float aSide;
attribute float aTailT;
attribute float aSpeedT;
attribute float aLife;

uniform mat4 uMatrix;
uniform vec2 uViewport;
uniform float uPixelRatio;
uniform float uElevationZ;

varying float vSide;
varying float vTailT;
varying float vSpeedT;
varying float vLife;

void main() {
  vec4 clipPos = uMatrix * vec4(aPos, uElevationZ, 1.0);
  vec4 clipNext = uMatrix * vec4(aNext, uElevationZ, 1.0);

  vec2 ndcPos = clipPos.xy / max(abs(clipPos.w), 1e-6);
  vec2 ndcNext = clipNext.xy / max(abs(clipNext.w), 1e-6);
  vec2 dir = (ndcNext - ndcPos) * uViewport;
  float len = length(dir);
  vec2 perp = len > 1e-4 ? vec2(-dir.y, dir.x) / len : vec2(0.0);

  /* Subtle directional taper: slender tail (0.55 px) to crisp leading head (1.2 px). */
  float halfWidth = mix(0.55, 1.2, aTailT) * uPixelRatio;
  vec2 offsetNdc = (perp * aSide * halfWidth * 2.0) / max(uViewport, vec2(1.0));
  clipPos.xy += offsetNdc * clipPos.w;

  gl_Position = clipPos;
  vSide = aSide;
  vTailT = aTailT;
  vSpeedT = aSpeedT;
  vLife = aLife;
}
`

const FRAGMENT_SHADER = `
precision mediump float;

uniform vec3 uRamp0;
uniform vec3 uRamp1;
uniform vec3 uRamp2;
uniform vec3 uRamp3;
uniform float uOpacity;
uniform float uIsDark;

varying float vSide;
varying float vTailT;
varying float vSpeedT;
varying float vLife;

vec3 sampleRamp(float t) {
  float s = clamp(t, 0.0, 1.0) * 3.0;
  if (s < 1.0) return mix(uRamp0, uRamp1, s);
  if (s < 2.0) return mix(uRamp1, uRamp2, s - 1.0);
  return mix(uRamp2, uRamp3, s - 2.0);
}

void main() {
  /* Analytical sub-pixel anti-aliasing across the ribbon cross-section. */
  float edge = 1.0 - smoothstep(0.32, 1.0, abs(vSide));
  float t = clamp(vTailT, 0.0, 1.0);
  float tail = t * sqrt(t);
  float alpha = edge * tail * vLife * uOpacity;
  if (alpha < 0.004) discard;

  vec3 base = sampleRamp(vSpeedT);
  /* Subtle leading directional accent without neon glow. */
  float tip = smoothstep(0.86, 1.0, vTailT) * 0.16;
  vec3 tint = uIsDark > 0.5 ? vec3(1.0) : vec3(0.05, 0.12, 0.2);
  vec3 color = mix(base, tint, tip);

  /* Premultiplied alpha required by MapLibre's ONE / ONE_MINUS_SRC_ALPHA blend state. */
  gl_FragColor = vec4(color * alpha, alpha);
}
`

function compileShader(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader | null {
  const shader = gl.createShader(type)
  if (!shader) return null
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader)
    return null
  }
  return shader
}

function isWebGL2(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
): gl is WebGL2RenderingContext {
  return typeof (gl as WebGL2RenderingContext).createVertexArray === 'function'
}

function extractMainMatrix(
  options: CustomRenderMethodInput | ArrayLike<number>,
  out: Float32Array,
): Float32Array | null {
  const source =
    (options as CustomRenderMethodInput)?.defaultProjectionData?.mainMatrix ??
    (options as CustomRenderMethodInput)?.modelViewProjectionMatrix ??
    (typeof (options as ArrayLike<number>)?.length === 'number'
      ? (options as ArrayLike<number>)
      : null)
  if (!source || source.length < 16) return null
  for (let i = 0; i < 16; i += 1) out[i] = source[i]
  return out
}

export interface WindGlLayerOptions {
  id?: string
  particleCount?: number
  visible?: boolean
  opacity?: number
  ramp?: readonly RgbTuple[]
  isDark?: boolean
  animated?: boolean
}

const DEFAULT_RAMP: readonly RgbTuple[] = [
  [0.2, 0.267, 0.373],
  [0.169, 0.31, 0.424],
  [0.09, 0.298, 0.424],
  [0.031, 0.247, 0.349],
]

const EARTH_CIRCUMFERENCE_M = 40_075_016.68557849

function metersToMercatorZ(meters: number, latDeg: number): number {
  const cosLat = Math.max(0.15, Math.cos((latDeg * Math.PI) / 180))
  return meters / (EARTH_CIRCUMFERENCE_M * cosLat)
}

export class WindGlLayer implements CustomLayerInterface {
  readonly id: string
  readonly type = 'custom' as const
  readonly renderingMode = '3d' as const

  private map: maplibregl.Map | null = null
  private program: WebGLProgram | null = null
  private vbo: WebGLBuffer | null = null
  private ibo: WebGLBuffer | null = null
  private vao: WebGLVertexArrayObject | null = null
  private supported = true

  private aPos = -1
  private aNext = -1
  private aSide = -1
  private aTailT = -1
  private aSpeedT = -1
  private aLife = -1

  private uMatrix: WebGLUniformLocation | null = null
  private uViewport: WebGLUniformLocation | null = null
  private uPixelRatio: WebGLUniformLocation | null = null
  private uElevationZ: WebGLUniformLocation | null = null
  private uRamp0: WebGLUniformLocation | null = null
  private uRamp1: WebGLUniformLocation | null = null
  private uRamp2: WebGLUniformLocation | null = null
  private uRamp3: WebGLUniformLocation | null = null
  private uOpacity: WebGLUniformLocation | null = null
  private uIsDark: WebGLUniformLocation | null = null

  private readonly engine: WindAdvectionEngine
  private readonly vertexData: Float32Array
  private readonly matrixScratch = new Float32Array(16)
  private readonly viewportBounds: WindBounds = { west: -9.5, south: 35.5, east: 4, north: 44 }

  private field: WindField | null = null
  private urbanGrid: UrbanWindGrid | null = null
  private urbanDeflection = true
  private visible: boolean
  private opacity: number
  private ramp: readonly RgbTuple[]
  private isDark: boolean
  private animated: boolean
  private staticDirty = true
  private activeSegments = 0
  private lastTimestamp = 0
  private elapsedSec = 0

  constructor(options: WindGlLayerOptions = {}) {
    this.id = options.id ?? WIND_GL_LAYER_ID
    const count = options.particleCount ?? 550
    this.engine = new WindAdvectionEngine(count, TRAIL_LEN)
    this.vertexData = new Float32Array(this.engine.maxVertices * FLOATS_PER_VERTEX)
    this.visible = options.visible ?? true
    this.opacity = options.opacity ?? 0.6
    this.ramp = options.ramp && options.ramp.length >= 4 ? options.ramp : DEFAULT_RAMP
    this.isDark = options.isDark ?? false
    this.animated = options.animated ?? true
  }

  setField(field: WindField | null): void {
    this.field = field
    this.staticDirty = true
    this.lastTimestamp = 0
    if (field && this.animated) {
      const zoom = this.map?.getZoom?.() ?? 5.2
      this.engine.reset(
        field,
        this.readViewport(),
        Math.random,
        this.urbanDeflection ? this.urbanGrid : null,
        zoom,
      )
    }
    this.map?.triggerRepaint?.()
  }

  setUrbanGrid(grid: UrbanWindGrid | null): void {
    this.urbanGrid = grid
    this.staticDirty = true
    this.map?.triggerRepaint?.()
  }

  setUrbanDeflection(enabled: boolean): void {
    if (this.urbanDeflection === enabled) return
    this.urbanDeflection = enabled
    this.staticDirty = true
    this.map?.triggerRepaint?.()
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return
    this.visible = visible
    this.lastTimestamp = 0
    if (visible && this.field && !this.animated) this.staticDirty = true
    this.map?.triggerRepaint?.()
  }

  setOpacity(opacity: number): void {
    const clamped = Math.max(0, Math.min(1, opacity))
    if (this.opacity === clamped) return
    this.opacity = clamped
    this.map?.triggerRepaint?.()
  }

  setRamp(ramp: readonly RgbTuple[], isDark: boolean): void {
    this.ramp = ramp.length >= 4 ? ramp : DEFAULT_RAMP
    this.isDark = isDark
    this.map?.triggerRepaint?.()
  }

  setAnimated(animated: boolean): void {
    if (this.animated === animated) return
    this.animated = animated
    this.lastTimestamp = 0
    this.staticDirty = true
    if (animated && this.field) {
      this.engine.reset(this.field, this.readViewport())
    }
    this.map?.triggerRepaint?.()
  }

  private readViewport(): WindBounds | null {
    const bounds = this.map?.getBounds?.()
    if (!bounds) return null
    const west = bounds.getWest()
    const south = bounds.getSouth()
    const east = bounds.getEast()
    const north = bounds.getNorth()
    if (![west, south, east, north].every(Number.isFinite)) return null
    this.viewportBounds.west = west
    this.viewportBounds.south = south
    this.viewportBounds.east = east
    this.viewportBounds.north = north
    return this.viewportBounds
  }

  onAdd(map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    this.map = map
    this.lastTimestamp = 0
    this.staticDirty = true

    if (!gl || typeof gl.createProgram !== 'function') {
      this.supported = false
      return
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER)
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER)
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs)
      if (fs) gl.deleteShader(fs)
      this.supported = false
      return
    }

    const program = gl.createProgram()
    if (!program) {
      gl.deleteShader(vs)
      gl.deleteShader(fs)
      this.supported = false
      return
    }
    gl.attachShader(program, vs)
    gl.attachShader(program, fs)
    gl.linkProgram(program)
    gl.deleteShader(vs)
    gl.deleteShader(fs)

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program)
      this.supported = false
      return
    }

    this.program = program
    this.aPos = gl.getAttribLocation(program, 'aPos')
    this.aNext = gl.getAttribLocation(program, 'aNext')
    this.aSide = gl.getAttribLocation(program, 'aSide')
    this.aTailT = gl.getAttribLocation(program, 'aTailT')
    this.aSpeedT = gl.getAttribLocation(program, 'aSpeedT')
    this.aLife = gl.getAttribLocation(program, 'aLife')

    this.uMatrix = gl.getUniformLocation(program, 'uMatrix')
    this.uViewport = gl.getUniformLocation(program, 'uViewport')
    this.uPixelRatio = gl.getUniformLocation(program, 'uPixelRatio')
    this.uElevationZ = gl.getUniformLocation(program, 'uElevationZ')
    this.uRamp0 = gl.getUniformLocation(program, 'uRamp0')
    this.uRamp1 = gl.getUniformLocation(program, 'uRamp1')
    this.uRamp2 = gl.getUniformLocation(program, 'uRamp2')
    this.uRamp3 = gl.getUniformLocation(program, 'uRamp3')
    this.uOpacity = gl.getUniformLocation(program, 'uOpacity')
    this.uIsDark = gl.getUniformLocation(program, 'uIsDark')

    const vbo = gl.createBuffer()
    const ibo = gl.createBuffer()
    if (!vbo || !ibo) {
      if (vbo) gl.deleteBuffer(vbo)
      if (ibo) gl.deleteBuffer(ibo)
      gl.deleteProgram(program)
      this.program = null
      this.supported = false
      return
    }

    this.vbo = vbo
    this.ibo = ibo

    const vao = isWebGL2(gl) ? gl.createVertexArray() : null
    this.vao = vao
    if (vao && isWebGL2(gl)) gl.bindVertexArray(vao)

    const streamUsage = typeof gl.STREAM_DRAW === 'number' ? gl.STREAM_DRAW : gl.DYNAMIC_DRAW
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
    gl.bufferData(gl.ARRAY_BUFFER, this.vertexData.byteLength, streamUsage)

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo)
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.engine.buildIndexBuffer(), gl.STATIC_DRAW)

    this.bindAttributes(gl)

    if (vao && isWebGL2(gl)) gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)

    if (this.field) {
      if (this.animated) this.engine.reset(this.field, this.readViewport())
      else this.staticDirty = true
    }
  }

  private bindAttributes(gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    const stride = FLOATS_PER_VERTEX * 4
    const bind = (loc: number, size: number, floatOffset: number) => {
      if (loc < 0) return
      gl.enableVertexAttribArray(loc)
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, floatOffset * 4)
    }
    bind(this.aPos, 2, 0)
    bind(this.aNext, 2, 2)
    bind(this.aSide, 1, 4)
    bind(this.aTailT, 1, 5)
    bind(this.aSpeedT, 1, 6)
    bind(this.aLife, 1, 7)
  }

  private unbindAttributes(gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    for (const loc of [this.aPos, this.aNext, this.aSide, this.aTailT, this.aSpeedT, this.aLife]) {
      if (loc >= 0) gl.disableVertexAttribArray(loc)
    }
  }

  render(gl: WebGLRenderingContext | WebGL2RenderingContext, options: CustomRenderMethodInput): void {
    if (!this.supported || !this.visible || this.opacity <= 0.002) return
    if (!this.program || !this.vbo || !this.ibo || !this.field || !this.map) return

    /* Smooth pitch fade between 55° and 68° instead of abrupt pop-out at 60°. */
    const pitch = this.map.getPitch?.() ?? 0
    if (pitch >= 68) return
    const pitchFade = pitch <= 55 ? 1 : 1 - (pitch - 55) / 13

    const matrix = extractMainMatrix(options, this.matrixScratch)
    if (!matrix) return

    const zoom = this.map.getZoom?.() ?? 5.1
    const viewport = this.readViewport()
    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'
    const moving = Boolean(this.map.isMoving?.())
    const activeUrban = this.urbanDeflection ? this.urbanGrid : null
    const urbanWeight = activeUrban?.active ? urbanBlendWeight(zoom) : 0

    let needsUpload = false
    if (this.animated && !hidden) {
      /* Freeze RK2 advection & VBO upload while panning/zooming so dragging stays locked at 60fps:
         existing Mercator-locked ribbons redraw at 0.0 ms CPU cost with the updated uMatrix. */
      if (!moving || this.activeSegments === 0) {
        const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
        const dt =
          this.lastTimestamp > 0
            ? Math.min(0.033, Math.max(0.004, (now - this.lastTimestamp) / 1000))
            : 1 / 60
        this.lastTimestamp = now
        this.elapsedSec += dt
        this.engine.step(this.field, dt, zoom, viewport, Math.random, activeUrban, this.elapsedSec)
        this.activeSegments = this.engine.packRibbonVertices(this.vertexData)
        needsUpload = true
      } else {
        this.lastTimestamp = 0
      }
    } else if (hidden) {
      this.lastTimestamp = 0
    } else if (this.staticDirty) {
      this.engine.preintegrateStatic(this.field, zoom, viewport, activeUrban)
      this.activeSegments = this.engine.packRibbonVertices(this.vertexData)
      this.staticDirty = false
      needsUpload = true
    }

    if (this.activeSegments === 0) return

    gl.useProgram(this.program)

    const streamUsage = typeof gl.STREAM_DRAW === 'number' ? gl.STREAM_DRAW : gl.DYNAMIC_DRAW
    if (this.vao && isWebGL2(gl)) {
      gl.bindVertexArray(this.vao)
      if (needsUpload) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo)
        /* Orphan in-flight GPU VBO before streaming fresh ribbon vertices (eliminates pipeline sync stalls). */
        gl.bufferData(gl.ARRAY_BUFFER, this.vertexData.byteLength, streamUsage)
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          0,
          this.vertexData.subarray(0, this.activeSegments * 4 * FLOATS_PER_VERTEX),
        )
      }
    } else {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo)
      if (needsUpload) {
        gl.bufferData(gl.ARRAY_BUFFER, this.vertexData.byteLength, streamUsage)
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          0,
          this.vertexData.subarray(0, this.activeSegments * 4 * FLOATS_PER_VERTEX),
        )
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo)
      this.bindAttributes(gl)
    }

    const canvas = gl.canvas as HTMLCanvasElement
    const vw = canvas?.width || 800
    const vh = canvas?.height || 600
    const dpr = Math.min(
      2,
      this.map.getPixelRatio?.() ??
        (typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1),
    )
    const centerLat = this.map.getCenter?.()?.lat ?? 40
    const use3dOcclusion = zoom >= 13
    const elevationZ = use3dOcclusion
      ? metersToMercatorZ(10 * Math.max(0.25, urbanWeight), centerLat)
      : 0

    gl.uniformMatrix4fv(this.uMatrix, false, matrix)
    gl.uniform2f(this.uViewport, vw, vh)
    gl.uniform1f(this.uPixelRatio, dpr)
    gl.uniform1f(this.uElevationZ, elevationZ)
    gl.uniform3f(this.uRamp0, this.ramp[0][0], this.ramp[0][1], this.ramp[0][2])
    gl.uniform3f(this.uRamp1, this.ramp[1][0], this.ramp[1][1], this.ramp[1][2])
    gl.uniform3f(this.uRamp2, this.ramp[2][0], this.ramp[2][1], this.ramp[2][2])
    gl.uniform3f(this.uRamp3, this.ramp[3][0], this.ramp[3][1], this.ramp[3][2])
    gl.uniform1f(this.uOpacity, this.opacity * pitchFade)
    gl.uniform1f(this.uIsDark, this.isDark ? 1 : 0)

    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)

    /* Share MapLibre v5's 3D depth buffer at urban zoom so foreground 3D buildings
       occlude wind streamlines weaving behind them, without translucent ribbons
       occluding each other (`depthMask(false)`). */
    if (use3dOcclusion) {
      if (typeof gl.DEPTH_TEST === 'number') gl.enable(gl.DEPTH_TEST)
      if (typeof gl.depthFunc === 'function' && typeof gl.LEQUAL === 'number') {
        gl.depthFunc(gl.LEQUAL)
      }
      if (typeof gl.depthMask === 'function') gl.depthMask(false)
    } else if (typeof gl.disable === 'function' && typeof gl.DEPTH_TEST === 'number') {
      gl.disable(gl.DEPTH_TEST)
    }

    gl.drawElements(gl.TRIANGLES, this.activeSegments * 6, gl.UNSIGNED_SHORT, 0)

    if (use3dOcclusion && typeof gl.depthMask === 'function') {
      gl.depthMask(true)
    }

    if (this.vao && isWebGL2(gl)) {
      gl.bindVertexArray(null)
    } else {
      this.unbindAttributes(gl)
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null)
  }

  onRemove(_map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (this.vao && isWebGL2(gl)) gl.deleteVertexArray(this.vao)
    if (this.vbo) gl.deleteBuffer(this.vbo)
    if (this.ibo) gl.deleteBuffer(this.ibo)
    if (this.program) gl.deleteProgram(this.program)
    this.vao = null
    this.vbo = null
    this.ibo = null
    this.program = null
    this.map = null
    this.lastTimestamp = 0
  }
}
