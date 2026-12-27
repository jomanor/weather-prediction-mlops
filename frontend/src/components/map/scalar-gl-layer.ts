import type maplibregl from 'maplibre-gl'
import type { CustomLayerInterface, CustomRenderMethodInput } from 'maplibre-gl'

import type { RgbTuple } from '@/lib/ramps'

import type { ScalarField } from './spatial-field'
import { latToMercatorY, lonToMercatorX } from './wind-advection'

/**
 * Reusable MapLibre GL JS WebGL `CustomLayerInterface` continuous scalar
 * surface renderer, powering both:
 *
 * - **`thermal`** — continuous Plasma temperature surface (°C)
 * - **`ml-skill`** — diverging forecast residual / MAE skill surface with
 *   smooth 220 ms GPU crossfade when switching forecast horizons (`+1h..+24h`)
 *
 * Uses exact inverse Web Mercator latitude mapping in the fragment shader so
 * Iberian and Canary Islands observations stay sub-pixel aligned with vector
 * contours and station pins across pan, zoom, rotation and 3D pitch.
 */

const VERTEX_SHADER = `
precision highp float;

attribute vec2 aMerc;
uniform mat4 uMatrix;
varying vec2 vMerc;

void main() {
  vMerc = aMerc;
  gl_Position = uMatrix * vec4(aMerc, 0.0, 1.0);
}
`

const FRAGMENT_SHADER = `
precision highp float;

uniform sampler2D uFieldTex;
uniform vec4 uBounds;     // (west, south, east, north) in degrees
uniform vec2 uGridSize;   // (cols, rows)
uniform vec3 uStop0;
uniform vec3 uStop1;
uniform vec3 uStop2;
uniform vec3 uStop3;
uniform vec3 uStop4;
uniform vec3 uStop5;
uniform vec3 uStop6;
uniform float uOpacity;
uniform float uBlend;
uniform float uDiverging;
uniform float uNeutralDeadband;

varying vec2 vMerc;

vec3 sampleRamp7(float t) {
  float s = clamp(t, 0.0, 1.0) * 6.0;
  if (s < 1.0) return mix(uStop0, uStop1, s);
  if (s < 2.0) return mix(uStop1, uStop2, s - 1.0);
  if (s < 3.0) return mix(uStop2, uStop3, s - 2.0);
  if (s < 4.0) return mix(uStop3, uStop4, s - 3.0);
  if (s < 5.0) return mix(uStop4, uStop5, s - 4.0);
  return mix(uStop5, uStop6, s - 5.0);
}

void main() {
  float lon = vMerc.x * 360.0 - 180.0;
  float lat = degrees(2.0 * atan(exp(3.14159265359 * (1.0 - 2.0 * vMerc.y))) - 1.57079632679);

  float u = (lon - uBounds.x) / max(uBounds.z - uBounds.x, 1e-5);
  float v = (lat - uBounds.y) / max(uBounds.w - uBounds.y, 1e-5);
  if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) discard;

  /* Align bilinear texel centres exactly to grid cell centres (0..cols-1). */
  vec2 uv = vec2(
    (u * (uGridSize.x - 1.0) + 0.5) / uGridSize.x,
    (v * (uGridSize.y - 1.0) + 0.5) / uGridSize.y
  );

  vec4 texel = texture2D(uFieldTex, uv);
  float val = mix(texel.b, texel.r, uBlend);
  float conf = mix(texel.a, texel.g, uBlend);

  float supportFade = smoothstep(0.05, 0.85, conf);
  float edgeFade =
    smoothstep(0.0, 0.12, min(u, 1.0 - u)) *
    smoothstep(0.0, 0.12, min(v, 1.0 - v));
  float alpha = supportFade * edgeFade * uOpacity;

  if (uDiverging > 0.5) {
    /* Diverging surfaces stay transparently still inside the neutral band around 0. */
    float distFromZero = abs(val - 0.5) * 2.0;
    float divergenceFade = smoothstep(uNeutralDeadband, min(1.0, uNeutralDeadband + 0.35), distFromZero);
    alpha *= divergenceFade;
  }

  if (alpha < 0.004) discard;

  vec3 color = sampleRamp7(val);
  /* Premultiplied alpha matching MapLibre's ONE / ONE_MINUS_SRC_ALPHA blend state. */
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

function encodeNormalized(value: number, min: number, max: number): number {
  if (!(max > min)) return 128
  const t = Math.max(0, Math.min(1, (value - min) / (max - min)))
  return Math.round(t * 255)
}

export interface ScalarGlLayerOptions {
  id: string
  domain: readonly [number, number]
  stops: readonly RgbTuple[]
  visible?: boolean
  opacity?: number
  diverging?: boolean
  /** Fraction of half-domain treated as transparent neutral (default 0.08). */
  neutralDeadband?: number
  /** Smooth crossfade duration in ms when field updates (default 220). */
  transitionMs?: number
}

const FALLBACK_STOPS: readonly RgbTuple[] = [
  [0.05, 0.03, 0.53],
  [0.33, 0.01, 0.64],
  [0.55, 0.04, 0.65],
  [0.72, 0.22, 0.47],
  [0.87, 0.39, 0.35],
  [0.98, 0.56, 0.21],
  [0.94, 0.98, 0.13],
]

export class ScalarGlLayer implements CustomLayerInterface {
  readonly id: string
  readonly type = 'custom' as const
  readonly renderingMode = '2d' as const

  private map: maplibregl.Map | null = null
  private program: WebGLProgram | null = null
  private vbo: WebGLBuffer | null = null
  private vao: WebGLVertexArrayObject | null = null
  private texture: WebGLTexture | null = null
  private supported = true

  private aMerc = -1
  private uMatrix: WebGLUniformLocation | null = null
  private uFieldTex: WebGLUniformLocation | null = null
  private uBounds: WebGLUniformLocation | null = null
  private uGridSize: WebGLUniformLocation | null = null
  private uStops: Array<WebGLUniformLocation | null> = []
  private uOpacity: WebGLUniformLocation | null = null
  private uBlend: WebGLUniformLocation | null = null
  private uDiverging: WebGLUniformLocation | null = null
  private uNeutralDeadband: WebGLUniformLocation | null = null

  private field: ScalarField | null = null
  private domain: readonly [number, number]
  private stops: readonly RgbTuple[]
  private visible: boolean
  private opacity: number
  private diverging: boolean
  private neutralDeadband: number
  private transitionMs: number
  private animateTransitions = true

  private texPixels: Uint8Array | null = null
  private texCols = 0
  private texRows = 0
  private texDirty = false
  private quadDirty = false
  private blendStartMs = 0
  private blendProgress = 1

  private readonly quadVerts = new Float32Array(12)
  private readonly matrixScratch = new Float32Array(16)

  constructor(options: ScalarGlLayerOptions) {
    this.id = options.id
    this.domain = options.domain
    this.stops = options.stops.length >= 7 ? options.stops : FALLBACK_STOPS
    this.visible = options.visible ?? false
    this.opacity = options.opacity ?? 0.45
    this.diverging = options.diverging ?? false
    this.neutralDeadband = options.neutralDeadband ?? 0.08
    this.transitionMs = options.transitionMs ?? 220
  }

  setField(
    field: ScalarField | null,
    domain: readonly [number, number] = this.domain,
    crossfade = true,
  ): void {
    const previousField = this.field
    const previousPixels = this.texPixels
    const sameGrid =
      Boolean(field) &&
      Boolean(previousField) &&
      Boolean(previousPixels) &&
      field!.cols === this.texCols &&
      field!.rows === this.texRows

    this.field = field
    this.domain = domain

    if (!field || field.stationCount === 0) {
      this.texPixels = null
      this.texDirty = false
      this.map?.triggerRepaint?.()
      return
    }

    const count = field.cols * field.rows
    const nextPixels = new Uint8Array(count * 4)
    const [min, max] = domain

    for (let i = 0; i < count; i += 1) {
      const r = encodeNormalized(field.values[i], min, max)
      const g = Math.round(Math.max(0, Math.min(1, field.confidence[i])) * 255)
      nextPixels[i * 4] = r
      nextPixels[i * 4 + 1] = g
      if (sameGrid && previousPixels && crossfade && this.animateTransitions) {
        /* Copy prior RG into BA so the GPU smoothly crossfades in fragment shader. */
        nextPixels[i * 4 + 2] = previousPixels[i * 4]
        nextPixels[i * 4 + 3] = previousPixels[i * 4 + 1]
      } else {
        nextPixels[i * 4 + 2] = r
        nextPixels[i * 4 + 3] = g
      }
    }

    this.texPixels = nextPixels
    this.texCols = field.cols
    this.texRows = field.rows
    this.texDirty = true
    this.quadDirty = true

    if (sameGrid && crossfade && this.animateTransitions && this.transitionMs > 0) {
      this.blendStartMs = typeof performance !== 'undefined' ? performance.now() : Date.now()
      this.blendProgress = 0
    } else {
      this.blendProgress = 1
    }

    this.map?.triggerRepaint?.()
  }

  setStyle(stops: readonly RgbTuple[], diverging = this.diverging): void {
    this.stops = stops.length >= 7 ? stops : FALLBACK_STOPS
    this.diverging = diverging
    this.map?.triggerRepaint?.()
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return
    this.visible = visible
    this.map?.triggerRepaint?.()
  }

  setOpacity(opacity: number): void {
    const clamped = Math.max(0, Math.min(1, opacity))
    if (this.opacity === clamped) return
    this.opacity = clamped
    this.map?.triggerRepaint?.()
  }

  setAnimated(animated: boolean): void {
    this.animateTransitions = animated
    if (!animated) this.blendProgress = 1
  }

  onAdd(map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    this.map = map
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
    this.aMerc = gl.getAttribLocation(program, 'aMerc')
    this.uMatrix = gl.getUniformLocation(program, 'uMatrix')
    this.uFieldTex = gl.getUniformLocation(program, 'uFieldTex')
    this.uBounds = gl.getUniformLocation(program, 'uBounds')
    this.uGridSize = gl.getUniformLocation(program, 'uGridSize')
    this.uStops = Array.from({ length: 7 }, (_, idx) =>
      gl.getUniformLocation(program, `uStop${idx}`),
    )
    this.uOpacity = gl.getUniformLocation(program, 'uOpacity')
    this.uBlend = gl.getUniformLocation(program, 'uBlend')
    this.uDiverging = gl.getUniformLocation(program, 'uDiverging')
    this.uNeutralDeadband = gl.getUniformLocation(program, 'uNeutralDeadband')

    const vbo = gl.createBuffer()
    const texture = gl.createTexture()
    if (!vbo || !texture) {
      if (vbo) gl.deleteBuffer(vbo)
      if (texture) gl.deleteTexture(texture)
      gl.deleteProgram(program)
      this.program = null
      this.supported = false
      return
    }

    this.vbo = vbo
    this.texture = texture

    const vao = isWebGL2(gl) ? gl.createVertexArray() : null
    this.vao = vao
    if (vao && isWebGL2(gl)) gl.bindVertexArray(vao)

    gl.bindBuffer(gl.ARRAY_BUFFER, vbo)
    gl.bufferData(gl.ARRAY_BUFFER, this.quadVerts.byteLength, gl.DYNAMIC_DRAW)
    if (this.aMerc >= 0) {
      gl.enableVertexAttribArray(this.aMerc)
      gl.vertexAttribPointer(this.aMerc, 2, gl.FLOAT, false, 0, 0)
    }
    if (vao && isWebGL2(gl)) gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)

    gl.bindTexture(gl.TEXTURE_2D, texture)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.bindTexture(gl.TEXTURE_2D, null)

    if (this.texPixels) {
      this.texDirty = true
      this.quadDirty = true
    }
  }

  private uploadQuad(gl: WebGLRenderingContext | WebGL2RenderingContext, field: ScalarField): void {
    const x0 = lonToMercatorX(field.bounds.west)
    const x1 = lonToMercatorX(field.bounds.east)
    const yTop = latToMercatorY(field.bounds.north)
    const yBot = latToMercatorY(field.bounds.south)

    this.quadVerts[0] = x0
    this.quadVerts[1] = yBot
    this.quadVerts[2] = x1
    this.quadVerts[3] = yBot
    this.quadVerts[4] = x0
    this.quadVerts[5] = yTop
    this.quadVerts[6] = x0
    this.quadVerts[7] = yTop
    this.quadVerts[8] = x1
    this.quadVerts[9] = yBot
    this.quadVerts[10] = x1
    this.quadVerts[11] = yTop

    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.quadVerts)
    this.quadDirty = false
  }

  render(gl: WebGLRenderingContext | WebGL2RenderingContext, options: CustomRenderMethodInput): void {
    if (!this.supported || !this.visible || this.opacity <= 0.002) return
    if (!this.program || !this.vbo || !this.texture || !this.field || !this.texPixels) return

    const matrix = extractMainMatrix(options, this.matrixScratch)
    if (!matrix) return

    let animatingBlend = false
    if (this.blendProgress < 1 && this.animateTransitions && this.transitionMs > 0) {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      const raw = Math.max(0, Math.min(1, (now - this.blendStartMs) / this.transitionMs))
      /* Smooth cubic ease-out for horizon crossfades. */
      this.blendProgress = 1 - Math.pow(1 - raw, 3)
      if (raw < 1) animatingBlend = true
      else this.blendProgress = 1
    } else {
      this.blendProgress = 1
    }

    gl.useProgram(this.program)

    if (this.vao && isWebGL2(gl)) {
      gl.bindVertexArray(this.vao)
      if (this.quadDirty) this.uploadQuad(gl, this.field)
    } else {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo)
      if (this.quadDirty) this.uploadQuad(gl, this.field)
      if (this.aMerc >= 0) {
        gl.enableVertexAttribArray(this.aMerc)
        gl.vertexAttribPointer(this.aMerc, 2, gl.FLOAT, false, 0, 0)
      }
    }

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, this.texture)
    if (this.texDirty) {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        this.texCols,
        this.texRows,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        this.texPixels,
      )
      this.texDirty = false
    }

    gl.uniformMatrix4fv(this.uMatrix, false, matrix)
    gl.uniform1i(this.uFieldTex, 0)
    gl.uniform4f(
      this.uBounds,
      this.field.bounds.west,
      this.field.bounds.south,
      this.field.bounds.east,
      this.field.bounds.north,
    )
    gl.uniform2f(this.uGridSize, this.texCols, this.texRows)
    for (let i = 0; i < 7; i += 1) {
      const stop = this.stops[i]
      gl.uniform3f(this.uStops[i], stop[0], stop[1], stop[2])
    }
    gl.uniform1f(this.uOpacity, this.opacity)
    gl.uniform1f(this.uBlend, this.blendProgress)
    gl.uniform1f(this.uDiverging, this.diverging ? 1 : 0)
    gl.uniform1f(this.uNeutralDeadband, this.neutralDeadband)

    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.drawArrays(gl.TRIANGLES, 0, 6)

    if (this.vao && isWebGL2(gl)) {
      gl.bindVertexArray(null)
    } else if (this.aMerc >= 0) {
      gl.disableVertexAttribArray(this.aMerc)
    }
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)

    if (animatingBlend) {
      this.map?.triggerRepaint?.()
    }
  }

  onRemove(_map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (this.vao && isWebGL2(gl)) gl.deleteVertexArray(this.vao)
    if (this.vbo) gl.deleteBuffer(this.vbo)
    if (this.texture) gl.deleteTexture(this.texture)
    if (this.program) gl.deleteProgram(this.program)
    this.vao = null
    this.vbo = null
    this.texture = null
    this.program = null
    this.map = null
  }
}
