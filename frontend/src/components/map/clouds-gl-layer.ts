import type maplibregl from 'maplibre-gl'
import type { CustomLayerInterface, CustomRenderMethodInput } from 'maplibre-gl'

import { acquireSharedNoiseTexture, releaseSharedNoiseTexture } from './noise-texture'
import type { WeatherField } from './weather-field'
import { latToMercatorY, lonToMercatorX } from './wind-advection'

/**
 * Native MapLibre GL JS WebGL `CustomLayerInterface` volumetric cloud ceiling.
 *
 * - Renders soft volumetric clouds into a half-resolution (`0.5x` viewport)
 *   offscreen FBO with `gl.LINEAR` filtering and composites via a full-screen
 *   bilinear blit pass (4x lower fragment fill-rate + smoother cloud edges).
 * - Automatically recreates the FBO on viewport resize, cleans up all GL
 *   resources in `onRemove`, and falls back safely to direct draw if FBO APIs
 *   are unavailable or incomplete.
 * - Uses shared pre-baked `256x256` RGBA periodic FBM noise (`noise-texture.ts`)
 *   with 4 mipmapped lookups and external pacing via `MapAnimationPacer`.
 */

export const CLOUDS_GL_LAYER_ID = 'meteoml-layer-clouds'
/** Periodic wrap (450 exact 8 s flow cycles) to preserve float32 shader precision indefinitely. */
const CLOUD_TIME_WRAP_SEC = 3600
const CLOUD_FLOW_PERIOD = 8.0

const BLIT_QUAD_VERTS = new Float32Array([
  -1, -1, 1, -1, -1, 1,
  -1, 1, 1, -1, 1, 1,
])

const VERTEX_SHADER = `
precision highp float;

attribute vec2 aMerc;
uniform mat4 uMatrix;
uniform float uCloudAltZ;
varying vec2 vMerc;

void main() {
  vMerc = aMerc;
  gl_Position = uMatrix * vec4(aMerc, uCloudAltZ, 1.0);
}
`

const FRAGMENT_SHADER = `
precision highp float;

uniform sampler2D uAtmosTexA;
uniform sampler2D uWindTex;
uniform sampler2D uNoiseTex;
uniform vec4 uMercBounds;
uniform vec2 uGridSize;
uniform float uLatCurve;
uniform vec4 uLodParams;
uniform vec4 uFlowParams;
uniform vec4 uThemeParams;

varying vec2 vMerc;

void main() {
  float fu = (vMerc.x - uMercBounds.x) / max(uMercBounds.z - uMercBounds.x, 1e-6);
  float t  = (uMercBounds.w - vMerc.y) / max(uMercBounds.w - uMercBounds.y, 1e-6);
  if (fu < 0.0 || fu > 1.0 || t < 0.0 || t > 1.0) discard;
  float fv = clamp(t + uLatCurve * t * (1.0 - t), 0.0, 1.0);

  vec2 uv = vec2(
    (fu * (uGridSize.x - 1.0) + 0.5) / uGridSize.x,
    (fv * (uGridSize.y - 1.0) + 0.5) / uGridSize.y
  );

  vec4 atmosA = texture2D(uAtmosTexA, uv);
  float coverage = atmosA.g;
  float conf = smoothstep(0.05, 0.82, atmosA.a);
  if (coverage < 0.04 || conf < 0.01) discard;

  float edgeFade =
    smoothstep(0.0, 0.12, min(fu, 1.0 - fu)) *
    smoothstep(0.0, 0.12, min(fv, 1.0 - fv));

  vec2 windKmh = (texture2D(uWindTex, uv).rg - 0.5) * 120.0;
  vec2 driftDir = vec2(windKmh.x, -windKmh.y) * 0.000018 + vec2(0.00014, 0.00004);

  /* Dual-phase periodic flow-map crossfade (phase offsets precomputed on CPU). */
  vec2 worldP0 = vMerc - driftDir * uFlowParams.x;
  vec2 worldP1 = vMerc + vec2(0.037, 0.071) - driftDir * uFlowParams.y;

  float scaleA = uLodParams.x;
  float zFrac = uLodParams.y;
  float shadowOffset = uLodParams.z;
  float streetFade = uLodParams.w;

  /* 4 hardware-filtered mipmapped noise taps replacing 128 procedural hashes. */
  vec4 warpTap = texture2D(uNoiseTex, worldP0 * scaleA * 0.08);
  vec2 warp = vec2(warpTap.g, warpTap.a) - 0.5;
  vec4 c0 = texture2D(uNoiseTex, worldP0 * scaleA * 0.25 + warp * 0.14);
  vec4 c1 = texture2D(uNoiseTex, worldP1 * scaleA * 0.25 + warp * 0.14);
  float n0 = mix(c0.r, c0.b, zFrac * 0.65);
  float n1 = mix(c1.g, c1.b, zFrac * 0.65);
  float n  = mix(n0, n1, uFlowParams.z);
  float nOff = texture2D(
    uNoiseTex,
    (worldP0 - vec2(shadowOffset, shadowOffset * 1.15)) * scaleA * 0.25 + warp * 0.12
  ).r;

  float thresh = mix(0.76, 0.26, coverage);
  float density = smoothstep(thresh, thresh + 0.30, n);
  float shadowMask = smoothstep(thresh + 0.03, thresh + 0.34, nOff) * (1.0 - density * 0.7);
  float shade = clamp((n - nOff) * 2.1 + 0.55, 0.0, 1.0);

  float isDark = uThemeParams.y;
  vec3 crestCol = isDark > 0.5 ? vec3(0.78, 0.83, 0.90) : vec3(0.99, 0.995, 1.0);
  vec3 bellyCol = isDark > 0.5 ? vec3(0.32, 0.38, 0.48) : vec3(0.70, 0.76, 0.84);
  vec3 cloudCol = mix(bellyCol, crestCol, shade);
  vec3 shadowCol = isDark > 0.5 ? vec3(0.02, 0.03, 0.05) : vec3(0.24, 0.30, 0.38);

  float baseMask = conf * edgeFade * streetFade * uThemeParams.x;
  float cAlpha = density * (0.28 + 0.58 * coverage) * baseMask;
  float sAlpha = shadowMask * 0.22 * coverage * baseMask;

  float totalAlpha = clamp(cAlpha + sAlpha * (1.0 - cAlpha), 0.0, 0.86);
  if (totalAlpha < 0.004) discard;

  vec3 premul = cloudCol * cAlpha + shadowCol * sAlpha * (1.0 - cAlpha);
  gl_FragColor = vec4(premul, totalAlpha);
}
`

const BLIT_VERTEX_SHADER = `
precision highp float;

attribute vec2 aPos;
varying vec2 vTexUv;

void main() {
  vTexUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`

const BLIT_FRAGMENT_SHADER = `
precision highp float;

uniform sampler2D uCloudFboTex;
varying vec2 vTexUv;

void main() {
  vec4 col = texture2D(uCloudFboTex, vTexUv);
  if (col.a < 0.004) discard;
  gl_FragColor = col;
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

function linkProgram(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  vsSource: string,
  fsSource: string,
): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource)
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource)
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs)
    if (fs) gl.deleteShader(fs)
    return null
  }

  const program = gl.createProgram()
  if (!program) {
    gl.deleteShader(vs)
    gl.deleteShader(fs)
    return null
  }
  gl.attachShader(program, vs)
  gl.attachShader(program, fs)
  gl.linkProgram(program)
  gl.deleteShader(vs)
  gl.deleteShader(fs)

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program)
    return null
  }
  return program
}

function isWebGL2(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
): gl is WebGL2RenderingContext {
  return typeof (gl as WebGL2RenderingContext).createVertexArray === 'function'
}

function hasFboSupport(gl: WebGLRenderingContext | WebGL2RenderingContext): boolean {
  return (
    typeof gl.createFramebuffer === 'function' &&
    typeof gl.bindFramebuffer === 'function' &&
    typeof gl.framebufferTexture2D === 'function' &&
    typeof gl.checkFramebufferStatus === 'function' &&
    typeof gl.deleteFramebuffer === 'function' &&
    typeof gl.getParameter === 'function' &&
    typeof gl.viewport === 'function' &&
    typeof gl.clear === 'function' &&
    typeof gl.clearColor === 'function' &&
    typeof gl.disable === 'function' &&
    typeof gl.FRAMEBUFFER === 'number' &&
    typeof gl.COLOR_ATTACHMENT0 === 'number' &&
    typeof gl.FRAMEBUFFER_COMPLETE === 'number' &&
    typeof gl.FRAMEBUFFER_BINDING === 'number' &&
    typeof gl.VIEWPORT === 'number' &&
    typeof gl.COLOR_BUFFER_BIT === 'number'
  )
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

function configureLinearTexture(
  gl: WebGLRenderingContext | WebGL2RenderingContext,
  tex: WebGLTexture,
): void {
  gl.bindTexture(gl.TEXTURE_2D, tex)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
  gl.bindTexture(gl.TEXTURE_2D, null)
}

export interface CloudsGlLayerOptions {
  id?: string
  visible?: boolean
  opacity?: number
  isDark?: boolean
  animated?: boolean
}

export class CloudsGlLayer implements CustomLayerInterface {
  readonly id: string
  readonly type = 'custom' as const
  readonly renderingMode = '2d' as const

  private map: maplibregl.Map | null = null
  private program: WebGLProgram | null = null
  private vbo: WebGLBuffer | null = null
  private vao: WebGLVertexArrayObject | null = null
  private texA: WebGLTexture | null = null
  private windTex: WebGLTexture | null = null
  private noiseTex: WebGLTexture | null = null
  private supported = true

  /* Half-resolution offscreen FBO + bilinear blit pass (4x fill-rate savings). */
  private blitProgram: WebGLProgram | null = null
  private blitVbo: WebGLBuffer | null = null
  private blitVao: WebGLVertexArrayObject | null = null
  private aBlitPos = -1
  private uCloudFboTex: WebGLUniformLocation | null = null
  private fbo: WebGLFramebuffer | null = null
  private fboTex: WebGLTexture | null = null
  private fboWidth = 0
  private fboHeight = 0
  private fboFailed = false

  private aMerc = -1
  private uMatrix: WebGLUniformLocation | null = null
  private uCloudAltZ: WebGLUniformLocation | null = null
  private uAtmosTexA: WebGLUniformLocation | null = null
  private uWindTex: WebGLUniformLocation | null = null
  private uNoiseTex: WebGLUniformLocation | null = null
  private uMercBounds: WebGLUniformLocation | null = null
  private uGridSize: WebGLUniformLocation | null = null
  private uLatCurve: WebGLUniformLocation | null = null
  private uLodParams: WebGLUniformLocation | null = null
  private uFlowParams: WebGLUniformLocation | null = null
  private uThemeParams: WebGLUniformLocation | null = null

  private field: WeatherField | null = null
  private visible: boolean
  private opacity: number
  private isDark: boolean
  private animated: boolean
  private texDirty = false
  private quadDirty = false
  private lastTimestamp = 0
  private elapsedSec = 4.2

  private readonly quadVerts = new Float32Array(12)
  private readonly matrixScratch = new Float32Array(16)

  constructor(options: CloudsGlLayerOptions = {}) {
    this.id = options.id ?? CLOUDS_GL_LAYER_ID
    this.visible = options.visible ?? false
    this.opacity = options.opacity ?? 0.72
    this.isDark = options.isDark ?? false
    this.animated = options.animated ?? true
  }

  setField(field: WeatherField | null): void {
    this.field = field
    this.texDirty = Boolean(field && field.stationCount > 0)
    this.quadDirty = Boolean(field && field.stationCount > 0)
    this.map?.triggerRepaint?.()
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) return
    this.visible = visible
    this.lastTimestamp = 0
    this.map?.triggerRepaint?.()
  }

  setOpacity(opacity: number): void {
    const clamped = Math.max(0, Math.min(1, opacity))
    if (this.opacity === clamped) return
    this.opacity = clamped
    this.map?.triggerRepaint?.()
  }

  setDark(isDark: boolean): void {
    if (this.isDark === isDark) return
    this.isDark = isDark
    this.map?.triggerRepaint?.()
  }

  setAnimated(animated: boolean): void {
    if (this.animated === animated) return
    this.animated = animated
    this.lastTimestamp = 0
    if (!animated) this.elapsedSec = 4.2
    this.map?.triggerRepaint?.()
  }

  onAdd(map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    this.map = map
    this.supported = true
    this.fboFailed = false
    this.fboWidth = 0
    this.fboHeight = 0
    this.lastTimestamp = 0
    if (!gl || typeof gl.createProgram !== 'function') {
      this.supported = false
      return
    }

    const program = linkProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER)
    if (!program) {
      this.supported = false
      return
    }

    const vbo = gl.createBuffer()
    const texA = gl.createTexture()
    const windTex = gl.createTexture()
    const noiseTex = acquireSharedNoiseTexture(gl)
    if (!vbo || !texA || !windTex || !noiseTex) {
      if (vbo) gl.deleteBuffer(vbo)
      if (texA) gl.deleteTexture(texA)
      if (windTex) gl.deleteTexture(windTex)
      if (noiseTex) releaseSharedNoiseTexture(gl)
      gl.deleteProgram(program)
      this.supported = false
      return
    }

    this.program = program
    this.vbo = vbo
    this.texA = texA
    this.windTex = windTex
    this.noiseTex = noiseTex

    this.aMerc = gl.getAttribLocation(program, 'aMerc')
    this.uMatrix = gl.getUniformLocation(program, 'uMatrix')
    this.uCloudAltZ = gl.getUniformLocation(program, 'uCloudAltZ')
    this.uAtmosTexA = gl.getUniformLocation(program, 'uAtmosTexA')
    this.uWindTex = gl.getUniformLocation(program, 'uWindTex')
    this.uNoiseTex = gl.getUniformLocation(program, 'uNoiseTex')
    this.uMercBounds = gl.getUniformLocation(program, 'uMercBounds')
    this.uGridSize = gl.getUniformLocation(program, 'uGridSize')
    this.uLatCurve = gl.getUniformLocation(program, 'uLatCurve')
    this.uLodParams = gl.getUniformLocation(program, 'uLodParams')
    this.uFlowParams = gl.getUniformLocation(program, 'uFlowParams')
    this.uThemeParams = gl.getUniformLocation(program, 'uThemeParams')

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

    configureLinearTexture(gl, texA)
    configureLinearTexture(gl, windTex)

    /* Initialize optional half-res FBO blit pass when supported by the GL context. */
    if (hasFboSupport(gl)) {
      const blitProgram = linkProgram(gl, BLIT_VERTEX_SHADER, BLIT_FRAGMENT_SHADER)
      const blitVbo = blitProgram ? gl.createBuffer() : null
      if (blitProgram && blitVbo) {
        this.blitProgram = blitProgram
        this.blitVbo = blitVbo
        this.aBlitPos = gl.getAttribLocation(blitProgram, 'aPos')
        this.uCloudFboTex = gl.getUniformLocation(blitProgram, 'uCloudFboTex')

        const blitVao = isWebGL2(gl) ? gl.createVertexArray() : null
        this.blitVao = blitVao
        if (blitVao && isWebGL2(gl)) gl.bindVertexArray(blitVao)
        gl.bindBuffer(gl.ARRAY_BUFFER, blitVbo)
        gl.bufferData(
          gl.ARRAY_BUFFER,
          BLIT_QUAD_VERTS,
          typeof gl.STATIC_DRAW === 'number' ? gl.STATIC_DRAW : gl.DYNAMIC_DRAW,
        )
        if (this.aBlitPos >= 0) {
          gl.enableVertexAttribArray(this.aBlitPos)
          gl.vertexAttribPointer(this.aBlitPos, 2, gl.FLOAT, false, 0, 0)
        }
        if (blitVao && isWebGL2(gl)) gl.bindVertexArray(null)
        gl.bindBuffer(gl.ARRAY_BUFFER, null)
      } else {
        if (blitVbo) gl.deleteBuffer(blitVbo)
        if (blitProgram) gl.deleteProgram(blitProgram)
        this.fboFailed = true
      }
    }

    if (this.field && this.field.stationCount > 0) {
      this.texDirty = true
      this.quadDirty = true
    }
  }

  private ensureHalfResFbo(
    gl: WebGLRenderingContext | WebGL2RenderingContext,
    fullW: number,
    fullH: number,
    prevFbo: WebGLFramebuffer | null,
  ): boolean {
    if (this.fboFailed || !this.blitProgram || !this.blitVbo) return false
    const targetW = Math.max(1, Math.round(fullW * 0.5))
    const targetH = Math.max(1, Math.round(fullH * 0.5))
    if (this.fbo && this.fboTex && this.fboWidth === targetW && this.fboHeight === targetH) {
      return true
    }

    if (this.fbo) gl.deleteFramebuffer(this.fbo)
    if (this.fboTex) gl.deleteTexture(this.fboTex)
    this.fbo = null
    this.fboTex = null
    this.fboWidth = 0
    this.fboHeight = 0

    const fboTex = gl.createTexture()
    const fbo = gl.createFramebuffer()
    if (!fboTex || !fbo) {
      if (fboTex) gl.deleteTexture(fboTex)
      if (fbo) gl.deleteFramebuffer(fbo)
      this.fboFailed = true
      return false
    }

    gl.bindTexture(gl.TEXTURE_2D, fboTex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      targetW,
      targetH,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      null,
    )
    gl.bindTexture(gl.TEXTURE_2D, null)

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      fboTex,
      0,
    )
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
    gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo)

    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(fbo)
      gl.deleteTexture(fboTex)
      this.fboFailed = true
      return false
    }

    this.fbo = fbo
    this.fboTex = fboTex
    this.fboWidth = targetW
    this.fboHeight = targetH
    return true
  }

  private uploadQuad(gl: WebGLRenderingContext | WebGL2RenderingContext, field: WeatherField): void {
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
    if (
      !this.program ||
      !this.vbo ||
      !this.texA ||
      !this.windTex ||
      !this.noiseTex ||
      !this.field ||
      this.field.stationCount === 0 ||
      !this.field.hasClouds
    ) {
      return
    }

    const matrix = extractMainMatrix(options, this.matrixScratch)
    if (!matrix) return

    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'
    if (this.animated && !hidden) {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      const dt =
        this.lastTimestamp > 0
          ? Math.min(0.05, Math.max(0.004, (now - this.lastTimestamp) / 1000))
          : 1 / 60
      this.lastTimestamp = now
      this.elapsedSec = (this.elapsedSec + dt) % CLOUD_TIME_WRAP_SEC
    } else if (hidden) {
      this.lastTimestamp = 0
    } else {
      this.elapsedSec = 4.2
    }

    /* Prepare half-res offscreen FBO before binding cloud pass textures. */
    let useHalfRes = false
    let prevFbo: WebGLFramebuffer | null = null
    let vpX = 0
    let vpY = 0
    let vpW = 0
    let vpH = 0
    if (!this.fboFailed && this.blitProgram && this.blitVbo && hasFboSupport(gl)) {
      const vp = gl.getParameter(gl.VIEWPORT) as ArrayLike<number> | null
      if (vp && vp.length >= 4 && vp[2] > 1 && vp[3] > 1) {
        vpX = vp[0]
        vpY = vp[1]
        vpW = vp[2]
        vpH = vp[3]
        prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING) as WebGLFramebuffer | null
        useHalfRes = this.ensureHalfResFbo(gl, vpW, vpH, prevFbo)
      }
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
    gl.bindTexture(gl.TEXTURE_2D, this.texA)
    if (this.texDirty) {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        this.field.cols,
        this.field.rows,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        this.field.texA,
      )
    }

    gl.activeTexture(gl.TEXTURE0 + 1)
    gl.bindTexture(gl.TEXTURE_2D, this.windTex)
    if (this.texDirty) {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        this.field.cols,
        this.field.rows,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        this.field.windTex,
      )
      this.texDirty = false
    }

    gl.activeTexture(gl.TEXTURE0 + 2)
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTex)

    /* Precompute frame-constant LOD & periodic dual-phase flow-map parameters on CPU. */
    const zoom = this.map?.getZoom?.() ?? 5.1
    const zLod = Math.max(4, Math.min(16, zoom))
    const zHalf = zLod * 0.5
    const zFloor = Math.floor(zHalf)
    const zFrac = zHalf - zFloor
    const scaleA = 32 * Math.pow(2, zFloor - 2)
    const shadowOffset = 0.0022 / Math.pow(2, Math.max(0, zLod - 6) * 0.55)
    const st = Math.max(0, Math.min(1, (zoom - 14.2) / 2.3))
    const streetFade = 1 - 0.62 * st * st * (3 - 2 * st)

    const p0Raw = this.elapsedSec / CLOUD_FLOW_PERIOD
    const phase0 = p0Raw - Math.floor(p0Raw)
    const p1Raw = p0Raw + 0.5
    const phase1 = p1Raw - Math.floor(p1Raw)
    const flowBlend = Math.abs(2 * phase0 - 1)

    const mb = this.field.mercBounds
    gl.uniformMatrix4fv(this.uMatrix, false, matrix)
    gl.uniform1f(this.uCloudAltZ, 0)
    gl.uniform1i(this.uAtmosTexA, 0)
    gl.uniform1i(this.uWindTex, 1)
    gl.uniform1i(this.uNoiseTex, 2)
    gl.uniform4f(this.uMercBounds, mb.x0, mb.yTop, mb.x1, mb.yBot)
    gl.uniform2f(this.uGridSize, this.field.cols, this.field.rows)
    gl.uniform1f(this.uLatCurve, mb.latCurveK)
    gl.uniform4f(this.uLodParams, scaleA, zFrac, shadowOffset, streetFade)
    gl.uniform4f(
      this.uFlowParams,
      (phase0 - 0.5) * CLOUD_FLOW_PERIOD,
      (phase1 - 0.5) * CLOUD_FLOW_PERIOD,
      flowBlend,
      this.elapsedSec,
    )
    gl.uniform4f(this.uThemeParams, this.opacity, this.isDark ? 1 : 0, 0, 0)

    if (useHalfRes && this.fbo && this.fboTex && this.blitProgram && this.blitVbo) {
      /* Pass 1: render soft volumetric clouds at 0.5x resolution into FBO. */
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo)
      gl.viewport(0, 0, this.fboWidth, this.fboHeight)
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.disable(gl.BLEND)
      gl.drawArrays(gl.TRIANGLES, 0, 6)

      if (!this.vao || !isWebGL2(gl)) {
        if (this.aMerc >= 0 && this.aMerc !== this.aBlitPos) {
          gl.disableVertexAttribArray(this.aMerc)
        }
      }

      /* Pass 2: bilinear full-screen blit back onto MapLibre's framebuffer. */
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo)
      gl.viewport(vpX, vpY, vpW, vpH)
      gl.useProgram(this.blitProgram)
      if (this.blitVao && isWebGL2(gl)) {
        gl.bindVertexArray(this.blitVao)
      } else {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.blitVbo)
        if (this.aBlitPos >= 0) {
          gl.enableVertexAttribArray(this.aBlitPos)
          gl.vertexAttribPointer(this.aBlitPos, 2, gl.FLOAT, false, 0, 0)
        }
      }
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, this.fboTex)
      gl.uniform1i(this.uCloudFboTex, 0)
      gl.enable(gl.BLEND)
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
      gl.drawArrays(gl.TRIANGLES, 0, 6)

      if (this.blitVao && isWebGL2(gl)) {
        gl.bindVertexArray(null)
      } else if (this.aBlitPos >= 0) {
        gl.disableVertexAttribArray(this.aBlitPos)
      }
    } else {
      /* Safe direct-draw fallback when FBO is unavailable or incomplete. */
      gl.enable(gl.BLEND)
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
      gl.drawArrays(gl.TRIANGLES, 0, 6)

      if (this.vao && isWebGL2(gl)) {
        gl.bindVertexArray(null)
      } else if (this.aMerc >= 0) {
        gl.disableVertexAttribArray(this.aMerc)
      }
    }

    gl.activeTexture(gl.TEXTURE0 + 2)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.activeTexture(gl.TEXTURE0 + 1)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
  }

  onRemove(_map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (this.fbo && typeof gl.deleteFramebuffer === 'function') gl.deleteFramebuffer(this.fbo)
    if (this.fboTex) gl.deleteTexture(this.fboTex)
    if (this.blitVao && isWebGL2(gl)) gl.deleteVertexArray(this.blitVao)
    if (this.blitVbo) gl.deleteBuffer(this.blitVbo)
    if (this.blitProgram) gl.deleteProgram(this.blitProgram)
    if (this.vao && isWebGL2(gl)) gl.deleteVertexArray(this.vao)
    if (this.vbo) gl.deleteBuffer(this.vbo)
    if (this.texA) gl.deleteTexture(this.texA)
    if (this.windTex) gl.deleteTexture(this.windTex)
    if (this.noiseTex) releaseSharedNoiseTexture(gl)
    if (this.program) gl.deleteProgram(this.program)
    this.fbo = null
    this.fboTex = null
    this.blitVao = null
    this.blitVbo = null
    this.blitProgram = null
    this.fboWidth = 0
    this.fboHeight = 0
    this.fboFailed = false
    this.vao = null
    this.vbo = null
    this.texA = null
    this.windTex = null
    this.noiseTex = null
    this.program = null
    this.map = null
    this.lastTimestamp = 0
  }
}
