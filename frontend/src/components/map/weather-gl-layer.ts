import type maplibregl from 'maplibre-gl'
import type { CustomLayerInterface, CustomRenderMethodInput } from 'maplibre-gl'

import { acquireSharedNoiseTexture, releaseSharedNoiseTexture } from './noise-texture'
import type { WeatherField } from './weather-field'
import { latToMercatorY, lonToMercatorX } from './wind-advection'

/**
 * Native MapLibre GL JS WebGL `CustomLayerInterface` live atmospheric FX layer.
 *
 * - Moves `fu`/`t`/`fv`/`vUv`/`vEdgeFade` bounds math to the vertex shader over
 *   a compact subdivided Mercator mesh (zero per-pixel bounds divisions).
 * - Computes CPU active-channel flags (`uActiveChannels` + `uActiveStorm`) once
 *   per `setField()`: early-returns before `gl.drawArrays` (0 GPU work) when no
 *   phenomenon exceeds threshold, and gates every shader branch on both the
 *   warp-coherent uniform flag and per-pixel intensity.
 * - Uses single-tap `uNoiseTex` LUT lookups + branchless streak math (zero
 *   `hash21`, zero `exp()`, zero `atan()`).
 */

export const WEATHER_FX_GL_LAYER_ID = 'meteoml-layer-weather-fx'
/** Periodic wrap (460 exact 10 s mist cycles and 1000 exact 4.6 s storm cycles). */
const WEATHER_TIME_WRAP_SEC = 4600
const MIST_FLOW_PERIOD = 10.0

/** Non-uniform stops concentrating vertices along the 10% edge fade & latitude curve. */
const MESH_STOPS = [0, 0.04, 0.08, 0.12, 0.25, 0.5, 0.75, 0.88, 0.92, 0.96, 1] as const
const MESH_CELLS = MESH_STOPS.length - 1
export const WEATHER_MESH_VERTEX_COUNT = MESH_CELLS * MESH_CELLS * 6

const VERTEX_SHADER = `
precision highp float;

attribute vec2 aMerc;
uniform mat4 uMatrix;
uniform vec4 uMercBounds;
uniform vec2 uGridSize;
uniform float uLatCurve;

varying vec2 vMerc;
varying vec2 vUv;
varying float vEdgeFade;

void main() {
  vMerc = aMerc;
  float fu = clamp((aMerc.x - uMercBounds.x) / max(uMercBounds.z - uMercBounds.x, 1e-6), 0.0, 1.0);
  float t  = clamp((uMercBounds.w - aMerc.y) / max(uMercBounds.w - uMercBounds.y, 1e-6), 0.0, 1.0);
  float fv = clamp(t + uLatCurve * t * (1.0 - t), 0.0, 1.0);
  vUv = vec2(
    (fu * (uGridSize.x - 1.0) + 0.5) / uGridSize.x,
    (fv * (uGridSize.y - 1.0) + 0.5) / uGridSize.y
  );
  vEdgeFade =
    smoothstep(0.0, 0.10, min(fu, 1.0 - fu)) *
    smoothstep(0.0, 0.10, min(fv, 1.0 - fv));
  gl_Position = uMatrix * vec4(aMerc, 0.0, 1.0);
}
`

const FRAGMENT_SHADER = `
precision highp float;

uniform sampler2D uAtmosTexA;
uniform sampler2D uAtmosTexB;
uniform sampler2D uWindTex;
uniform sampler2D uNoiseTex;
uniform float uTime;
uniform vec4 uMistParams;
uniform vec4 uViewParams;
uniform vec4 uThemeParams;
uniform vec4 uActiveChannels;
uniform float uActiveStorm;

varying vec2 vMerc;
varying vec2 vUv;
varying float vEdgeFade;

vec4 cellNoise(vec2 id, vec2 seed) {
  return fract(texture2D(uNoiseTex, id * vec2(0.1137, 0.1723) + seed) * 17.31);
}

float rainLayer(vec2 cssPx, float slant, float scaleX, float scaleY, float speed, float density, vec2 seed) {
  vec2 p = vec2(cssPx.x + cssPx.y * slant, cssPx.y);
  vec2 gv = vec2(p.x / scaleX, p.y / scaleY + uTime * speed);
  vec2 id = floor(gv);
  vec2 f = fract(gv);

  vec4 rnd = cellNoise(id, seed);
  float active = step(rnd.r, density);
  float xOff = (rnd.g - 0.5) * 0.68;
  float dx = abs(f.x - 0.5 - xOff);
  float streakW = mix(0.052, 0.018, f.y);
  float horiz = 1.0 - smoothstep(0.0, streakW, dx);
  float vert = smoothstep(0.02, 0.14, f.y) * smoothstep(0.94, 0.16, f.y);
  float tip = 1.0 + 0.35 * smoothstep(0.28, 0.10, f.y);
  return active * horiz * vert * tip * (0.58 + 0.42 * rnd.b);
}

float splashRipples(vec2 merc, float intensity) {
  vec2 gv = merc * 22000.0;
  vec2 id = floor(gv);
  vec2 f = fract(gv) - 0.5;
  vec4 rnd = cellNoise(id, vec2(0.41, 0.73));
  float active = step(rnd.r, intensity * 0.52);
  float phase = fract(uTime * 1.35 + rnd.g * 7.0);
  float r = length(f);
  float ring = 1.0 - smoothstep(0.0, 0.055, abs(r - phase * 0.40));
  return active * ring * (1.0 - phase) * smoothstep(0.0, 0.14, phase);
}

float snowLayer(vec2 cssPx, float windDrift, float cellPx, float speed, float density, vec2 seed) {
  vec2 gv = vec2((cssPx.x - uTime * windDrift) / cellPx, cssPx.y / cellPx + uTime * speed);
  vec2 id = floor(gv);
  vec2 f = fract(gv);
  vec4 rnd = cellNoise(id, seed);
  float active = step(rnd.r, density);
  float sway = sin(uTime * 1.45 + rnd.g * 6.283185) * 0.21;
  vec2 center = vec2(0.5 + sway, 0.5 + (rnd.b - 0.5) * 0.42);
  float d = length(f - center);
  float radius = mix(0.075, 0.155, rnd.a);
  return active * (1.0 - smoothstep(radius * 0.30, radius, d)) * (0.60 + 0.40 * rnd.g);
}

void main() {
  if (vEdgeFade < 0.002) discard;

  vec4 a = texture2D(uAtmosTexA, vUv);
  vec4 b = texture2D(uAtmosTexB, vUv);
  float conf = smoothstep(0.05, 0.80, a.a);

  /* Immediate all-inactive early-out BEFORE sampling wind or noise textures. */
  if (conf < 0.01 || (a.r <= 0.04 && a.b <= 0.05 && b.r <= 0.08 && b.g <= 0.04 && b.b <= 0.12)) {
    discard;
  }

  float uOpacity = uThemeParams.x;
  float uIsDark = uThemeParams.y;
  float uAnimated = uViewParams.x;
  float uZoom = uViewParams.y;
  float uPixelRatio = uViewParams.z;
  float mask = conf * vEdgeFade * uOpacity;

  float rain = a.r;
  float mist = a.b;
  float sun = b.r;
  float snow = b.g;
  float storm = b.b;

  vec2 windKmh = vec2(0.0);
  if (uActiveChannels.x + uActiveChannels.y + uActiveChannels.w > 0.5) {
    windKmh = (texture2D(uWindTex, vUv).rg - 0.5) * 120.0;
  }
  vec2 cssPx = gl_FragCoord.xy / max(uPixelRatio, 1.0);

  vec3 accumPremul = vec3(0.0);
  float accumAlpha = 0.0;

  if (uActiveStorm > 0.5 && storm > 0.12) {
    float cellShade = texture2D(uNoiseTex, vMerc * 5.2 + vec2(uTime * 0.004, 0.0)).r;
    float dAlpha = storm * (0.55 + 0.45 * smoothstep(0.25, 0.78, cellShade)) * (uIsDark > 0.5 ? 0.24 : 0.18) * mask;
    vec3 dCol = uIsDark > 0.5 ? vec3(0.03, 0.05, 0.10) : vec3(0.11, 0.16, 0.26);
    accumPremul += dCol * dAlpha;
    accumAlpha += dAlpha;
  }

  if (uActiveChannels.z > 0.5 && sun > 0.08) {
    float cA = texture2D(uNoiseTex, vMerc * 4.2 + vec2(uTime * 0.006, -uTime * 0.004)).a;
    float cB = texture2D(uNoiseTex, vMerc * 7.8 + vec2(-uTime * 0.004, uTime * 0.005)).g;
    float caustic = smoothstep(0.24, 0.78, 0.55 * cA + 0.45 * cB);
    float shimmer = 0.78 + 0.22 * caustic;
    float sAlpha = sun * shimmer * (uIsDark > 0.5 ? 0.09 : 0.13) * mask;
    vec3 sCol = uIsDark > 0.5 ? vec3(0.94, 0.78, 0.46) : vec3(0.99, 0.86, 0.50);
    accumPremul += sCol * sAlpha * (1.0 - accumAlpha);
    accumAlpha = accumAlpha + sAlpha * (1.0 - accumAlpha);
  }

  if (uActiveChannels.y > 0.5 && mist > 0.05) {
    vec2 mistDrift = vec2(windKmh.x, -windKmh.y) * 0.000008 + vec2(0.00006, 0.00002);
    float mFreq = uMistParams.x;
    /* Dual-phase periodic flow-map crossfade with 2 hardware texture taps. */
    vec2 mPos0 = vMerc - mistDrift * uMistParams.y;
    vec2 mPos1 = vMerc + vec2(0.041, 0.067) - mistDrift * uMistParams.z;
    vec4 mt0 = texture2D(uNoiseTex, mPos0 * mFreq);
    vec4 mt1 = texture2D(uNoiseTex, mPos1 * mFreq);
    float mNoise = mix(mt0.r * 0.62 + mt0.b * 0.38, mt1.g * 0.62 + mt1.b * 0.38, uMistParams.w);
    float mBank = smoothstep(0.28, 0.80, mNoise) * mist;
    float mAlpha = mBank * (uIsDark > 0.5 ? 0.36 : 0.44) * mask;
    vec3 mCol = uIsDark > 0.5 ? vec3(0.58, 0.68, 0.78) : vec3(0.92, 0.95, 0.98);
    accumPremul += mCol * mAlpha * (1.0 - accumAlpha);
    accumAlpha = accumAlpha + mAlpha * (1.0 - accumAlpha);
  }

  if (uActiveChannels.x > 0.5 && rain > 0.04) {
    float slant = clamp(windKmh.x * 0.011, -0.40, 0.40);
    float dens = mix(0.14, 0.48, rain);
    float nearDrops = rainLayer(cssPx, slant, 16.0, 66.0, 15.5, dens, vec2(0.13, 0.29));
    float farSheet = rainLayer(cssPx, slant * 0.85, 24.0, 92.0, 11.2, dens * 0.90, vec2(0.61, 0.47));
    float streak = clamp(nearDrops * 0.90 + farSheet * 0.65, 0.0, 1.0);

    float ripple = 0.0;
    if (uZoom >= 10.5 && uAnimated > 0.5) {
      float zoomR = smoothstep(10.5, 13.0, uZoom);
      ripple = splashRipples(vMerc, rain) * zoomR * 0.50;
    }

    float rAlpha = clamp((streak * (0.40 + 0.46 * rain) + ripple) * mask, 0.0, 0.82);
    vec3 baseCol = uIsDark > 0.5 ? vec3(0.58, 0.80, 0.96) : vec3(0.16, 0.40, 0.62);
    vec3 hiCol = uIsDark > 0.5 ? vec3(0.84, 0.93, 1.0) : vec3(0.42, 0.64, 0.82);
    vec3 rCol = mix(baseCol, hiCol, clamp(nearDrops * 0.7 + ripple, 0.0, 1.0));
    accumPremul += rCol * rAlpha * (1.0 - accumAlpha);
    accumAlpha = accumAlpha + rAlpha * (1.0 - accumAlpha);
  }

  if (uActiveChannels.w > 0.5 && snow > 0.04) {
    float drift = clamp(windKmh.x * 0.85, -22.0, 22.0);
    float dens = mix(0.15, 0.50, snow);
    float sNear = snowLayer(cssPx, drift, 24.0, 1.9, dens, vec2(0.23, 0.59));
    float sFar = snowLayer(cssPx, drift * 0.62, 38.0, 1.15, dens * 0.78, vec2(0.71, 0.19));
    float flakes = clamp(sNear * 0.85 + sFar * 0.68, 0.0, 1.0);
    float fAlpha = flakes * (0.50 + 0.40 * snow) * mask;
    vec3 fCol = uIsDark > 0.5 ? vec3(0.93, 0.97, 1.0) : vec3(0.30, 0.46, 0.65);
    accumPremul += fCol * fAlpha * (1.0 - accumAlpha);
    accumAlpha = accumAlpha + fAlpha * (1.0 - accumAlpha);
  }

  if (uActiveStorm > 0.5 && storm > 0.12 && uAnimated > 0.5) {
    float period = 4.6;
    float cellId = floor(uTime / period);
    float localT = fract(uTime / period) * period;
    float p1 = max(0.0, 1.0 - localT * 5.2);
    float p2 = max(0.0, 1.0 - abs(localT - 0.17) * 9.5);
    float pulse = p1 * p1 + 0.55 * p2 * p2;
    if (pulse > 0.005) {
      vec4 strikeRnd = cellNoise(vec2(cellId, cellId * 0.37), vec2(0.19, 0.83));
      vec2 strikeCore = strikeRnd.rg;
      vec2 d = vUv - strikeCore;
      float spatial = 1.0 / (1.0 + dot(d, d) * 24.0);
      float lAlpha = pulse * storm * (0.14 + 0.44 * spatial) * mask;
      vec3 lCol = vec3(0.88, 0.94, 1.0);
      accumPremul += lCol * lAlpha * (1.0 - accumAlpha);
      accumAlpha = accumAlpha + lAlpha * (1.0 - accumAlpha);
    }
  }

  if (accumAlpha < 0.004) discard;
  gl_FragColor = vec4(accumPremul, clamp(accumAlpha, 0.0, 0.88));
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

export interface WeatherFxGlLayerOptions {
  id?: string
  visible?: boolean
  opacity?: number
  isDark?: boolean
  animated?: boolean
}

export class WeatherFxGlLayer implements CustomLayerInterface {
  readonly id: string
  readonly type = 'custom' as const
  readonly renderingMode = '2d' as const

  private map: maplibregl.Map | null = null
  private program: WebGLProgram | null = null
  private vbo: WebGLBuffer | null = null
  private vao: WebGLVertexArrayObject | null = null
  private texA: WebGLTexture | null = null
  private texB: WebGLTexture | null = null
  private windTex: WebGLTexture | null = null
  private noiseTex: WebGLTexture | null = null
  private supported = true

  private aMerc = -1
  private uMatrix: WebGLUniformLocation | null = null
  private uAtmosTexA: WebGLUniformLocation | null = null
  private uAtmosTexB: WebGLUniformLocation | null = null
  private uWindTex: WebGLUniformLocation | null = null
  private uNoiseTex: WebGLUniformLocation | null = null
  private uMercBounds: WebGLUniformLocation | null = null
  private uGridSize: WebGLUniformLocation | null = null
  private uLatCurve: WebGLUniformLocation | null = null
  private uTime: WebGLUniformLocation | null = null
  private uMistParams: WebGLUniformLocation | null = null
  private uViewParams: WebGLUniformLocation | null = null
  private uThemeParams: WebGLUniformLocation | null = null
  private uActiveChannels: WebGLUniformLocation | null = null
  private uActiveStorm: WebGLUniformLocation | null = null

  private field: WeatherField | null = null
  private activeRain = 0
  private activeMist = 0
  private activeSun = 0
  private activeSnow = 0
  private activeStorm = 0
  private hasAnyActiveChannel = false

  private visible: boolean
  private opacity: number
  private isDark: boolean
  private animated: boolean
  private texDirty = false
  private quadDirty = false
  private lastTimestamp = 0
  private elapsedSec = 4.2

  private readonly quadVerts = new Float32Array(WEATHER_MESH_VERTEX_COUNT * 2)
  private readonly matrixScratch = new Float32Array(16)

  constructor(options: WeatherFxGlLayerOptions = {}) {
    this.id = options.id ?? WEATHER_FX_GL_LAYER_ID
    this.visible = options.visible ?? false
    this.opacity = options.opacity ?? 0.8
    this.isDark = options.isDark ?? false
    this.animated = options.animated ?? true
  }

  private computeActiveChannels(field: WeatherField | null): void {
    this.activeRain = 0
    this.activeMist = 0
    this.activeSun = 0
    this.activeSnow = 0
    this.activeStorm = 0
    this.hasAnyActiveChannel = false
    if (!field || field.stationCount === 0) return

    const { texA, texB } = field
    const len = Math.min(texA.length, texB.length)
    for (let off = 0; off + 3 < len; off += 4) {
      if (texA[off + 3] <= 12) continue
      if (texA[off] > 10) this.activeRain = 1
      if (texA[off + 2] > 12) this.activeMist = 1
      if (texB[off] > 20) this.activeSun = 1
      if (texB[off + 1] > 10) this.activeSnow = 1
      if (texB[off + 2] > 30) this.activeStorm = 1
      if (
        this.activeRain &&
        this.activeMist &&
        this.activeSun &&
        this.activeSnow &&
        this.activeStorm
      ) {
        break
      }
    }
    this.hasAnyActiveChannel =
      this.activeRain === 1 ||
      this.activeMist === 1 ||
      this.activeSun === 1 ||
      this.activeSnow === 1 ||
      this.activeStorm === 1
  }

  setField(field: WeatherField | null): void {
    this.field = field
    this.computeActiveChannels(field)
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
    this.lastTimestamp = 0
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

    const vbo = gl.createBuffer()
    const texA = gl.createTexture()
    const texB = gl.createTexture()
    const windTex = gl.createTexture()
    const noiseTex = acquireSharedNoiseTexture(gl)
    if (!vbo || !texA || !texB || !windTex || !noiseTex) {
      if (vbo) gl.deleteBuffer(vbo)
      if (texA) gl.deleteTexture(texA)
      if (texB) gl.deleteTexture(texB)
      if (windTex) gl.deleteTexture(windTex)
      if (noiseTex) releaseSharedNoiseTexture(gl)
      gl.deleteProgram(program)
      this.supported = false
      return
    }

    this.program = program
    this.vbo = vbo
    this.texA = texA
    this.texB = texB
    this.windTex = windTex
    this.noiseTex = noiseTex

    this.aMerc = gl.getAttribLocation(program, 'aMerc')
    this.uMatrix = gl.getUniformLocation(program, 'uMatrix')
    this.uAtmosTexA = gl.getUniformLocation(program, 'uAtmosTexA')
    this.uAtmosTexB = gl.getUniformLocation(program, 'uAtmosTexB')
    this.uWindTex = gl.getUniformLocation(program, 'uWindTex')
    this.uNoiseTex = gl.getUniformLocation(program, 'uNoiseTex')
    this.uMercBounds = gl.getUniformLocation(program, 'uMercBounds')
    this.uGridSize = gl.getUniformLocation(program, 'uGridSize')
    this.uLatCurve = gl.getUniformLocation(program, 'uLatCurve')
    this.uTime = gl.getUniformLocation(program, 'uTime')
    this.uMistParams = gl.getUniformLocation(program, 'uMistParams')
    this.uViewParams = gl.getUniformLocation(program, 'uViewParams')
    this.uThemeParams = gl.getUniformLocation(program, 'uThemeParams')
    this.uActiveChannels = gl.getUniformLocation(program, 'uActiveChannels')
    this.uActiveStorm = gl.getUniformLocation(program, 'uActiveStorm')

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
    configureLinearTexture(gl, texB)
    configureLinearTexture(gl, windTex)

    if (this.field && this.field.stationCount > 0) {
      this.texDirty = true
      this.quadDirty = true
    }
  }

  private uploadQuad(gl: WebGLRenderingContext | WebGL2RenderingContext, field: WeatherField): void {
    const x0 = lonToMercatorX(field.bounds.west)
    const x1 = lonToMercatorX(field.bounds.east)
    const yTop = latToMercatorY(field.bounds.north)
    const yBot = latToMercatorY(field.bounds.south)

    let ptr = 0
    for (let r = 0; r < MESH_CELLS; r += 1) {
      const y0 = yBot + (yTop - yBot) * MESH_STOPS[r]
      const y1 = yBot + (yTop - yBot) * MESH_STOPS[r + 1]
      for (let c = 0; c < MESH_CELLS; c += 1) {
        const xa = x0 + (x1 - x0) * MESH_STOPS[c]
        const xb = x0 + (x1 - x0) * MESH_STOPS[c + 1]
        this.quadVerts[ptr++] = xa
        this.quadVerts[ptr++] = y0
        this.quadVerts[ptr++] = xb
        this.quadVerts[ptr++] = y0
        this.quadVerts[ptr++] = xa
        this.quadVerts[ptr++] = y1
        this.quadVerts[ptr++] = xa
        this.quadVerts[ptr++] = y1
        this.quadVerts[ptr++] = xb
        this.quadVerts[ptr++] = y0
        this.quadVerts[ptr++] = xb
        this.quadVerts[ptr++] = y1
      }
    }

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
      !this.texB ||
      !this.windTex ||
      !this.noiseTex ||
      !this.field ||
      this.field.stationCount === 0 ||
      !this.field.hasActiveFx ||
      !this.hasAnyActiveChannel
    ) {
      return
    }

    const matrix = extractMainMatrix(options, this.matrixScratch)
    if (!matrix) return

    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'
    if (this.animated && !hidden && this.field.hasAnimatedFx) {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      const dt =
        this.lastTimestamp > 0
          ? Math.min(0.05, Math.max(0.004, (now - this.lastTimestamp) / 1000))
          : 1 / 60
      this.lastTimestamp = now
      this.elapsedSec = (this.elapsedSec + dt) % WEATHER_TIME_WRAP_SEC
    } else if (hidden || !this.field.hasAnimatedFx) {
      this.lastTimestamp = 0
    } else {
      this.elapsedSec = 4.2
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
    gl.bindTexture(gl.TEXTURE_2D, this.texB)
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
        this.field.texB,
      )
    }

    gl.activeTexture(gl.TEXTURE0 + 2)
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

    gl.activeTexture(gl.TEXTURE0 + 3)
    gl.bindTexture(gl.TEXTURE_2D, this.noiseTex)

    const zoom = this.map?.getZoom?.() ?? 5.1
    const dpr = Math.min(
      2,
      this.map?.getPixelRatio?.() ??
        (typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1),
    )

    /* Precompute mist periodic flow-map phase and frequency once per frame on CPU. */
    const mFreq = 6.5 * Math.pow(2, Math.max(0, Math.min(8, zoom - 6)) * 0.45)
    const mp0Raw = this.elapsedSec / MIST_FLOW_PERIOD
    const mPhase0 = mp0Raw - Math.floor(mp0Raw)
    const mp1Raw = mp0Raw + 0.5
    const mPhase1 = mp1Raw - Math.floor(mp1Raw)
    const mBlend = Math.abs(2 * mPhase0 - 1)

    const mb = this.field.mercBounds
    gl.uniformMatrix4fv(this.uMatrix, false, matrix)
    gl.uniform1i(this.uAtmosTexA, 0)
    gl.uniform1i(this.uAtmosTexB, 1)
    gl.uniform1i(this.uWindTex, 2)
    gl.uniform1i(this.uNoiseTex, 3)
    gl.uniform4f(this.uMercBounds, mb.x0, mb.yTop, mb.x1, mb.yBot)
    gl.uniform2f(this.uGridSize, this.field.cols, this.field.rows)
    gl.uniform1f(this.uLatCurve, mb.latCurveK)
    gl.uniform1f(this.uTime, this.elapsedSec)
    gl.uniform4f(
      this.uMistParams,
      mFreq,
      (mPhase0 - 0.5) * MIST_FLOW_PERIOD,
      (mPhase1 - 0.5) * MIST_FLOW_PERIOD,
      mBlend,
    )
    gl.uniform4f(this.uViewParams, this.animated ? 1 : 0, zoom, dpr, 0)
    gl.uniform4f(this.uThemeParams, this.opacity, this.isDark ? 1 : 0, 0, 0)
    gl.uniform4f(
      this.uActiveChannels,
      this.activeRain,
      this.activeMist,
      this.activeSun,
      this.activeSnow,
    )
    gl.uniform1f(this.uActiveStorm, this.activeStorm)

    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.drawArrays(gl.TRIANGLES, 0, WEATHER_MESH_VERTEX_COUNT)

    if (this.vao && isWebGL2(gl)) {
      gl.bindVertexArray(null)
    } else if (this.aMerc >= 0) {
      gl.disableVertexAttribArray(this.aMerc)
    }
    gl.activeTexture(gl.TEXTURE0 + 3)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.activeTexture(gl.TEXTURE0 + 2)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.activeTexture(gl.TEXTURE0 + 1)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
  }

  onRemove(_map: maplibregl.Map, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (this.vao && isWebGL2(gl)) gl.deleteVertexArray(this.vao)
    if (this.vbo) gl.deleteBuffer(this.vbo)
    if (this.texA) gl.deleteTexture(this.texA)
    if (this.texB) gl.deleteTexture(this.texB)
    if (this.windTex) gl.deleteTexture(this.windTex)
    if (this.noiseTex) releaseSharedNoiseTexture(gl)
    if (this.program) gl.deleteProgram(this.program)
    this.vao = null
    this.vbo = null
    this.texA = null
    this.texB = null
    this.windTex = null
    this.noiseTex = null
    this.program = null
    this.map = null
    this.lastTimestamp = 0
  }
}
