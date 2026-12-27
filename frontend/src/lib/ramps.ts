import { readCssVar } from '@/lib/chart-theme'

/**
 * Data colour ramps (design token family `--temp-1..7`, `--rain-1..5`,
 * `--wind-1..4`) plus diverging MLOps diagnostic ramps and RGB helpers for
 * native WebGL map shaders.
 *
 * The ramp is purely quantitative: it encodes magnitude and never stands in
 * for a series identity (`--obs`, `--model`, `--aemet`) or a semantic colour
 * (`--ok`, `--warn`, `--bad`). Values are quantised into the discrete token
 * steps so the map, the SVG charts and the CSS legend all agree.
 */

export type RampName = 'temp' | 'rain' | 'wind'
export type RgbTuple = readonly [number, number, number]

export const RAMP_STEPS: Record<RampName, number> = { temp: 7, rain: 5, wind: 4 }

/** Reference domains for the national map. Kept out of the components. */
export const RAMP_DOMAINS: Record<RampName, readonly [number, number]> = {
  temp: [-5, 40], // °C
  rain: [0, 20], // mm
  wind: [0, 60], // km/h
}

/** Diverging forecast residual domain (`T_pred - T_obs`, °C). */
export const ML_DELTA_DOMAIN: readonly [number, number] = [-3, 3]
/** Diverging MAE difference domain (`MAE_model - MAE_aemet`, °C; negative = model wins). */
export const ML_SKILL_DOMAIN: readonly [number, number] = [-1.5, 1.5]
/** Relative humidity sequential domain (%). */
export const HUMIDITY_DOMAIN: readonly [number, number] = [0, 100]
/** 3-hour barometric tendency diverging domain (`ΔP`, hPa / 3 h). */
export const BAROMETRIC_DOMAIN: readonly [number, number] = [-4, 4]
/** Calibrated ML rain probability domain (%). */
export const ML_RAIN_DOMAIN: readonly [number, number] = [0, 100]

/** Mirrors the CSS tokens; used only when the property cannot be resolved. */
const RAMP_FALLBACK: Record<RampName, readonly string[]> = {
  temp: ['#0d0887', '#5402a3', '#8b0aa5', '#b73779', '#de645a', '#f98f36', '#f0f921'],
  rain: ['#c9e9f2', '#8fcbe6', '#4ea3d4', '#2373b0', '#123f73'],
  wind: ['#aeb8c8', '#8593a8', '#5b6b85', '#33445f'],
}

/**
 * Colour-blind-safe diverging ramp for `ΔT = T_pred - T_obs`:
 * cool ocean blue (model colder than observed) -> neutral centre -> warm terracotta.
 */
const ML_DELTA_STOPS = {
  light: ['#0b5e91', '#2a82b5', '#7cb5d6', '#f0f2f4', '#d9a189', '#b5542b', '#7d2814'],
  dark: ['#38a1db', '#63bde8', '#93d2f0', '#181b20', '#e59e83', '#f08057', '#ff6b4a'],
} as const

/**
 * Diverging skill ramp for `MAE_model - MAE_aemet`:
 * negative (model beats AEMET) in emerald -> neutral -> positive in amber.
 */
const ML_SKILL_STOPS = {
  light: ['#086646', '#0c7a54', '#58b18e', '#f0f2f4', '#d4a65a', '#9a6100', '#6e4300'],
  dark: ['#26b377', '#3ecf8e', '#7de0b1', '#181b20', '#d8a64c', '#f0a92b', '#ffbe4d'],
} as const

/** Sequential 7-stop humidity ramp (0..100 %): dry sand -> pale teal -> deep ocean blue. */
const HUMIDITY_STOPS = {
  light: ['#d9cbb0', '#c4d8d4', '#8cc2c9', '#52a3be', '#287ea6', '#165a8a', '#0c3966'],
  dark: ['#6d5d43', '#496d73', '#398899', '#38a1be', '#4cb8db', '#79cef0', '#b2e4fa'],
} as const

/** Diverging 7-stop 3h barometric tendency ramp (-4..+4 hPa/3h): falling amber/terracotta -> neutral -> rising cobalt. */
const BAROMETRIC_STOPS = {
  light: ['#8c2b12', '#c04f24', '#de8f5c', '#f0f2f4', '#79b0d4', '#2678b0', '#0a4a7a'],
  dark: ['#ff7354', '#f28b5a', '#d9a47e', '#181b20', '#6baed9', '#4998d6', '#3380cf'],
} as const

/** Sequential 7-stop calibrated ML rain probability ramp (0..100 %). */
const ML_RAIN_STOPS = {
  light: ['#e4eff5', '#c5e2f2', '#94c8e8', '#5fa8db', '#3282c2', '#195c9e', '#0d3b6e'],
  dark: ['#1a293d', '#1f3e61', '#255a8a', '#2e7cb5', '#4ca0d9', '#79c2ee', '#b2e0fa'],
} as const

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

export function rampDomain(name: RampName): readonly [number, number] {
  return RAMP_DOMAINS[name]
}

/**
 * Quantise a value into a 0-based ramp step for the given domain.
 *
 * `null`, `undefined`, `NaN` and values outside the domain clamp to the nearest
 * step (never throw, never leave a hole in a data-driven map expression).
 */
export function rampStep(
  name: RampName,
  value: number | null | undefined,
  domain: readonly [number, number] = RAMP_DOMAINS[name],
): number {
  const steps = RAMP_STEPS[name]
  const [min, max] = domain
  if (typeof value !== 'number' || !Number.isFinite(value) || max === min) return 0
  const ratio = clamp((value - min) / (max - min), 0, 1)
  return Math.min(steps - 1, Math.max(0, Math.floor(ratio * steps)))
}

/** Interior step boundaries, for MapLibre `['step', ...]` expressions. */
export function rampBreaks(
  name: RampName,
  domain: readonly [number, number] = RAMP_DOMAINS[name],
): number[] {
  const steps = RAMP_STEPS[name]
  const [min, max] = domain
  return Array.from({ length: steps - 1 }, (_, index) => min + ((max - min) * (index + 1)) / steps)
}

/** CSS custom property for a step — the right value for DOM and SVG `var()`. */
export function rampToken(name: RampName, step: number): string {
  const index = clamp(Math.round(step), 0, RAMP_STEPS[name] - 1)
  return `var(--${name}-${index + 1})`
}

/**
 * Literal colour for MapLibre paint and SVG presentation attributes, which
 * cannot resolve `var()`. Reads the token sheet; falls back when detached.
 */
export function rampHex(name: RampName, step: number): string {
  const index = clamp(Math.round(step), 0, RAMP_STEPS[name] - 1)
  return readCssVar(`--${name}-${index + 1}`, RAMP_FALLBACK[name][index])
}

/** Convenience: value + domain -> CSS token. */
export function rampColor(
  name: RampName,
  value: number | null | undefined,
  domain?: readonly [number, number],
): string {
  return rampToken(name, rampStep(name, value, domain))
}

/** Convenience: value + domain -> literal colour. */
export function rampColorHex(
  name: RampName,
  value: number | null | undefined,
  domain?: readonly [number, number],
): string {
  return rampHex(name, rampStep(name, value, domain))
}

/** Theme-aware 7-stop diverging hex ramp for forecast delta (`T_pred - T_obs`). */
export function mlDeltaHexStops(isDark: boolean): readonly string[] {
  return isDark ? ML_DELTA_STOPS.dark : ML_DELTA_STOPS.light
}

/** Theme-aware 7-stop diverging hex ramp for `MAE_model - MAE_aemet`. */
export function mlSkillHexStops(isDark: boolean): readonly string[] {
  return isDark ? ML_SKILL_STOPS.dark : ML_SKILL_STOPS.light
}

/** Theme-aware 7-stop sequential hex ramp for relative humidity (0..100 %). */
export function humidityHexStops(isDark: boolean): readonly string[] {
  return isDark ? HUMIDITY_STOPS.dark : HUMIDITY_STOPS.light
}

/** Theme-aware 7-stop diverging hex ramp for 3h barometric tendency (-4..+4 hPa). */
export function barometricHexStops(isDark: boolean): readonly string[] {
  return isDark ? BAROMETRIC_STOPS.dark : BAROMETRIC_STOPS.light
}

/** Theme-aware 7-stop sequential hex ramp for ML rain probability (0..100 %). */
export function mlRainHexStops(isDark: boolean): readonly string[] {
  return isDark ? ML_RAIN_STOPS.dark : ML_RAIN_STOPS.light
}

/**
 * Pure CSS horizontal colour-bar background for inline `style={{ background }}`
 * on quantitative scale bars (never uses Tailwind `bg-gradient-to-*`).
 */
export function rampCssGradient(stops: readonly string[]): string {
  if (stops.length === 0) return 'transparent'
  if (stops.length === 1) return stops[0]
  return `linear-gradient(90deg, ${stops.join(', ')})`
}

/**
 * Parse a `#rgb` or `#rrggbb` colour string into normalised `[0..1]` RGB
 * floats for WebGL shader uniforms. Invalid strings degrade to neutral slate.
 */
export function parseHexRgb(hex: string): RgbTuple {
  const clean = hex.trim().replace(/^#/, '')
  if (clean.length === 3 && /^[0-9a-f]{3}$/i.test(clean)) {
    const r = parseInt(clean[0] + clean[0], 16) / 255
    const g = parseInt(clean[1] + clean[1], 16) / 255
    const b = parseInt(clean[2] + clean[2], 16) / 255
    return [r, g, b]
  }
  if (clean.length === 6 && /^[0-9a-f]{6}$/i.test(clean)) {
    const r = parseInt(clean.slice(0, 2), 16) / 255
    const g = parseInt(clean.slice(2, 4), 16) / 255
    const b = parseInt(clean.slice(4, 6), 16) / 255
    return [r, g, b]
  }
  return [0.45, 0.5, 0.58]
}

/** Convert a list of hex stops into normalised WebGL RGB tuples. */
export function hexStopsToRgb(stops: readonly string[]): RgbTuple[] {
  return stops.map(parseHexRgb)
}

/** Resolve all steps of a token ramp into normalised WebGL RGB tuples. */
export function rampRgbStops(name: RampName): RgbTuple[] {
  const count = RAMP_STEPS[name]
  return Array.from({ length: count }, (_, step) => parseHexRgb(rampHex(name, step)))
}

/** Continuous linear interpolation across an RGB stop list for `t` in `[0, 1]`. */
export function sampleRgbStops(stops: readonly RgbTuple[], t: number): RgbTuple {
  if (stops.length === 0) return [0, 0, 0]
  if (stops.length === 1) return stops[0]
  const clamped = clamp(Number.isFinite(t) ? t : 0, 0, 1)
  const scaled = clamped * (stops.length - 1)
  const low = Math.floor(scaled)
  const high = Math.min(stops.length - 1, low + 1)
  const frac = scaled - low
  const a = stops[low]
  const b = stops[high]
  return [
    a[0] + (b[0] - a[0]) * frac,
    a[1] + (b[1] - a[1]) * frac,
    a[2] + (b[2] - a[2]) * frac,
  ]
}
