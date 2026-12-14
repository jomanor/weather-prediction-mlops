/**
 * Device-scoped preferences for Ajustes (§5).
 *
 * Everything here is `localStorage`: there is no account and no server copy.
 * The existing keys keep their names and format; a value is validated on read
 * and a corrupt/blocked storage degrades to the documented default instead of
 * throwing. React-free so the persistence contract is unit-tested directly.
 */

export const THEME_KEY = 'meteoml.theme'
export const UNITS_KEY = 'meteoml.units'
export const BASEMAP_KEY = 'meteoml.basemap'
export const ACCENT_KEY = 'meteoml.accent'
export const DENSITY_KEY = 'meteoml.density'
export const MOTION_KEY = 'meteoml.motion'
export const CHART_DEFAULTS_KEY = 'meteoml.charts.v1'

export type AccentId = 'cielo' | 'oceano' | 'teja'
export const ACCENTS: readonly AccentId[] = ['cielo', 'oceano', 'teja']

export type Density = 'comfortable' | 'compact'
export const DENSITIES: readonly Density[] = ['comfortable', 'compact']

export type MotionPreference = 'system' | 'subtle' | 'off'
export const MOTION_PREFERENCES: readonly MotionPreference[] = ['system', 'subtle', 'off']

/** What the DOM actually gets: the OS reduction can never be overridden. */
export type EffectiveMotion = 'full' | 'subtle' | 'off'

export type ChartVariable = 'temperature' | 'precipitation' | 'wind'
export const CHART_VARIABLES: readonly ChartVariable[] = [
  'temperature',
  'precipitation',
  'wind',
]

export const CHART_HOURS = [24, 48, 72, 168] as const
export type ChartHours = (typeof CHART_HOURS)[number]

export const CHART_HORIZONS = [1, 6, 24] as const
export type ChartHorizon = (typeof CHART_HORIZONS)[number]

export interface ChartDefaults {
  version: 1
  variable: ChartVariable
  hours: ChartHours
  horizon: ChartHorizon
  interval: boolean
}

export const DEFAULT_CHART_DEFAULTS: ChartDefaults = {
  version: 1,
  variable: 'temperature',
  hours: 48,
  horizon: 1,
  interval: true,
}

function isOneOf<T extends string | number>(
  options: readonly T[],
  value: unknown,
): value is T {
  return (options as readonly unknown[]).includes(value)
}

/** Read an enum value; anything else (missing, corrupt, blocked) is the default. */
/**
 * Like `readEnum`, but `null` when nothing valid is stored — the difference
 * between "the user chose positron" and "nobody chose anything yet". The basemap
 * needs it: without an explicit choice it follows the theme, and a stored value
 * would freeze the light basemap into a dark shell.
 */
/** Remove a stored enum so its default (often theme-derived) applies again. */
export function clearEnum(key: string): void {
  try {
    localStorage.removeItem(key)
  } catch {
    /* unavailable */
  }
}

export function readOptionalEnum<T extends string>(key: string, options: readonly T[]): T | null {
  try {
    const value = localStorage.getItem(key)
    return isOneOf(options, value) ? value : null
  } catch {
    return null
  }
}

export function readEnum<T extends string>(
  key: string,
  options: readonly T[],
  fallback: T,
): T {
  try {
    const value = localStorage.getItem(key)
    return isOneOf(options, value) ? value : fallback
  } catch {
    return fallback
  }
}

export function writeEnum(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    /* Storage blocked (private mode, hostile embed): the in-memory value stands. */
  }
}

/**
 * Parse `meteoml.charts.v1`. The object is written exactly as
 * `{ version, variable, hours, horizon, interval }`; a different version or a
 * field outside the offered options falls back, it is never guessed at.
 */
export function parseChartDefaults(raw: string | null): ChartDefaults {
  if (!raw) return { ...DEFAULT_CHART_DEFAULTS }
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return { ...DEFAULT_CHART_DEFAULTS }
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return { ...DEFAULT_CHART_DEFAULTS }
  }
  const record = parsed as Record<string, unknown>
  if (record.version !== 1) return { ...DEFAULT_CHART_DEFAULTS }
  return {
    version: 1,
    variable: isOneOf(CHART_VARIABLES, record.variable)
      ? record.variable
      : DEFAULT_CHART_DEFAULTS.variable,
    hours: isOneOf(CHART_HOURS, record.hours) ? record.hours : DEFAULT_CHART_DEFAULTS.hours,
    horizon: isOneOf(CHART_HORIZONS, record.horizon)
      ? record.horizon
      : DEFAULT_CHART_DEFAULTS.horizon,
    interval:
      typeof record.interval === 'boolean' ? record.interval : DEFAULT_CHART_DEFAULTS.interval,
  }
}

export function readChartDefaults(): ChartDefaults {
  try {
    return parseChartDefaults(localStorage.getItem(CHART_DEFAULTS_KEY))
  } catch {
    return { ...DEFAULT_CHART_DEFAULTS }
  }
}

export function writeChartDefaults(defaults: ChartDefaults): void {
  try {
    localStorage.setItem(
      CHART_DEFAULTS_KEY,
      JSON.stringify({
        version: 1,
        variable: defaults.variable,
        hours: defaults.hours,
        horizon: defaults.horizon,
        interval: defaults.interval,
      }),
    )
  } catch {
    /* storage unavailable */
  }
}

export function clearChartDefaults(): void {
  try {
    localStorage.removeItem(CHART_DEFAULTS_KEY)
  } catch {
    /* nothing to remove */
  }
}

/** Reset helpers: one group each, used by the inline confirmations. */
export function resetAppearance(): void {
  writeEnum(THEME_KEY, 'system')
  writeEnum(ACCENT_KEY, 'cielo')
  writeEnum(DENSITY_KEY, 'comfortable')
}

export function resetUnits(): void {
  writeEnum(UNITS_KEY, 'metric')
}

export function resetMotion(): void {
  writeEnum(MOTION_KEY, 'system')
}

/**
 * Remove the explicit basemap choice so it follows the theme again.
 *
 * Writing today's derived value instead would freeze it: a later theme or OS
 * scheme change would keep the light basemap in a dark shell.
 */
export function resetBasemap(): void {
  try {
    localStorage.removeItem(BASEMAP_KEY)
  } catch {
    /* unavailable: the in-memory preference is cleared by the caller */
  }
}

export function resetCharts(): void {
  clearChartDefaults()
}
