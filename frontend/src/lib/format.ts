export type UnitSystem = 'metric' | 'imperial'

/** Placeholder shown whenever the backend legitimately has no value. */
export const EMPTY = '—'

export function isNum(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

/* One formatter per configuration, built on first use. Constructing an
   `Intl.NumberFormat` re-parses locale data (~40 µs measured in Chrome): the
   75-row registry table built 515 of them per render and the three-card panel
   797, for ~20 ms of main-thread work. Formatters are stateless for `format`,
   so caching them removes that cost and changes nothing visible. */
const NUMBER_FORMATS = new Map<number, Intl.NumberFormat>()

function numberFormat(digits: number): Intl.NumberFormat {
  let formatter = NUMBER_FORMATS.get(digits)
  if (!formatter) {
    formatter = new Intl.NumberFormat('es-ES', {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })
    NUMBER_FORMATS.set(digits, formatter)
  }
  return formatter
}

function fixed(value: number, digits: number): string {
  /* `Intl.NumberFormat` renders negative zero as "-0,0", and a station at
     exactly 0 °C read as "-0,0°". Normalise before formatting. */
  const normalized = Object.is(value, -0) ? 0 : value
  return numberFormat(digits).format(normalized)
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  return isNum(value) ? fixed(value, digits) : EMPTY
}

/** Un-grouped whole number — deliberately *not* `fixed(value, 0)`, which groups. */
const INTEGER_FORMAT = new Intl.NumberFormat('es-ES')

export function formatInteger(value: number | null | undefined): string {
  return isNum(value) ? INTEGER_FORMAT.format(value) : EMPTY
}

export function convertTemperature(celsius: number, units: UnitSystem): number {
  return units === 'imperial' ? celsius * 1.8 + 32 : celsius
}

export function formatTemperature(
  celsius: number | null | undefined,
  units: UnitSystem = 'metric',
  digits = 1,
): string {
  if (!isNum(celsius)) return EMPTY
  return `${fixed(convertTemperature(celsius, units), digits)}°`
}

/** Kilometres per hour to the displayed unit; the one place the factor lives. */
export function convertWind(kmh: number, units: UnitSystem): number {
  return units === 'imperial' ? kmh * 0.621371 : kmh
}

export function temperatureUnit(units: UnitSystem): string {
  return units === 'imperial' ? '°F' : '°C'
}

export function windUnit(units: UnitSystem): string {
  return units === 'imperial' ? 'mph' : 'km/h'
}

/** Whole hours elapsed since an ISO timestamp, or null when absent/invalid. */
export function ageInHours(
  iso: string | null | undefined,
  now = Date.now(),
): number | null {
  if (!iso) return null
  const parsed = new Date(iso).getTime()
  if (!Number.isFinite(parsed)) return null
  return Math.max(0, (now - parsed) / 3_600_000)
}

/** Human age of a timestamp: "hace 34 min" / "hace 3 h". */
export function formatAgeHours(iso: string | null | undefined, now = Date.now()): string {
  const hours = ageInHours(iso, now)
  if (hours === null) return EMPTY
  if (hours < 1) return `hace ${formatNumber(Math.max(1, Math.round(hours * 60)), 0)} min`
  return `hace ${formatNumber(Math.round(hours), 0)} h`
}

export function formatWind(kmh: number | null | undefined, units: UnitSystem = 'metric'): string {
  if (!isNum(kmh)) return EMPTY
  const value = units === 'imperial' ? kmh * 0.621371 : kmh
  return `${fixed(value, 1)} ${units === 'imperial' ? 'mph' : 'km/h'}`
}

export function formatPressure(hpa: number | null | undefined, units: UnitSystem = 'metric'): string {
  if (!isNum(hpa)) return EMPTY
  return units === 'imperial' ? `${fixed(hpa * 0.02953, 2)} inHg` : `${fixed(hpa, 1)} hPa`
}

/** Millimetres to the displayed unit; the one place the factor lives. */
export function convertPrecipitation(mm: number, units: UnitSystem): number {
  return units === 'imperial' ? mm * 0.03937 : mm
}

export function formatPrecipitation(
  mm: number | null | undefined,
  units: UnitSystem = 'metric',
): string {
  if (!isNum(mm)) return EMPTY
  return units === 'imperial'
    ? `${fixed(convertPrecipitation(mm, units), 2)} in`
    : `${fixed(mm, 1)} mm`
}

export function formatPercent(value: number | null | undefined, digits = 0): string {
  return isNum(value) ? `${fixed(value, digits)}%` : EMPTY
}

export function formatCount(count: number, singular: string, plural: string): string {
  return `${formatInteger(count)} ${count === 1 ? singular : plural}`
}

/** Locale-correct Spanish latitude: `40.4168` -> `"40,42°N"`, `-34.05` -> `"34,05°S"`. */
export function formatLatitude(lat: number | null | undefined, digits = 2): string {
  if (!isNum(lat)) return EMPTY
  const normalized = Object.is(lat, -0) ? 0 : lat
  const hemi = normalized < 0 ? 'S' : 'N'
  return `${fixed(Math.abs(normalized), digits)}°${hemi}`
}

/** Locale-correct Spanish longitude: `-3.7038` -> `"3,70°O"`, `2.1734` -> `"2,17°E"`. */
export function formatLongitude(lon: number | null | undefined, digits = 2): string {
  if (!isNum(lon)) return EMPTY
  const normalized = Object.is(lon, -0) ? 0 : lon
  const hemi = normalized < 0 ? 'O' : 'E'
  return `${fixed(Math.abs(normalized), digits)}°${hemi}`
}

/** Combined station coordinate pair in Spanish meteorological notation: `"40,42°N · 3,70°O"`. */
export function formatCoordinates(
  lat: number | null | undefined,
  lon: number | null | undefined,
  digits = 2,
): string {
  if (!isNum(lat) || !isNum(lon)) return EMPTY
  return `${formatLatitude(lat, digits)} · ${formatLongitude(lon, digits)}`
}

export function formatSigned(value: number | null | undefined, digits = 2): string {
  if (!isNum(value)) return EMPTY
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  return `${sign}${fixed(Math.abs(value), digits)}`
}

/** The date/time shapes the app formats. One cached formatter per shape+locale. */
const DATE_FORMAT_OPTIONS = {
  date: { day: '2-digit', month: 'short', year: 'numeric' },
  time: { hour: '2-digit', minute: '2-digit' },
  dateTime: { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' },
  tick: { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' },
} as const satisfies Record<string, Intl.DateTimeFormatOptions>

type DateShape = keyof typeof DATE_FORMAT_OPTIONS

const DATE_FORMATS = new Map<string, Intl.DateTimeFormat>()

function dateFormat(shape: DateShape, locale: string): Intl.DateTimeFormat {
  const key = `${shape}|${locale}`
  let formatter = DATE_FORMATS.get(key)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat(locale, DATE_FORMAT_OPTIONS[shape])
    DATE_FORMATS.set(key, formatter)
  }
  return formatter
}

export function formatDate(iso: string | null | undefined, locale = 'es-ES'): string {
  if (!iso) return EMPTY
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return EMPTY
  return dateFormat('date', locale).format(date)
}

export function formatTime(iso: string | null | undefined, locale = 'es-ES'): string {
  if (!iso) return EMPTY
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return EMPTY
  return dateFormat('time', locale).format(date)
}

export function formatDateTime(iso: string | null | undefined, locale = 'es-ES'): string {
  if (!iso) return EMPTY
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return EMPTY
  return dateFormat('dateTime', locale).format(date)
}

/** Chart x-axis tick: epoch milliseconds -> "dd MMM HH:mm". */
export function formatDateTimeMs(ms: number, locale = 'es-ES'): string {
  return formatDateTime(new Date(ms).toISOString(), locale)
}

/**
 * Compact axis tick: `12/12 12:00`.
 *
 * The chart axis has ~330 px on a phone; the long form ("12 dic, 11:00") put two
 * 78 px labels 68 px apart and they overlapped. Numeric day/month is 12
 * characters and monospaced, so the ticks stay aligned and readable.
 */
export function formatTickDateTimeMs(ms: number, locale = 'es-ES'): string {
  return dateFormat('tick', locale).format(new Date(ms)).replace(',', '')
}

export function formatRelative(
  iso: string | null | undefined,
  locale = 'es-ES',
  style: 'long' | 'short' = 'long',
): string {
  if (!iso) return EMPTY
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return EMPTY
  const diffMinutes = Math.round((date.getTime() - Date.now()) / 60_000)
  // `short` is for dense tables on a phone: "hace 18 min" instead of
  // "hace 18 minutos", which is what pushed the station row past 360 px.
  const formatter = relativeFormat(locale, style)
  const abs = Math.abs(diffMinutes)
  if (abs < 60) return formatter.format(diffMinutes, 'minute')
  if (abs < 60 * 24) return formatter.format(Math.round(diffMinutes / 60), 'hour')
  return formatter.format(Math.round(diffMinutes / (60 * 24)), 'day')
}

/* Keyed on style+locale: `formatRelative` ran per station row, per render. */
const RELATIVE_FORMATS = new Map<string, Intl.RelativeTimeFormat>()

function relativeFormat(locale: string, style: 'long' | 'short'): Intl.RelativeTimeFormat {
  const key = `${style}|${locale}`
  let formatter = RELATIVE_FORMATS.get(key)
  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(locale, { numeric: 'auto', style })
    RELATIVE_FORMATS.set(key, formatter)
  }
  return formatter
}

const COMPASS = [
  'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
  'S', 'SSO', 'SO', 'OSO', 'O', 'ONO', 'NO', 'NNO',
]

export function compassPoint(degrees: number | null | undefined): string {
  if (!isNum(degrees)) return EMPTY
  const index = Math.round((((degrees % 360) + 360) % 360) / 22.5) % 16
  return COMPASS[index]
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

/* ------------------------------------------------------------------------- *
 * Canonical precision and chart metric formatting (docs/app-rethink.md §3).
 *
 * One number of decimals per quantity, held everywhere: temperature 1 dp,
 * error 2 dp, skill 2 dp, percentages 0–1 dp. Charts round their axis ticks
 * (the unit and the precision live in the readout/tooltip, once) but never
 * invent their own precision.
 * ------------------------------------------------------------------------- */

export const PRECISION = {
  temperature: 1,
  error: 2,
  skill: 2,
  /** Humidity, coverage, completeness: whole percent. */
  percent: 0,
  /** Probability / confidence / interval level: 1 dp. */
  probability: 1,
  wind: 1,
  precipitation: 1,
  pressure: 1,
} as const

/** The metrics the charts can plot. */
export type Metric = 'temperature' | 'wind' | 'precipitation'

export const METRIC_DIGITS: Record<Metric, number> = {
  temperature: PRECISION.temperature,
  wind: PRECISION.wind,
  precipitation: PRECISION.precipitation,
}

/** Axis ticks round for legibility; the axis title carries the unit. */
export const METRIC_TICK_DIGITS: Record<Metric, number> = {
  temperature: 0,
  wind: 0,
  precipitation: 1,
}

export function precipitationUnit(units: UnitSystem = 'metric'): string {
  return units === 'imperial' ? 'in' : 'mm'
}

/** Unit label of a metric in the active unit system: "°C" / "km/h" / "mm". */
export function metricUnit(metric: Metric, units: UnitSystem = 'metric'): string {
  if (metric === 'temperature') return temperatureUnit(units)
  if (metric === 'wind') return windUnit(units)
  return precipitationUnit(units)
}

/**
 * Value + unit for a tooltip, axis label or readout: "21,4 °C".
 *
 * The value is expected already in the display unit system — chart rows convert
 * when they are built, so render-time formatting never converts twice.
 */
export function formatMetric(
  value: number | null | undefined,
  metric: Metric,
  units: UnitSystem = 'metric',
  digits: number = METRIC_DIGITS[metric],
): string {
  return isNum(value) ? `${fixed(value, digits)} ${metricUnit(metric, units)}` : EMPTY
}

/** Axis tick without its unit: "21" / "1,2". */
export function formatMetricTick(
  value: number | null | undefined,
  metric: Metric,
  digits: number = METRIC_TICK_DIGITS[metric],
): string {
  return isNum(value) ? fixed(value, digits) : EMPTY
}

/** Signed model error with its unit at the canonical 2 dp: "+0,42 °C". */
export function formatError(
  value: number | null | undefined,
  unit: string,
  digits: number = PRECISION.error,
): string {
  return isNum(value) ? `${formatSigned(value, digits)} ${unit}` : EMPTY
}

/** Chart data key → metric: the one place the mapping lives. */
export function metricForSeries(dataKey: string | number | undefined): Metric {
  if (dataKey === 'precipitation') return 'precipitation'
  if (dataKey === 'wind') return 'wind'
  return 'temperature'
}
