import { clamp, compassPoint, EMPTY, formatInteger } from '@/lib/format'

/**
 * Pure NOAA Global Monitoring Division solar position & twilight solver
 * (Spencer 1971 / Meeus). Zero external dependencies; handles Spain mainland
 * (`Europe/Madrid`) and Canary Islands (`Atlantic/Canary`) DST cleanly.
 */

const DEG2RAD = Math.PI / 180
const RAD2DEG = 180 / Math.PI
const DAY_MS = 86_400_000

const ZENITH_CIVIL = 96.0
const ZENITH_SUNRISE = 90.833
const ZENITH_GOLDEN = 84.0

export type SolarPhase = 'day' | 'golden' | 'twilight' | 'night'

export interface SolarPosition {
  altitudeDeg: number
  azimuthDeg: number
  compassLabel: string
  phase: SolarPhase
}

export interface SolarCurveSample extends SolarPosition {
  /** Minutes elapsed since station local 00:00 (`0..1440`). */
  minuteOfDay: number
  date: Date
}

export interface SolarDaySummary {
  timeZone: string
  civilDawn: Date | null
  sunrise: Date | null
  goldenMorningEnd: Date | null
  solarNoon: Date
  goldenEveningStart: Date | null
  sunset: Date | null
  civilDusk: Date | null
  maxAltitudeDeg: number
  daylightMinutes: number
  daylightDeltaVsYesterdayMinutes: number
  current: SolarPosition
  currentMinuteOfDay: number
  remainingDaylightMinutes: number | null
  minutesUntilSunrise: number | null
  phaseLabel: string
  phaseTone: 'warn' | 'accent' | 'ok' | 'neutral'
  countdownLabel: string
}

/** Resolve Spanish station IANA timezone from station longitude. */
export function stationTimeZone(longitude: number): 'Atlantic/Canary' | 'Europe/Madrid' {
  return longitude < -13 ? 'Atlantic/Canary' : 'Europe/Madrid'
}

const TIME_ZONE_FORMATS = new Map<string, Intl.DateTimeFormat>()

/** Format a Date as `HH:mm` in an explicit IANA timezone (cached formatter). */
export function formatTimeInZone(
  date: Date | null | undefined,
  timeZone: string,
  locale = 'es-ES',
): string {
  if (!date || Number.isNaN(date.getTime())) return EMPTY
  const key = `${timeZone}|${locale}`
  let formatter = TIME_ZONE_FORMATS.get(key)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat(locale, {
      timeZone,
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    })
    TIME_ZONE_FORMATS.set(key, formatter)
  }
  return formatter.format(date)
}

/** Format a duration in whole minutes as `"9 h 44 min"` or `"42 min"`. */
export function formatDurationMinutes(minutes: number | null | undefined): string {
  if (typeof minutes !== 'number' || !Number.isFinite(minutes)) return EMPTY
  const total = Math.max(0, Math.round(minutes))
  const hours = Math.floor(total / 60)
  const mins = total % 60
  if (hours === 0) return `${formatInteger(mins)} min`
  if (mins === 0) return `${formatInteger(hours)} h`
  return `${formatInteger(hours)} h ${formatInteger(mins)} min`
}

/** Format a signed minute change like `"+2 min"` or `"−1 min"`. */
export function formatSignedMinutes(deltaMinutes: number | null | undefined): string {
  if (typeof deltaMinutes !== 'number' || !Number.isFinite(deltaMinutes)) return EMPTY
  const rounded = Math.round(deltaMinutes)
  if (rounded === 0) return '0 min'
  const sign = rounded > 0 ? '+' : '−'
  return `${sign}${formatInteger(Math.abs(rounded))} min`
}

const PARTS_FORMATS = new Map<string, Intl.DateTimeFormat>()

function zoneCalendarParts(date: Date, timeZone: string): {
  year: number
  month: number
  day: number
  hour: number
  minute: number
} {
  let formatter = PARTS_FORMATS.get(timeZone)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat('en-GB', {
      timeZone,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    })
    PARTS_FORMATS.set(timeZone, formatter)
  }
  const parts = formatter.formatToParts(date)
  const pick = (type: string) => Number.parseInt(parts.find((p) => p.type === type)?.value ?? '0', 10)
  return {
    year: pick('year'),
    month: pick('month'),
    day: pick('day'),
    hour: pick('hour') % 24,
    minute: pick('minute'),
  }
}

/** Find the UTC epoch ms corresponding to local `00:00` of `date` in `timeZone`. */
export function localMidnightUtcMs(date: Date, timeZone: string): number {
  const { year, month, day } = zoneCalendarParts(date, timeZone)
  /* Start with UTC midnight of that calendar day and adjust by the zone's offset
     at that approximate instant (one refinement step handles DST transitions). */
  let guess = Date.UTC(year, month - 1, day, 0, 0, 0)
  for (let i = 0; i < 2; i += 1) {
    const local = zoneCalendarParts(new Date(guess), timeZone)
    const asUtc = Date.UTC(local.year, local.month - 1, local.day, local.hour, local.minute, 0)
    const targetUtc = Date.UTC(year, month - 1, day, 0, 0, 0)
    guess += targetUtc - asUtc
  }
  return guess
}

function isLeapYear(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0
}

function dayOfYearUtc(year: number, month: number, day: number): number {
  const start = Date.UTC(year, 0, 1)
  const current = Date.UTC(year, month - 1, day)
  return Math.floor((current - start) / DAY_MS) + 1
}

function solarGeometry(year: number, doy: number, utcHours: number): {
  eqtimeMin: number
  declRad: number
} {
  const daysInYear = isLeapYear(year) ? 366 : 365
  const gamma = ((2 * Math.PI) / daysInYear) * (doy - 1 + (utcHours - 12) / 24)
  const eqtimeMin =
    229.18 *
    (0.000075 +
      0.001868 * Math.cos(gamma) -
      0.032077 * Math.sin(gamma) -
      0.014615 * Math.cos(2 * gamma) -
      0.040849 * Math.sin(2 * gamma))
  const declRad =
    0.006918 -
    0.399912 * Math.cos(gamma) +
    0.070257 * Math.sin(gamma) -
    0.006758 * Math.cos(2 * gamma) +
    0.000907 * Math.sin(2 * gamma) -
    0.002697 * Math.cos(3 * gamma) +
    0.00148 * Math.sin(3 * gamma)
  return { eqtimeMin, declRad }
}

export function classifySolarPhase(altitudeDeg: number): SolarPhase {
  if (altitudeDeg >= 6) return 'day'
  if (altitudeDeg >= -0.833) return 'golden'
  if (altitudeDeg >= -6) return 'twilight'
  return 'night'
}

export function solarPhaseMeta(phase: SolarPhase): {
  label: string
  tone: 'warn' | 'accent' | 'ok' | 'neutral'
} {
  if (phase === 'day') return { label: 'Luz diurna', tone: 'warn' }
  if (phase === 'golden') return { label: 'Hora dorada', tone: 'warn' }
  if (phase === 'twilight') return { label: 'Crepúsculo', tone: 'accent' }
  return { label: 'Noche', tone: 'neutral' }
}

/** Instantaneous solar altitude, azimuth and phase for `(date, lat, lon)`. */
export function solarPosition(date: Date, lat: number, lon: number): SolarPosition {
  const year = date.getUTCFullYear()
  const doy = dayOfYearUtc(year, date.getUTCMonth() + 1, date.getUTCDate())
  const utcHours =
    date.getUTCHours() + date.getUTCMinutes() / 60 + date.getUTCSeconds() / 3600
  const { eqtimeMin, declRad } = solarGeometry(year, doy, utcHours)

  const tst = (((utcHours * 60 + eqtimeMin + 4 * lon) % 1440) + 1440) % 1440
  const haDeg = tst / 4 - 180
  const haRad = haDeg * DEG2RAD
  const latRad = clamp(lat, -89.9, 89.9) * DEG2RAD

  const sinAlt = clamp(
    Math.sin(latRad) * Math.sin(declRad) +
      Math.cos(latRad) * Math.cos(declRad) * Math.cos(haRad),
    -1,
    1,
  )
  const altRad = Math.asin(sinAlt)
  const altitudeDeg = altRad * RAD2DEG

  const cosAlt = Math.cos(altRad)
  let azimuthDeg = 180
  if (cosAlt > 1e-6) {
    const cosAz = clamp(
      (Math.sin(declRad) - Math.sin(latRad) * sinAlt) / (Math.cos(latRad) * cosAlt),
      -1,
      1,
    )
    const az0 = Math.acos(cosAz) * RAD2DEG
    azimuthDeg = haDeg > 0 ? (360 - az0) % 360 : az0
  }

  return {
    altitudeDeg,
    azimuthDeg,
    compassLabel: compassPoint(azimuthDeg),
    phase: classifySolarPhase(altitudeDeg),
  }
}

function solveCrossingUtcMinutes(
  year: number,
  doy: number,
  lat: number,
  lon: number,
  zenithDeg: number,
  isRising: boolean,
): number | null {
  const latRad = clamp(lat, -89.9, 89.9) * DEG2RAD
  const zenithRad = zenithDeg * DEG2RAD

  const solveAt = (utcHours: number): number | null => {
    const { eqtimeMin, declRad } = solarGeometry(year, doy, utcHours)
    const denom = Math.cos(latRad) * Math.cos(declRad)
    if (Math.abs(denom) < 1e-9) return null
    const cosH = Math.cos(zenithRad) / denom - Math.tan(latRad) * Math.tan(declRad)
    if (cosH > 1 || cosH < -1) return null
    const haDeg = Math.acos(clamp(cosH, -1, 1)) * RAD2DEG
    const noonUtcMin = 720 - 4 * lon - eqtimeMin
    return isRising ? noonUtcMin - 4 * haDeg : noonUtcMin + 4 * haDeg
  }

  const first = solveAt(12)
  if (first === null) return null
  const refined = solveAt(first / 60)
  return refined ?? first
}

function daySolarEvents(year: number, month: number, day: number, lat: number, lon: number) {
  const doy = dayOfYearUtc(year, month, day)
  const utcDayStart = Date.UTC(year, month - 1, day, 0, 0, 0)
  const toDate = (utcMinutes: number | null): Date | null =>
    utcMinutes === null ? null : new Date(utcDayStart + Math.round(utcMinutes * 60_000))

  const { eqtimeMin, declRad } = solarGeometry(year, doy, 12)
  const noonUtcMin = 720 - 4 * lon - eqtimeMin
  const solarNoon = new Date(utcDayStart + Math.round(noonUtcMin * 60_000))
  const maxAltitudeDeg = 90 - Math.abs(clamp(lat, -89.9, 89.9) - declRad * RAD2DEG)

  const sunriseMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_SUNRISE, true)
  const sunsetMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_SUNRISE, false)
  const civilDawnMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_CIVIL, true)
  const civilDuskMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_CIVIL, false)
  const goldenMorningMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_GOLDEN, true)
  const goldenEveningMin = solveCrossingUtcMinutes(year, doy, lat, lon, ZENITH_GOLDEN, false)

  let daylightMinutes = 0
  if (sunriseMin !== null && sunsetMin !== null) {
    daylightMinutes = Math.max(0, sunsetMin - sunriseMin)
  } else if (maxAltitudeDeg > -0.833) {
    daylightMinutes = 1440
  }

  return {
    civilDawn: toDate(civilDawnMin),
    sunrise: toDate(sunriseMin),
    goldenMorningEnd: toDate(goldenMorningMin),
    solarNoon,
    goldenEveningStart: toDate(goldenEveningMin),
    sunset: toDate(sunsetMin),
    civilDusk: toDate(civilDuskMin),
    maxAltitudeDeg,
    daylightMinutes,
  }
}

/** Full astronomical summary for the station's local calendar day at `date`. */
export function computeSolarDay(date: Date, lat: number, lon: number): SolarDaySummary {
  const timeZone = stationTimeZone(lon)
  const local = zoneCalendarParts(date, timeZone)
  const today = daySolarEvents(local.year, local.month, local.day, lat, lon)

  const yesterdayRef = new Date(Date.UTC(local.year, local.month - 1, local.day) - DAY_MS)
  const yesterday = daySolarEvents(
    yesterdayRef.getUTCFullYear(),
    yesterdayRef.getUTCMonth() + 1,
    yesterdayRef.getUTCDate(),
    lat,
    lon,
  )

  const current = solarPosition(date, lat, lon)
  const currentMinuteOfDay = local.hour * 60 + local.minute
  const nowMs = date.getTime()

  let remainingDaylightMinutes: number | null = null
  let minutesUntilSunrise: number | null = null
  let countdownLabel = 'Ciclo solar continuo'

  if (today.sunrise && today.sunset) {
    const sunriseMs = today.sunrise.getTime()
    const sunsetMs = today.sunset.getTime()
    if (nowMs >= sunriseMs && nowMs <= sunsetMs) {
      remainingDaylightMinutes = Math.max(0, Math.round((sunsetMs - nowMs) / 60_000))
      countdownLabel = `Quedan ${formatDurationMinutes(remainingDaylightMinutes)} de luz`
    } else if (nowMs < sunriseMs) {
      minutesUntilSunrise = Math.max(0, Math.round((sunriseMs - nowMs) / 60_000))
      countdownLabel = `Amanece en ${formatDurationMinutes(minutesUntilSunrise)}`
    } else {
      const tomorrowRef = new Date(Date.UTC(local.year, local.month - 1, local.day) + DAY_MS)
      const tomorrow = daySolarEvents(
        tomorrowRef.getUTCFullYear(),
        tomorrowRef.getUTCMonth() + 1,
        tomorrowRef.getUTCDate(),
        lat,
        lon,
      )
      if (tomorrow.sunrise) {
        minutesUntilSunrise = Math.max(
          0,
          Math.round((tomorrow.sunrise.getTime() - nowMs) / 60_000),
        )
        countdownLabel = `Amanece en ${formatDurationMinutes(minutesUntilSunrise)}`
      } else {
        countdownLabel = 'Sol bajo el horizonte'
      }
    }
  }

  const meta = solarPhaseMeta(current.phase)

  return {
    timeZone,
    ...today,
    daylightDeltaVsYesterdayMinutes: today.daylightMinutes - yesterday.daylightMinutes,
    current,
    currentMinuteOfDay,
    remainingDaylightMinutes,
    minutesUntilSunrise,
    phaseLabel: meta.label,
    phaseTone: meta.tone,
    countdownLabel,
  }
}

/** Sample `steps + 1` points across local `00:00..24:00` for the horizon SVG arc. */
export function sampleSolarCurve(
  date: Date,
  lat: number,
  lon: number,
  steps = 48,
): SolarCurveSample[] {
  const timeZone = stationTimeZone(lon)
  const midnightMs = localMidnightUtcMs(date, timeZone)
  const safeSteps = Math.max(12, Math.trunc(steps))
  const samples: SolarCurveSample[] = []

  for (let i = 0; i <= safeSteps; i += 1) {
    const minuteOfDay = (i / safeSteps) * 1440
    const sampleDate = new Date(midnightMs + Math.round(minuteOfDay * 60_000))
    samples.push({
      minuteOfDay,
      date: sampleDate,
      ...solarPosition(sampleDate, lat, lon),
    })
  }
  return samples
}
