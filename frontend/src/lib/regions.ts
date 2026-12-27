import type { CitySeries, DiurnalCell } from '@/api/schemas'
import type { DiurnalRow } from '@/lib/analytics'
import { isNum, type UnitSystem } from '@/lib/format'

export type RegionPresetId = 'all' | 'norte' | 'centro' | 'mediterraneo' | 'sur' | 'canarias'

export interface RegionPreset {
  id: RegionPresetId
  label: string
}

export const REGION_PRESETS: readonly RegionPreset[] = [
  { id: 'all', label: 'Todas' },
  { id: 'norte', label: 'Norte' },
  { id: 'centro', label: 'Centro' },
  { id: 'mediterraneo', label: 'Mediterráneo' },
  { id: 'sur', label: 'Sur' },
  { id: 'canarias', label: 'Canarias' },
]

/** Default 5-city national transect for new Diurnal widgets. */
export const DEFAULT_DIURNAL_CITIES = ['Madrid', 'Barcelona', 'Sevilla', 'Bilbao', 'Palma'] as const

/** Default 5-city comparison set for RangeCompareChart widgets. */
export const DEFAULT_COMPARE_CITIES = [
  'Madrid',
  'Barcelona',
  'Sevilla',
  'Bilbao',
  'Valencia',
] as const

const CANONICAL_REGION: Record<string, Exclude<RegionPresetId, 'all'>> = {
  Bilbao: 'norte',
  Vigo: 'norte',
  Santander: 'norte',
  Oviedo: 'norte',
  'A Coruña': 'norte',
  'San Sebastián': 'norte',
  Pamplona: 'norte',
  Logroño: 'norte',
  Madrid: 'centro',
  Zaragoza: 'centro',
  Valladolid: 'centro',
  Toledo: 'centro',
  Salamanca: 'centro',
  Burgos: 'centro',
  Barcelona: 'mediterraneo',
  Valencia: 'mediterraneo',
  Paterna: 'mediterraneo',
  Alicante: 'mediterraneo',
  Murcia: 'mediterraneo',
  Palma: 'mediterraneo',
  Castellón: 'mediterraneo',
  Tarragona: 'mediterraneo',
  Girona: 'mediterraneo',
  Lleida: 'mediterraneo',
  Sevilla: 'sur',
  Malaga: 'sur',
  Málaga: 'sur',
  Granada: 'sur',
  Almería: 'sur',
  Almeria: 'sur',
  'El Ejido': 'sur',
  Córdoba: 'sur',
  Cádiz: 'sur',
  Huelva: 'sur',
  Jaén: 'sur',
  'Las Palmas': 'canarias',
  'Santa Cruz de Tenerife': 'canarias',
}

export interface GeoCity {
  name: string
  latitude: number
  longitude: number
}

/**
 * Dynamically classify any Spanish station into one of the five geographic
 * regions so presets scale cleanly whether `/cities` holds 14 or 52 stations.
 */
export function classifyCityRegion(city: GeoCity): Exclude<RegionPresetId, 'all'> {
  const mapped = CANONICAL_REGION[city.name]
  if (mapped) return mapped
  if (city.latitude < 30 && city.longitude < -13) return 'canarias'
  if (city.latitude >= 41.9 && city.longitude < 0.2) return 'norte'
  if (city.latitude < 38.2 && city.longitude < -1.15) return 'sur'
  if (city.longitude >= -1.15 && city.latitude < 42.6) return 'mediterraneo'
  return 'centro'
}

export function citiesForRegion(preset: RegionPresetId, cities: readonly GeoCity[]): string[] {
  if (preset === 'all') return cities.map((city) => city.name)
  return cities.filter((city) => classifyCityRegion(city) === preset).map((city) => city.name)
}

/**
 * Pick a clean default city subset from the live registry without ever returning
 * unknown slugs or dumping every station blindly.
 */
export function resolveDefaultCities(
  availableNames: readonly string[],
  preferred: readonly string[] = DEFAULT_DIURNAL_CITIES,
  count = 5,
): string[] {
  if (availableNames.length === 0) return []
  const availableSet = new Set(availableNames)
  const picked: string[] = []
  const seen = new Set<string>()

  for (const name of preferred) {
    if (picked.length >= count) break
    if (availableSet.has(name) && !seen.has(name)) {
      picked.push(name)
      seen.add(name)
    }
  }
  for (const name of availableNames) {
    if (picked.length >= count) break
    if (!seen.has(name)) {
      picked.push(name)
      seen.add(name)
    }
  }
  return picked
}

/**
 * Convert a temperature *difference* (`ΔT`) between °C and °F.
 * Never adds 32 — a 10 °C diurnal swing is 18 °F, not 50 °F.
 */
export function convertTemperatureDelta(deltaC: number, units: UnitSystem): number {
  return units === 'imperial' ? deltaC * 1.8 : deltaC
}

export interface EnhancedDiurnalRow extends DiurnalRow {
  minTemp: number | null
  maxTemp: number | null
  /** Diurnal thermal swing `maxTemp - minTemp` in °C (null when < 2 valid hours). */
  amplitude: number | null
  coolestHour: number | null
  warmestHour: number | null
}

/** Enrich each city × 24h row with min/max hours and diurnal thermal swing. */
export function enrichDiurnalRows(rows: readonly DiurnalRow[]): EnhancedDiurnalRow[] {
  return rows.map((row) => {
    let minTemp: number | null = null
    let maxTemp: number | null = null
    let coolestHour: number | null = null
    let warmestHour: number | null = null
    let validHours = 0

    for (let hour = 0; hour < row.values.length; hour += 1) {
      const value = row.values[hour]
      if (!isNum(value)) continue
      validHours += 1
      if (minTemp === null || value < minTemp) {
        minTemp = value
        coolestHour = hour
      }
      if (maxTemp === null || value > maxTemp) {
        maxTemp = value
        warmestHour = hour
      }
    }

    const amplitude =
      validHours >= 2 && minTemp !== null && maxTemp !== null ? maxTemp - minTemp : null

    return {
      ...row,
      minTemp,
      maxTemp,
      amplitude,
      coolestHour,
      warmestHour,
    }
  })
}

const HOUR_FORMATTERS = new Map<string, Intl.DateTimeFormat>()

function localHourInZone(iso: string, timeZone: string): number | null {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return null
  let formatter = HOUR_FORMATTERS.get(timeZone)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat('en-GB', {
      timeZone,
      hour: '2-digit',
      hourCycle: 'h23',
    })
    HOUR_FORMATTERS.set(timeZone, formatter)
  }
  const hour = Number.parseInt(formatter.format(date), 10)
  return Number.isFinite(hour) && hour >= 0 && hour < 24 ? hour : null
}

function zoneForLongitude(lon: number | null | undefined): string {
  return isNum(lon) && lon < -13 ? 'Atlantic/Canary' : 'Europe/Madrid'
}

/**
 * Derive `DiurnalCell[]` directly from `/weather/series` hourly observations.
 * Powers 24 h / 72 h time-lapse windows and provides seamless fallback for <= 7 d.
 */
export function buildDiurnalCellsFromSeries(
  seriesList: readonly CitySeries[],
  cityRegistry?: readonly GeoCity[],
): DiurnalCell[] {
  const lonByCity = new Map<string, number>()
  if (cityRegistry) {
    for (const city of cityRegistry) lonByCity.set(city.name, city.longitude)
  }

  const cells: DiurnalCell[] = []
  for (const entry of seriesList) {
    const sums = Array.from({ length: 24 }, () => 0)
    const counts = Array.from({ length: 24 }, () => 0)
    const cityLon = lonByCity.get(entry.city)

    for (const point of entry.points) {
      if (!isNum(point.temperature)) continue
      const tz = zoneForLongitude(point.longitude ?? cityLon)
      const hour = localHourInZone(point.observed_at, tz)
      if (hour === null) continue
      sums[hour] += point.temperature
      counts[hour] += 1
    }

    for (let hour = 0; hour < 24; hour += 1) {
      if (counts[hour] === 0) continue
      cells.push({
        city: entry.city,
        hour,
        tmean: sums[hour] / counts[hour],
        n: counts[hour],
      })
    }
  }
  return cells
}
