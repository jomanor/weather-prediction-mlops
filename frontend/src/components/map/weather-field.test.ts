import { describe, expect, it } from 'vitest'

import {
  WEATHER_PREVIEW_OPTIONS,
  buildWeatherField,
  dewPointC,
  type WeatherStationSample,
} from '@/components/map/weather-field'

const SAMPLE_STATIONS: WeatherStationSample[] = [
  {
    lat: 43.26,
    lon: -2.93,
    temperature: 14,
    relative_humidity: 91,
    precipitation: 3.6,
    cloud_cover: 92,
    weather_code: 65,
    wind_speed: 22,
    wind_direction: 315,
    is_day: 1,
  },
  {
    lat: 41.65,
    lon: -4.72,
    temperature: 8,
    relative_humidity: 96,
    precipitation: 0,
    cloud_cover: 65,
    weather_code: 45,
    wind_speed: 4,
    wind_direction: 90,
    is_day: 1,
  },
  {
    lat: 37.39,
    lon: -5.98,
    temperature: 26,
    relative_humidity: 32,
    precipitation: 0,
    cloud_cover: 8,
    weather_code: 0,
    wind_speed: 8,
    wind_direction: 180,
    is_day: 1,
  },
  {
    lat: 39.57,
    lon: 2.65,
    temperature: 17,
    relative_humidity: 88,
    precipitation: 4.5,
    cloud_cover: 95,
    weather_code: 95,
    wind_speed: 42,
    wind_direction: 240,
    is_day: 1,
  },
]

function nearestCellOffset(
  field: ReturnType<typeof buildWeatherField>,
  lat: number,
  lon: number,
): number {
  const r = Math.min(field.rows - 1, Math.max(0, Math.round((lat - field.bounds.south) / field.step)))
  const c = Math.min(field.cols - 1, Math.max(0, Math.round((lon - field.bounds.west) / field.step)))
  return (r * field.cols + c) * 4
}

describe('Magnus-Tetens dewPointC', () => {
  it('equals dry-bulb temperature at 100 % RH and decreases cleanly as air dries', () => {
    expect(dewPointC(20, 100)).toBeCloseTo(20, 2)
    expect(dewPointC(20, 50)).toBeCloseTo(9.26, 1)
    expect(dewPointC(10, 95)).toBeCloseTo(9.22, 1)
    expect(dewPointC(25, 0)).toBeLessThan(25)
  })
})

describe('buildWeatherField', () => {
  it('encodes rain, cloud, mist, sun and storm channels locally over real stations', () => {
    const field = buildWeatherField(SAMPLE_STATIONS, 'live')
    expect(field.stationCount).toBe(4)
    expect(field.texA.length).toBe(field.cols * field.rows * 4)
    expect(field.texB.length).toBe(field.cols * field.rows * 4)
    expect(field.windTex.length).toBe(field.cols * field.rows * 4)

    /* Bilbao: heavy rain + high clouds + strong confidence. */
    const bilbao = nearestCellOffset(field, 43.26, -2.93)
    expect(field.texA[bilbao]).toBeGreaterThan(150) // rain
    expect(field.texA[bilbao + 1]).toBeGreaterThan(180) // cloud
    expect(field.texA[bilbao + 3]).toBeGreaterThan(240) // confidence

    /* Valladolid: WMO 45 fog -> high mist channel. */
    const valladolid = nearestCellOffset(field, 41.65, -4.72)
    expect(field.texA[valladolid + 2]).toBeGreaterThan(140)

    /* Sevilla: clear daytime -> warm sunny sheen, near-zero rain. */
    const sevilla = nearestCellOffset(field, 37.39, -5.98)
    expect(field.texB[sevilla]).toBeGreaterThan(150) // sun
    expect(field.texA[sevilla]).toBeLessThan(40) // rain

    /* Palma: WMO 95 thunderstorm -> storm channel active. */
    const palma = nearestCellOffset(field, 39.57, 2.65)
    expect(field.texB[palma + 2]).toBeGreaterThan(120)
  })

  it('applies preview overrides while keeping empty ocean confidence tapered to zero', () => {
    expect(WEATHER_PREVIEW_OPTIONS.map((o) => o.id)).toEqual([
      'live',
      'rain',
      'storm',
      'mist',
      'cloudy',
      'snow',
      'sunny',
    ])

    const snowPreview = buildWeatherField(SAMPLE_STATIONS, 'snow')
    const sevilla = nearestCellOffset(snowPreview, 37.39, -5.98)
    expect(snowPreview.texB[sevilla + 1]).toBeGreaterThan(120) // snow channel active
    expect(snowPreview.texA[sevilla]).toBe(0) // liquid rain off

    /* Empty station list produces neutral zero-bias wind texture and zero confidence. */
    const empty = buildWeatherField([], 'rain')
    expect(empty.stationCount).toBe(0)
    expect(empty.texA[3]).toBe(0)
    expect(empty.windTex[0]).toBe(128)
    expect(empty.windTex[1]).toBe(128)
  })
})
