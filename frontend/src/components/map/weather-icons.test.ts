import { describe, expect, it } from 'vitest'

import { WEATHER_ICONS, type WeatherIconName } from '@/lib/weather'
import {
  WEATHER_SVG_BODIES,
  aircraftIconDataUrl,
  weatherIconDataUrl,
} from '@/components/map/weather-icons'

describe('weather-icons static SVG builders', () => {
  it('covers every WeatherIconName defined in lib/weather without react-dom/server', () => {
    const expected = Object.keys(WEATHER_ICONS).sort()
    const actual = Object.keys(WEATHER_SVG_BODIES).sort()
    expect(actual).toEqual(expected)

    for (const name of actual as WeatherIconName[]) {
      const url = weatherIconDataUrl(name)
      expect(url.startsWith('data:image/svg+xml;charset=utf-8,')).toBe(true)
      const decoded = decodeURIComponent(url.slice('data:image/svg+xml;charset=utf-8,'.length))
      expect(decoded).toContain('<svg ')
      expect(decoded).toContain('viewBox="0 0 24 24"')
      expect(decoded).toContain('</svg>')
    }
  })

  it('builds a valid north-aligned aircraft chevron SVG data URL', () => {
    const decoded = decodeURIComponent(
      aircraftIconDataUrl().slice('data:image/svg+xml;charset=utf-8,'.length),
    )
    expect(decoded).toContain('<polygon ')
    expect(decoded).toContain('12 2')
  })
})
