import type { ReactNode } from 'react'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Panel } from '@/components/ui/Panel'
import { cn } from '@/lib/cn'
import {
  compassPoint,
  formatDateTime,
  formatPercent,
  formatPrecipitation,
  formatPressure,
  formatRelative,
  formatTemperature,
  formatWind,
  isNum,
} from '@/lib/format'
import { describeWeather, toneClass } from '@/lib/weather'

/**
 * The observation header strip: condition, temperature and every secondary
 * metric on one wrapping row, with the coordinates and the observation age at
 * the end. The city itself is the page heading directly above, so the strip
 * does not repeat it. All six secondary metrics are visible at every width —
 * the old `<details>` disclosure saved a row at the cost of hiding pressure,
 * rain and cloud from the page's first screen.
 */
export function CurrentConditions({ station }: { station: CurrentWeather }) {
  const { units } = usePreferences()
  /* `is_day` belongs to the station, so the icon is right for Pasadena even when
     the viewer's own clock says something else. */
  const weather = describeWeather(station.weather_code, station.is_day)
  const WeatherIcon = weather.icon

  return (
    <Panel className="px-4 py-3">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <WeatherIcon
            className={cn('h-6 w-6 shrink-0', toneClass[weather.tone])}
            strokeWidth={1.5}
          />
          <span className="nums text-hero font-medium leading-none tracking-[-0.02em] text-fg">
            {formatTemperature(station.temperature, units).replace('°', '')}
            <span className="text-fg-3">°</span>
          </span>
          <span className="text-label text-fg-2">{weather.label}</span>
        </div>

        <dl className="flex min-w-0 flex-wrap items-baseline gap-x-4 gap-y-1">
          <Fact label="Sensación">
            {formatTemperature(station.apparent_temperature, units)}
          </Fact>
          <Fact label="Humedad">{formatPercent(station.humidity)}</Fact>
          <Fact label="Presión">{formatPressure(station.pressure, units)}</Fact>
          <Fact label="Precipitación">{formatPrecipitation(station.precipitation, units)}</Fact>
          <Fact label="Nubosidad">{formatPercent(station.cloud_cover)}</Fact>
          <Fact label="Viento">
            {formatWind(station.wind_speed, units)}
            {isNum(station.wind_direction) ? (
              <span className="text-fg-3"> {compassPoint(station.wind_direction)}</span>
            ) : null}
          </Fact>
        </dl>

        <div className="min-w-0 sm:ml-auto">
          <div className="flex flex-wrap items-baseline gap-x-2">
            <span className="label">Observación</span>
            <span className="nums text-label text-fg-3">
              {isNum(station.latitude) ? `${station.latitude.toFixed(2)}°N` : '—'} ·{' '}
              {isNum(station.longitude) ? `${station.longitude.toFixed(2)}°E` : '—'}
            </span>
          </div>
          <div className="mt-0.5 flex flex-wrap items-baseline gap-x-2">
            <span className="label">Registrado</span>
            <span className="nums text-label text-fg-2">{formatDateTime(station.observed_at)}</span>
            {/* The age is the fact (S10): one line, no pulsing dot repeating it. */}
            <span className="nums text-label text-fg-3">{formatRelative(station.observed_at)}</span>
          </div>
        </div>
      </div>
    </Panel>
  )
}

/** One label/value pair of the strip; `<dt>`/`<dd>` are supplied by the `dl`. */
function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 items-baseline gap-1.5">
      <dt className="label whitespace-nowrap">{label}</dt>
      <dd className="nums text-body font-medium leading-none text-fg">{children}</dd>
    </div>
  )
}
