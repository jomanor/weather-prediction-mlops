import { ChevronDown } from 'lucide-react'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Readout } from '@/components/ui/Readout'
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
 * Current conditions, kept to one compact block: the station identity is the
 * page title, so the hero repeats neither the city nor the chart/range controls.
 * Primary metrics sit on one row; the quieter ones live behind a native
 * `<details>` disclosure, present at every width so the layout does not change
 * shape between phone and desktop.
 */
export function CurrentConditions({ station }: { station: CurrentWeather }) {
  const { units } = usePreferences()
  /* `is_day` belongs to the station, so the icon is right for Pasadena even when
     the viewer's own clock says something else. */
  const weather = describeWeather(station.weather_code, station.is_day)
  const WeatherIcon = weather.icon

  return (
    <Panel className="overflow-hidden">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="label">Observación</span>
          <span className="nums text-label text-fg-3">
            {isNum(station.latitude) ? `${station.latitude.toFixed(2)}°N` : '—'} ·{' '}
            {isNum(station.longitude) ? `${station.longitude.toFixed(2)}°E` : '—'}
          </span>
        </div>
        <div className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
          <span className="label">Registrado</span>
          <span className="nums text-label text-fg-2">{formatDateTime(station.observed_at)}</span>
          {/* The age is the fact (S10): one line, no pulsing dot repeating it. */}
          <span className="nums text-label text-fg-3">{formatRelative(station.observed_at)}</span>
        </div>
      </div>

      <div className="mt-2.5 flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-line pb-2.5">
        <div className="flex items-center gap-2.5">
          <WeatherIcon className={cn('h-7 w-7', toneClass[weather.tone])} strokeWidth={1.5} />
          <div>
            <div className="nums text-hero font-medium leading-none tracking-[-0.02em] text-fg">
              {formatTemperature(station.temperature, units).replace('°', '')}
              <span className="text-fg-3">°</span>
            </div>
            <div className="mt-0.5 text-label text-fg-2">{weather.label}</div>
          </div>
        </div>

        <div className="grid min-w-0 basis-full grid-cols-3 gap-x-4 gap-y-2 sm:flex-1 sm:basis-0">
          <Readout
            size="sm"
            label="Sensación"
            value={formatTemperature(station.apparent_temperature, units)}
          />
          <Readout size="sm" label="Humedad" value={formatPercent(station.humidity)} />
          <Readout
            size="sm"
            label="Viento"
            value={formatWind(station.wind_speed, units)}
            hint={compassPoint(station.wind_direction)}
          />
        </div>
      </div>

      <details className="group mt-2">
        <summary className="motion-ui flex min-h-9 w-fit cursor-pointer list-none items-center gap-1.5 rounded-chip px-1 text-label text-fg-3 hover:text-fg-2 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent [&::-webkit-details-marker]:hidden">
          <ChevronDown
            aria-hidden
            className="h-3.5 w-3.5 transition-transform group-open:rotate-180"
          />
          Más datos
        </summary>
        <div className="grid grid-cols-3 gap-x-4 gap-y-2 pt-2">
          <Readout size="sm" label="Presión" value={formatPressure(station.pressure, units)} />
          <Readout
            size="sm"
            label="Precipitación"
            value={formatPrecipitation(station.precipitation, units)}
          />
          <Readout size="sm" label="Nubosidad" value={formatPercent(station.cloud_cover)} />
        </div>
      </details>
    </Panel>
  )
}
