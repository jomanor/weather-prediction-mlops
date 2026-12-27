import type { ReactNode } from 'react'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Panel } from '@/components/ui/Panel'
import { cn } from '@/lib/cn'
import {
  compassPoint,
  EMPTY,
  formatDateTime,
  formatNumber,
  formatPercent,
  formatPrecipitation,
  formatPressure,
  formatRelative,
  formatTemperature,
  formatWind,
  isNum,
} from '@/lib/format'
import { rampColor } from '@/lib/ramps'
import { describeWeather, toneClass } from '@/lib/weather'

/** Spanish meteorological latitude: `40,42°N` / `34,05°S`. */
export function formatLatitude(lat: number | null | undefined): string {
  if (!isNum(lat)) return EMPTY
  return `${formatNumber(Math.abs(lat), 2)}°${lat < 0 ? 'S' : 'N'}`
}

/** Spanish meteorological longitude: `3,70°O` / `2,17°E`. */
export function formatLongitude(lon: number | null | undefined): string {
  if (!isNum(lon)) return EMPTY
  return `${formatNumber(Math.abs(lon), 2)}°${lon < 0 ? 'O' : 'E'}`
}

/** Paired Spanish coordinates formatted with locale comma decimals. */
export function formatStationCoordinates(
  lat: number | null | undefined,
  lon: number | null | undefined,
): string {
  return `${formatLatitude(lat)} · ${formatLongitude(lon)}`
}

/**
 * Compact editorial observation masthead: single protagonist temperature paired
 * with station condition, Spanish meteorological coordinates, and a hairline-
 * divided six-metric telemetry strip visible at every width.
 *
 * The city name is the page `h1` directly above, so this strip does not repeat
 * it. All six secondary metrics remain visible without a disclosure.
 */
export function CurrentConditions({ station }: { station: CurrentWeather }) {
  const { units } = usePreferences()
  /* `is_day` belongs to the station, so the icon is right for every city even
     when the viewer's own clock says something else. */
  const weather = describeWeather(station.weather_code, station.is_day)
  const WeatherIcon = weather.icon
  const hasTemp = isNum(station.temperature)
  const hasWindDirection = isNum(station.wind_direction)

  return (
    <Panel flush className="overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2 border-b border-line px-3.5 py-2.5 sm:px-4">
        <div className="flex min-w-0 items-center gap-2.5">
          {hasTemp ? (
            <span
              aria-hidden="true"
              className="h-7 w-1 shrink-0 rounded-chip"
              style={{ backgroundColor: rampColor('temp', station.temperature) }}
            />
          ) : null}
          <WeatherIcon
            aria-hidden="true"
            className={cn('h-5 w-5 shrink-0', toneClass[weather.tone])}
            strokeWidth={1.5}
          />
          <span className="nums text-display font-semibold text-fg">
            {formatTemperature(station.temperature, units).replace('°', '')}
            <span className="text-fg-3">°</span>
          </span>
          <span className="min-w-0 text-label text-fg-2">{weather.label}</span>
        </div>

        <div className="min-w-0 space-y-0.5 sm:text-right">
          <div className="flex flex-wrap items-baseline gap-x-2 sm:justify-end">
            <span className="label">Observación</span>
            <span className="font-mono tabular-nums text-caption text-fg-3">
              {formatStationCoordinates(station.latitude, station.longitude)}
            </span>
          </div>
          <div className="flex flex-wrap items-baseline gap-x-2 sm:justify-end">
            <span className="label">Registrado</span>
            <span className="nums text-caption font-medium text-fg-2">
              {formatDateTime(station.observed_at)}
            </span>
            {/* The age is the fact (S10): plain text, no pulsing dot repeating it. */}
            <span className="nums text-caption text-fg-3">
              {formatRelative(station.observed_at)}
            </span>
          </div>
        </div>
      </div>

      <dl className="grid grid-cols-2 gap-px bg-line sm:grid-cols-3 lg:grid-cols-6">
        <Fact label="Sensación">
          {formatTemperature(station.apparent_temperature, units)}
        </Fact>
        <Fact label="Humedad">{formatPercent(station.humidity)}</Fact>
        <Fact label="Presión">{formatPressure(station.pressure, units)}</Fact>
        <Fact label="Precipitación">{formatPrecipitation(station.precipitation, units)}</Fact>
        <Fact label="Nubosidad">{formatPercent(station.cloud_cover)}</Fact>
        <Fact label="Viento">
          <span className="inline-flex items-center gap-1.5">
            {hasWindDirection ? (
              <WindCompassArrow direction={station.wind_direction!} />
            ) : null}
            <span>{formatWind(station.wind_speed, units)}</span>
            {hasWindDirection ? (
              <span className="text-caption font-normal text-fg-3">
                {compassPoint(station.wind_direction)}
              </span>
            ) : null}
          </span>
        </Fact>
      </dl>
    </Panel>
  )
}

/**
 * Directional meteorological wind arrow: at 0 deg (North wind, blowing from
 * North toward South) the dart points down, so rotating by `direction` deg
 * clockwise shows the true flow heading across all 360 degrees.
 */
function WindCompassArrow({ direction }: { direction: number }) {
  const normalized = ((direction % 360) + 360) % 360
  return (
    <svg
      aria-hidden="true"
      data-testid="wind-compass-arrow"
      data-wind-direction={direction}
      viewBox="0 0 16 16"
      className="h-4 w-4 shrink-0 text-fg-2"
      style={{ transform: `rotate(${normalized}deg)` }}
    >
      <circle
        cx="8"
        cy="8"
        r="6.5"
        fill="none"
        stroke="currentColor"
        strokeWidth="1"
        strokeOpacity="0.25"
      />
      <path
        d="M8 3.5v8.5m0 0-2.75-2.75M8 12l2.75-2.75"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

/** One hairline-framed telemetry cell inside the masthead `<dl>`. */
function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0 bg-panel px-3.5 py-2">
      <dt className="label truncate">{label}</dt>
      <dd className="nums mt-0.5 truncate text-body font-medium text-fg">{children}</dd>
    </div>
  )
}
