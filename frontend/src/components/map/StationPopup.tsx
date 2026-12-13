import { X } from 'lucide-react'
import { useEffect, useId, type CSSProperties, type RefObject } from 'react'

import { cn } from '@/lib/cn'
import {
  compassPoint,
  formatPrecipitation,
  formatTemperature,
  formatTime,
  formatWind,
  type UnitSystem,
} from '@/lib/format'
import { describeWeather, toneClass } from '@/lib/weather'

import type { StationProperties } from './station-geojson'

interface StationPopupProps {
  station: StationProperties
  units: UnitSystem
  /** Position inside the map wrapper; `null` during the first measurement. */
  style: CSSProperties | null
  containerRef: RefObject<HTMLDivElement | null>
  onClose: () => void
  onOpenStation: (city: string) => void
}

/**
 * UI-01: the four fields the owner asked for (estado, temperatura, viento,
 * precipitación) for the tapped station. It is a non-modal dialog inside the
 * map: the map keeps its zoom and layers, "Abrir estación" is the only route
 * away, and Escape closes it. Click-outside lives in `StationMap`, which can
 * tell a map click from a popover click.
 */
export function StationPopup({
  station,
  units,
  style,
  containerRef,
  onClose,
  onOpenStation,
}: StationPopupProps) {
  const titleId = useId()
  const weather = describeWeather(station.weather_code, station.is_day)
  const WeatherIcon = weather.icon

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  return (
    <div
      ref={containerRef}
      role="dialog"
      aria-modal="false"
      aria-labelledby={titleId}
      tabIndex={-1}
      className={cn(
        'absolute z-20 w-[268px] max-w-[calc(100%-1rem)] rounded-[var(--radius-panel)] border border-line bg-panel p-3 text-left shadow-sheet transition-opacity focus:outline-none',
        style ? 'opacity-100' : 'opacity-0',
      )}
      style={style ?? { left: 0, top: 0 }}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 id={titleId} className="truncate text-title font-semibold text-fg">
            {station.city}
          </h3>
          <p className="flex items-center gap-1 truncate text-[11px] text-fg-2">
            <WeatherIcon aria-hidden className={cn('h-3.5 w-3.5 shrink-0', toneClass[weather.tone])} />
            <span className="truncate">{weather.label}</span>
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Cerrar información de la estación"
          className="-mr-1 -mt-1 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-[3px] text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:h-8 sm:w-8"
        >
          <X aria-hidden className="h-4 w-4" />
        </button>
      </div>

      <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1.5">
        <div>
          <dt className="label">Temperatura</dt>
          <dd className="nums text-[13px] text-fg">
            {formatTemperature(station.temperature, units)}
          </dd>
        </div>
        <div>
          <dt className="label">Viento</dt>
          <dd className="nums text-[13px] text-fg">
            {formatWind(station.wind_speed, units)}
            {station.wind_direction !== null ? ` ${compassPoint(station.wind_direction)}` : ''}
          </dd>
        </div>
        <div>
          <dt className="label">Precipitación</dt>
          <dd className="nums text-[13px] text-fg">
            {formatPrecipitation(station.precipitation, units)}
          </dd>
        </div>
        <div>
          <dt className="label">Observado</dt>
          <dd className="nums text-[13px] text-fg">{formatTime(station.observed_at)}</dd>
        </div>
      </dl>

      <div className="mt-2.5 flex items-center justify-between gap-2 border-t border-line pt-2">
        <button
          type="button"
          onClick={() => onOpenStation(station.city)}
          className="text-[11px] font-medium text-accent hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          Abrir estación
        </button>
        <span className="text-[10px] text-fg-3">Datos de la estación</span>
      </div>
    </div>
  )
}
