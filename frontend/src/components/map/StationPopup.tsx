import { ArrowUpRight, GripHorizontal, Pin, X } from 'lucide-react'
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from 'react'

import { cn } from '@/lib/cn'
import {
  PRECISION,
  clamp,
  compassPoint,
  formatError,
  formatNumber,
  formatPercent,
  formatPrecipitation,
  formatPressure,
  formatTemperature,
  formatTime,
  formatWind,
  temperatureUnit,
  type UnitSystem,
} from '@/lib/format'
import { DRAG_HYSTERESIS_PX } from '@/lib/spatial'
import { rubberband } from '@/lib/spring'
import { describeWeather, toneClass } from '@/lib/weather'

import { humanizeModelName } from './ml-data'
import type { StationProperties } from './station-geojson'

interface StationPopupProps {
  station: StationProperties
  units: UnitSystem
  /**
   * Optional static position for standalone/test callers. Inside `StationMap`,
   * omitted so `containerRef` receives direct `transform: translate3d(...)`
   * writes on `map.on('move')` with zero React re-renders.
   */
  style?: CSSProperties | null
  containerRef: RefObject<HTMLDivElement | null>
  /** True once the user drags the card > 5 px off its station marker. */
  detached?: boolean
  onDetach?: () => void
  onReanchor?: () => void
  onClose: () => void
  onOpenStation: (city: string) => void
}

function rainRegimeLabel(pct: number): string {
  if (pct < 15) return 'Seco'
  if (pct < 40) return 'Baja'
  if (pct < 70) return 'Posible'
  return 'Alta'
}

const TOP_SURFACE_SELECTOR =
  '[role="dialog"][aria-modal="true"], [data-command-palette-open="true"], #station-search-results[role="listbox"], [data-window-id="shortcuts"], [data-live-city-card="true"]'

function readCurrentTranslate(el: HTMLElement): { x: number; y: number } {
  const match = el.style.transform.match(/translate3d\(\s*(-?[\d.]+)px,\s*(-?[\d.]+)px/)
  if (match) {
    return { x: Number(match[1]) || 0, y: Number(match[2]) || 0 }
  }
  return { x: 12, y: 12 }
}

/**
 * Detachable & draggable editorial station inspector card.
 *
 * Starts anchored to its station pin (tracked on `map.on('move')` via direct
 * `translate3d`). Dragging its grip header by more than 5 px detaches it into
 * a free-floating draggable window clamped inside `.map-viewport`, revealing a
 * 1-click `Anclar` button to spring back onto its station coordinates. Shows
 * both Temperature ML forecast (+80 % CI & MAE) AND Rain ML probability (`%`).
 */
export function StationPopup({
  station,
  units,
  style,
  containerRef,
  detached = false,
  onDetach,
  onReanchor,
  onClose,
  onOpenStation,
}: StationPopupProps) {
  const titleId = useId()
  const weather = describeWeather(station.weather_code, station.is_day)
  const WeatherIcon = weather.icon

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      if (document.querySelector(TOP_SURFACE_SELECTOR)) return
      event.preventDefault()
      onClose()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [onClose])

  /* Zero-re-render pointer-capture drag (> 5 px hysteresis detaches from pin). */
  const dragRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    baseX: number
    baseY: number
    maxX: number
    maxY: number
    dragging: boolean
  } | null>(null)

  const onHeaderPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 || event.isPrimary === false) return
      if ((event.target as Element | null)?.closest('button')) return
      const el = containerRef.current
      if (!el) return
      const parent = el.parentElement
      const boxW = parent?.clientWidth || 800
      const boxH = parent?.clientHeight || 600
      const w = el.offsetWidth || 288
      const h = el.offsetHeight || 260
      const base = readCurrentTranslate(el)

      event.currentTarget.setPointerCapture?.(event.pointerId)
      dragRef.current = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        baseX: base.x,
        baseY: base.y,
        maxX: Math.max(8, boxW - w - 8),
        maxY: Math.max(8, boxH - h - 8),
        dragging: false,
      }
    },
    [containerRef],
  )

  const onHeaderPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const state = dragRef.current
      const el = containerRef.current
      if (!state || !el || event.pointerId !== state.pointerId) return
      const dx = event.clientX - state.startX
      const dy = event.clientY - state.startY
      if (!state.dragging) {
        if (Math.hypot(dx, dy) <= DRAG_HYSTERESIS_PX) return
        state.dragging = true
        onDetach?.()
      }
      const rawX = state.baseX + dx
      const rawY = state.baseY + dy
      const visX =
        rawX < 8
          ? 8 + rubberband(rawX - 8, 44, 0.5)
          : rawX > state.maxX
            ? state.maxX + rubberband(rawX - state.maxX, 44, 0.5)
            : rawX
      const visY =
        rawY < 8
          ? 8 + rubberband(rawY - 8, 44, 0.5)
          : rawY > state.maxY
            ? state.maxY + rubberband(rawY - state.maxY, 44, 0.5)
            : rawY
      el.style.transform = `translate3d(${Math.round(visX)}px, ${Math.round(visY)}px, 0)`
    },
    [containerRef, onDetach],
  )

  const finishDrag = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const state = dragRef.current
      const el = containerRef.current
      if (!state || event.pointerId !== state.pointerId) return
      dragRef.current = null
      try {
        event.currentTarget.releasePointerCapture(event.pointerId)
      } catch {
        /* capture already released */
      }
      if (!state.dragging || !el) return
      const parent = el.parentElement
      const boxW = parent ? parent.clientWidth || parent.getBoundingClientRect().width : 0
      const boxH = parent ? parent.clientHeight || parent.getBoundingClientRect().height : 0
      const w = el.offsetWidth || el.getBoundingClientRect().width
      const h = el.offsetHeight || el.getBoundingClientRect().height
      const maxX = boxW > 0 && w > 0 ? Math.max(8, boxW - w - 8) : state.maxX
      const maxY = boxH > 0 && h > 0 ? Math.max(8, boxH - h - 8) : state.maxY
      const current = readCurrentTranslate(el)
      const clampedX = Math.round(clamp(current.x, 8, maxX))
      const clampedY = Math.round(clamp(current.y, 8, maxY))
      el.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0)`
    },
    [containerRef],
  )

  const reclampDetached = useCallback(() => {
    if (dragRef.current) return
    const el = containerRef.current
    const parent = el?.parentElement
    if (!el || !parent) return
    const boxW = parent.clientWidth || parent.getBoundingClientRect().width
    const boxH = parent.clientHeight || parent.getBoundingClientRect().height
    const w = el.offsetWidth || el.getBoundingClientRect().width
    const h = el.offsetHeight || el.getBoundingClientRect().height
    if (boxW <= 0 || boxH <= 0 || w <= 0 || h <= 0) return
    const maxX = Math.max(8, boxW - w - 8)
    const maxY = Math.max(8, boxH - h - 8)
    const current = readCurrentTranslate(el)
    const clampedX = Math.round(clamp(current.x, 8, maxX))
    const clampedY = Math.round(clamp(current.y, 8, maxY))
    if (clampedX !== Math.round(current.x) || clampedY !== Math.round(current.y)) {
      el.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0)`
    }
  }, [containerRef])

  useLayoutEffect(() => {
    if (detached) reclampDetached()
  }, [detached, reclampDetached])

  useEffect(() => {
    if (!detached) return
    const el = containerRef.current
    const parent = el?.parentElement
    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => reclampDetached()) : null
    if (observer && parent) observer.observe(parent)
    if (observer && el) observer.observe(el)
    window.addEventListener('resize', reclampDetached)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', reclampDetached)
    }
  }, [detached, containerRef, reclampDetached])

  const hasTempForecast = station.predicted_temperature !== null
  const rainProbPct =
    station.predicted_rain !== null && Number.isFinite(station.predicted_rain)
      ? clamp(station.predicted_rain * 100, 0, 100)
      : null
  const hasForecast = hasTempForecast || rainProbPct !== null
  const horizon = station.prediction_horizon ?? 1
  const modelLabel = humanizeModelName(station.model_name)
  const tempUnit = temperatureUnit(units)
  const deltaInUnits =
    station.prediction_delta !== null
      ? units === 'imperial'
        ? station.prediction_delta * 1.8
        : station.prediction_delta
      : null

  const hasInterval = station.temp_lower !== null && station.temp_upper !== null
  const intervalSpan = hasInterval ? Math.max(0.1, station.temp_upper! - station.temp_lower!) : 0
  const pointPct =
    hasInterval && station.predicted_temperature !== null
      ? clamp(((station.predicted_temperature - station.temp_lower!) / intervalSpan) * 100, 0, 100)
      : 50
  const hasBenchmark = station.model_mae !== null && station.aemet_mae !== null
  const maeScale = units === 'imperial' ? 1.8 : 1
  const modelMaeInUnits = station.model_mae !== null ? station.model_mae * maeScale : null
  const aemetMaeInUnits = station.aemet_mae !== null ? station.aemet_mae * maeScale : null

  return (
    <div
      ref={containerRef}
      role="dialog"
      aria-modal="false"
      aria-labelledby={titleId}
      tabIndex={-1}
      data-placement="top"
      data-detached={detached ? 'true' : 'false'}
      className={cn(
        'absolute left-0 top-0 z-20 w-[288px] max-w-[calc(100%-1rem)] rounded-panel border bg-panel p-3 text-left focus:outline-none',
        detached ? 'border-line-strong shadow-window' : 'border-line shadow-ui',
        'transition-[opacity,scale,translate] duration-[160ms] ease-[var(--ease-ui)] motion-reduce:transition-none',
        'starting:opacity-0 starting:scale-[0.96] data-[placement=top]:origin-bottom data-[placement=bottom]:origin-top data-[placement=top]:starting:translate-y-1 data-[placement=bottom]:starting:-translate-y-1',
        style === null ? 'opacity-0' : 'opacity-100',
      )}
      style={style ?? undefined}
    >
      {/* Draggable grip header: drag > 5 px to detach cleanly from the pin. */}
      <div
        data-popup-drag-handle=""
        onPointerDown={onHeaderPointerDown}
        onPointerMove={onHeaderPointerMove}
        onPointerUp={finishDrag}
        onPointerCancel={finishDrag}
        onLostPointerCapture={finishDrag}
        className="touch-none cursor-grab select-none active:cursor-grabbing"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="flex min-w-0 flex-1 items-center gap-1.5">
            <GripHorizontal aria-hidden className="h-3.5 w-3.5 shrink-0 text-fg-3" />
            <h3 id={titleId} className="truncate text-h2 font-semibold text-fg">
              {station.city}
            </h3>
          </div>

          <div className="-mr-1 -mt-1 flex shrink-0 items-center gap-0.5">
            {detached && onReanchor ? (
              <button
                type="button"
                onClick={onReanchor}
                aria-label="Anclar a la estación"
                title="Anclar al marcador"
                className="inline-flex h-11 items-center gap-1 rounded-control border border-line bg-panel-2 px-2 text-caption font-medium text-fg transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:border-line-strong active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-7"
              >
                <Pin aria-hidden className="h-3 w-3 text-accent" />
                Anclar
              </button>
            ) : null}
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar estación"
              className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-8 sm:w-8"
            >
              <X aria-hidden className="h-4 w-4" />
            </button>
          </div>
        </div>
        <p className="mt-0.5 flex items-center gap-1 truncate text-caption text-fg-2">
          <WeatherIcon aria-hidden className={cn('h-3.5 w-3.5 shrink-0', toneClass[weather.tone])} />
          <span className="truncate">{weather.label}</span>
          {station.pressure !== null ? (
            <span className="nums shrink-0 text-fg-3">
              · {formatPressure(station.pressure, units)}
            </span>
          ) : null}
        </p>
      </div>

      <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1.5">
        <div>
          <dt className="label">Temperatura</dt>
          <dd className="nums text-body text-fg">
            {formatTemperature(station.temperature, units)}
          </dd>
        </div>
        <div>
          <dt className="label">Viento</dt>
          <dd className="nums text-body text-fg">
            {formatWind(station.wind_speed, units)}
            {station.wind_direction !== null ? ` ${compassPoint(station.wind_direction)}` : ''}
          </dd>
        </div>
        <div>
          <dt className="label">Precipitación</dt>
          <dd className="nums text-body text-fg">
            {formatPrecipitation(station.precipitation, units)}
          </dd>
        </div>
        <div>
          <dt className="label">Último dato</dt>
          <dd className="nums text-body text-fg">{formatTime(station.observed_at)}</dd>
        </div>
      </dl>

      {hasForecast ? (
        <div className="mt-2.5 border-t border-line pt-2">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-caption font-semibold text-fg-2">
              <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-model" />
              Pronóstico +{horizon}h
            </span>
            <span className="truncate text-caption text-fg-3">
              {modelLabel}
              {station.prediction_stale ? ' · >12 h' : ''}
            </span>
          </div>

          {hasTempForecast ? (
            <>
              <div className="nums mt-1 flex items-baseline justify-between gap-2">
                <span className="text-body font-semibold text-model">
                  {formatTemperature(station.predicted_temperature, units)}
                </span>
                {deltaInUnits !== null ? (
                  <span className="text-caption font-medium text-fg-2">
                    Δ {formatError(deltaInUnits, tempUnit)}
                  </span>
                ) : null}
              </div>

              {hasInterval ? (
                <div className="mt-1.5">
                  <div className="nums flex items-center justify-between text-caption text-fg-3">
                    <span>IC 80 %</span>
                    <span>
                      {formatTemperature(station.temp_lower, units)}–
                      {formatTemperature(station.temp_upper, units)}
                    </span>
                  </div>
                  <div
                    aria-hidden="true"
                    className="relative mt-1 h-1.5 w-full overflow-hidden rounded-chip bg-panel-2"
                  >
                    <div className="absolute inset-y-0 left-[12%] right-[12%] rounded-chip bg-model/25" />
                    <span
                      style={{ left: `${12 + pointPct * 0.76}%` }}
                      className="absolute top-1/2 h-2 w-1 -translate-x-1/2 -translate-y-1/2 rounded-chip bg-model"
                    />
                  </div>
                </div>
              ) : null}
            </>
          ) : null}

          {rainProbPct !== null ? (
            <div className="mt-2 border-t border-line/60 pt-1.5">
              <div className="nums flex items-baseline justify-between gap-2">
                <span className="text-caption font-medium text-fg-2">Prob. lluvia</span>
                <span className="inline-flex items-baseline gap-1.5">
                  <span className="text-caption text-fg-3">{rainRegimeLabel(rainProbPct)}</span>
                  <span className="text-body font-semibold text-accent">
                    {formatPercent(rainProbPct, PRECISION.percent)}
                  </span>
                </span>
              </div>
              <div
                aria-hidden="true"
                className="relative mt-1 h-1.5 w-full overflow-hidden rounded-chip bg-panel-2"
              >
                <span
                  style={{ width: `${Math.round(rainProbPct)}%` }}
                  className="block h-full rounded-chip bg-accent"
                />
                <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />
              </div>
            </div>
          ) : null}

          {hasBenchmark ? (
            <p className="nums mt-1.5 text-caption text-fg-3">
              MAE {formatNumber(modelMaeInUnits, PRECISION.error)} vs AEMET{' '}
              {formatNumber(aemetMaeInUnits, PRECISION.error)} {tempUnit}
            </p>
          ) : null}
        </div>
      ) : null}

      <div className="mt-2 flex items-center justify-between gap-2 border-t border-line pt-1.5">
        <button
          type="button"
          onClick={() => onOpenStation(station.city)}
          className="-ml-1.5 inline-flex min-h-11 items-center gap-1 rounded-control px-1.5 text-label font-medium text-accent transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:underline active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:min-h-8"
        >
          Abrir estación
          <ArrowUpRight aria-hidden className="h-3.5 w-3.5" />
        </button>
        <span className="text-caption text-fg-3">
          {detached ? 'Libre' : 'Arrastra'}
        </span>
      </div>
    </div>
  )
}
