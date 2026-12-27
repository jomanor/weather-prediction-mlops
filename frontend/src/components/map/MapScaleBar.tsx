import { Minus } from 'lucide-react'
import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import { cn } from '@/lib/cn'
import {
  clamp,
  convertTemperature,
  convertWind,
  formatNumber,
  formatPercent,
  formatSigned,
  temperatureUnit,
  windUnit,
  type UnitSystem,
} from '@/lib/format'
import {
  BAROMETRIC_DOMAIN,
  HUMIDITY_DOMAIN,
  ML_DELTA_DOMAIN,
  ML_RAIN_DOMAIN,
  ML_SKILL_DOMAIN,
  RAMP_DOMAINS,
  RAMP_STEPS,
  barometricHexStops,
  humidityHexStops,
  mlDeltaHexStops,
  mlRainHexStops,
  mlSkillHexStops,
  rampCssGradient,
  rampHex,
} from '@/lib/ramps'
import { SPATIAL_RESET_EVENT } from '@/lib/spatial'

import { MAP_WIND_DOMAIN, type LayerPref } from './layer-catalog'
import type { MlMapMode } from './ml-data'

/**
 * Razor-thin (32 px) floating horizontal Micro-Scale Bar that completely
 * replaces the old nested `Leyenda` disclosures.
 *
 * - Context-aware: displays the active quantitative surface (`ml-skill`,
 *   `ml-rain`, `barometric`, `humidity`, `apparent`, `thermal`), `wind`, or
 *   station temperature fallback.
 * - Multi-layer cycler chip when 2+ quantitative layers are active.
 * - Imperative zero-re-render cursor readout pip synced from `StationMap`'s
 *   rAF-coalesced `mousemove` handler.
 * - Draggable (`translate3d`) and collapsible to a compact 32x32 swatch button.
 */

export const SCALE_BAR_STORAGE_KEY = 'meteoml.map.scalebar.v1'

export interface ScaleDefinition {
  id: string
  shortLabel: string
  stops: readonly string[]
  domain: readonly [number, number]
  minLabel: string
  maxLabel: string
  midLabel?: string
}

export interface MapScaleBarHandle {
  /** Imperatively moves the cursor pip across `[0..1]` with zero React commits. */
  setCursorValue(value: number | null, formatted?: string): void
  clear(): void
  /** Currently displayed scale id so `StationMap` feeds the matching metric. */
  getActiveScaleId(): string
}

export interface MapScaleBarProps {
  layers: readonly LayerPref[]
  units: UnitSystem
  isDark: boolean
  mlMode?: MlMapMode
  className?: string
}

interface StoredScaleBarState {
  collapsed: boolean
  dx: number
  dy: number
}

function readStoredState(): StoredScaleBarState {
  try {
    const raw = localStorage.getItem(SCALE_BAR_STORAGE_KEY)
    if (!raw) return { collapsed: false, dx: 0, dy: 0 }
    const parsed = JSON.parse(raw) as Partial<StoredScaleBarState>
    return {
      collapsed: parsed.collapsed === true,
      dx: typeof parsed.dx === 'number' && Number.isFinite(parsed.dx) ? parsed.dx : 0,
      dy: typeof parsed.dy === 'number' && Number.isFinite(parsed.dy) ? parsed.dy : 0,
    }
  } catch {
    return { collapsed: false, dx: 0, dy: 0 }
  }
}

function writeStoredState(state: StoredScaleBarState): void {
  try {
    localStorage.setItem(SCALE_BAR_STORAGE_KEY, JSON.stringify(state))
  } catch {
    /* Private browsing: keep state in memory. */
  }
}

const DARK_WIND_HEX_STOPS: readonly string[] = ['#8b9bb4', '#a4b6ca', '#bfd0df', '#dce8f2']

function resolvedRampHexes(name: 'temp' | 'wind', isDark = false): readonly string[] {
  if (name === 'wind' && isDark) return DARK_WIND_HEX_STOPS
  return Array.from({ length: RAMP_STEPS[name] }, (_, step) => rampHex(name, step))
}

function buildScale(
  id: string,
  units: UnitSystem,
  isDark: boolean,
  mlMode: MlMapMode,
): ScaleDefinition {
  const tUnit = temperatureUnit(units)
  if (id === 'ml-skill') {
    if (mlMode === 'mae') {
      const min = units === 'imperial' ? ML_SKILL_DOMAIN[0] * 1.8 : ML_SKILL_DOMAIN[0]
      const max = units === 'imperial' ? ML_SKILL_DOMAIN[1] * 1.8 : ML_SKILL_DOMAIN[1]
      return {
        id,
        shortLabel: 'MAE ML',
        stops: mlSkillHexStops(isDark),
        domain: ML_SKILL_DOMAIN,
        minLabel: formatSigned(min, 1),
        midLabel: '0',
        maxLabel: `${formatSigned(max, 1)} ${tUnit}`,
      }
    }
    const min = units === 'imperial' ? ML_DELTA_DOMAIN[0] * 1.8 : ML_DELTA_DOMAIN[0]
    const max = units === 'imperial' ? ML_DELTA_DOMAIN[1] * 1.8 : ML_DELTA_DOMAIN[1]
    return {
      id,
      shortLabel: 'Residuo ΔT',
      stops: mlDeltaHexStops(isDark),
      domain: ML_DELTA_DOMAIN,
      minLabel: `${formatSigned(min, 0)}°`,
      midLabel: '0°',
      maxLabel: `${formatSigned(max, 0)} ${tUnit}`,
    }
  }

  if (id === 'ml-rain') {
    return {
      id,
      shortLabel: 'Lluvia ML',
      stops: mlRainHexStops(isDark),
      domain: ML_RAIN_DOMAIN,
      minLabel: formatPercent(0, 0),
      maxLabel: formatPercent(100, 0),
    }
  }

  if (id === 'barometric') {
    return {
      id,
      shortLabel: 'ΔP 3h',
      stops: barometricHexStops(isDark),
      domain: BAROMETRIC_DOMAIN,
      minLabel: formatSigned(BAROMETRIC_DOMAIN[0], 0),
      midLabel: '0',
      maxLabel: `${formatSigned(BAROMETRIC_DOMAIN[1], 0)} hPa`,
    }
  }

  if (id === 'humidity') {
    return {
      id,
      shortLabel: 'Humedad',
      stops: humidityHexStops(isDark),
      domain: HUMIDITY_DOMAIN,
      minLabel: formatPercent(0, 0),
      maxLabel: formatPercent(100, 0),
    }
  }

  if (id === 'wind') {
    const minW = Math.round(convertWind(MAP_WIND_DOMAIN[0], units))
    const maxW = Math.round(convertWind(MAP_WIND_DOMAIN[1], units))
    return {
      id,
      shortLabel: 'Viento',
      stops: resolvedRampHexes('wind', isDark),
      domain: MAP_WIND_DOMAIN,
      minLabel: formatNumber(minW, 0),
      maxLabel: `${formatNumber(maxW, 0)}+ ${windUnit(units)}`,
    }
  }

  const [tMin, tMax] = RAMP_DOMAINS.temp
  const minDisp = Math.round(convertTemperature(tMin, units))
  const maxDisp = Math.round(convertTemperature(tMax, units))
  return {
    id,
    shortLabel: id === 'apparent' ? 'Sensación' : id === 'thermal' ? 'Térmico' : 'Temp.',
    stops: resolvedRampHexes('temp'),
    domain: RAMP_DOMAINS.temp,
    minLabel: `${formatNumber(minDisp, 0)}°`,
    maxLabel: `${formatNumber(maxDisp, 0)} ${tUnit}`,
  }
}

const SURFACE_PRIORITY = [
  'ml-skill',
  'ml-rain',
  'barometric',
  'humidity',
  'apparent',
  'thermal',
] as const

export const MapScaleBar = forwardRef<MapScaleBarHandle, MapScaleBarProps>(function MapScaleBar(
  { layers, units, isDark, mlMode = 'residual', className },
  ref,
) {
  const [stored, setStored] = useState<StoredScaleBarState>(readStoredState)
  const [cycleIndex, setCycleIndex] = useState(0)

  const rootRef = useRef<HTMLDivElement>(null)
  const pipRef = useRef<HTMLSpanElement>(null)
  const readoutRef = useRef<HTMLSpanElement>(null)
  const offsetRef = useRef({ dx: stored.dx, dy: stored.dy })
  const lastCursorRef = useRef({
    pipOpacity: '0',
    pipTransform: 'translate3d(0%, 0, 0)',
    readoutText: '',
    readoutOpacity: '0',
  })

  const activeScales = useMemo<ScaleDefinition[]>(() => {
    const visibleIds = new Set(layers.filter((l) => l.visible).map((l) => l.id))
    const list: ScaleDefinition[] = []
    for (const surfaceId of SURFACE_PRIORITY) {
      if (visibleIds.has(surfaceId)) {
        list.push(buildScale(surfaceId, units, isDark, mlMode))
      }
    }
    if (visibleIds.has('wind')) {
      list.push(buildScale('wind', units, isDark, mlMode))
    }
    if (list.length === 0) {
      list.push(buildScale('stations', units, isDark, mlMode))
    }
    return list
  }, [layers, units, isDark, mlMode])

  const safeIndex = activeScales.length > 0 ? cycleIndex % activeScales.length : 0
  const activeScale = activeScales[safeIndex] ?? activeScales[0]
  const activeScaleRef = useRef(activeScale)
  activeScaleRef.current = activeScale

  useEffect(() => {
    writeStoredState(stored)
  }, [stored])

  /* Zero-re-render pointer-capture drag clamped inside map viewport. */
  const dragRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    baseDx: number
    baseDy: number
    minDx: number
    maxDx: number
    minDy: number
    maxDy: number
    moved: boolean
  } | null>(null)

  const reclamp = useCallback(() => {
    if (dragRef.current) return
    const el = rootRef.current
    const parent = el?.parentElement
    if (!el || !parent) return
    const pRect = parent.getBoundingClientRect()
    const eRect = el.getBoundingClientRect()
    if (pRect.width <= 0 || pRect.height <= 0 || eRect.width <= 0 || eRect.height <= 0) return
    const curDx = offsetRef.current.dx
    const curDy = offsetRef.current.dy
    const originLeft = eRect.left - curDx
    const originTop = eRect.top - curDy
    const minDx = pRect.left + 8 - originLeft
    const maxDx = Math.max(minDx, pRect.right - 8 - eRect.width - originLeft)
    const minDy = pRect.top + 8 - originTop
    const maxDy = Math.max(minDy, pRect.bottom - 8 - eRect.height - originTop)
    const clampedDx = Math.round(clamp(curDx, minDx, maxDx))
    const clampedDy = Math.round(clamp(curDy, minDy, maxDy))
    if (clampedDx !== Math.round(curDx) || clampedDy !== Math.round(curDy)) {
      offsetRef.current = { dx: clampedDx, dy: clampedDy }
      el.style.transform = `translate3d(${clampedDx}px, ${clampedDy}px, 0)`
      setStored((prev) =>
        prev.dx === clampedDx && prev.dy === clampedDy
          ? prev
          : { ...prev, dx: clampedDx, dy: clampedDy },
      )
    }
  }, [])

  useLayoutEffect(() => {
    offsetRef.current = { dx: stored.dx, dy: stored.dy }
    if (rootRef.current) {
      rootRef.current.style.transform = `translate3d(${Math.round(stored.dx)}px, ${Math.round(stored.dy)}px, 0)`
    }
    reclamp()
  }, [stored.collapsed, stored.dx, stored.dy, reclamp])

  useEffect(() => {
    const el = rootRef.current
    const parent = el?.parentElement
    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => reclamp()) : null
    if (observer && parent) observer.observe(parent)
    if (observer && el) observer.observe(el)
    window.addEventListener('resize', reclamp)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', reclamp)
    }
  }, [stored.collapsed, reclamp])

  /* Reset offset on global spatial-window reset. */
  useEffect(() => {
    const onReset = () => setStored((prev) => ({ ...prev, dx: 0, dy: 0 }))
    window.addEventListener(SPATIAL_RESET_EVENT, onReset)
    return () => window.removeEventListener(SPATIAL_RESET_EVENT, onReset)
  }, [])

  useImperativeHandle(
    ref,
    () => ({
      setCursorValue(value: number | null, formatted?: string) {
        const pip = pipRef.current
        const readout = readoutRef.current
        const scale = activeScaleRef.current
        const last = lastCursorRef.current
        if (!pip) return
        if (value === null || !Number.isFinite(value)) {
          if (last.pipOpacity !== '0') {
            last.pipOpacity = '0'
            pip.style.opacity = '0'
          }
          if (readout) {
            if (last.readoutText !== '') {
              last.readoutText = ''
              readout.textContent = ''
            }
            if (last.readoutOpacity !== '0') {
              last.readoutOpacity = '0'
              readout.style.opacity = '0'
            }
          }
          return
        }
        const [min, max] = scale.domain
        const ratio = max > min ? clamp((value - min) / (max - min), 0, 1) : 0
        const pct = Math.round(ratio * 1000) / 10
        const nextTransform = `translate3d(${pct}%, 0, 0)`
        if (nextTransform !== last.pipTransform) {
          last.pipTransform = nextTransform
          pip.style.transform = nextTransform
        }
        if (last.pipOpacity !== '1') {
          last.pipOpacity = '1'
          pip.style.opacity = '1'
        }
        if (readout) {
          const nextText = formatted ?? ''
          const nextOpacity = formatted ? '1' : '0'
          if (nextText !== last.readoutText) {
            last.readoutText = nextText
            readout.textContent = nextText
          }
          if (nextOpacity !== last.readoutOpacity) {
            last.readoutOpacity = nextOpacity
            readout.style.opacity = nextOpacity
          }
        }
      },
      clear() {
        const last = lastCursorRef.current
        if (pipRef.current && last.pipOpacity !== '0') {
          last.pipOpacity = '0'
          pipRef.current.style.opacity = '0'
        }
        if (readoutRef.current) {
          if (last.readoutText !== '') {
            last.readoutText = ''
            readoutRef.current.textContent = ''
          }
          if (last.readoutOpacity !== '0') {
            last.readoutOpacity = '0'
            readoutRef.current.style.opacity = '0'
          }
        }
      },
      getActiveScaleId() {
        return activeScaleRef.current.id
      },
    }),
    [],
  )

  const onDragPointerDown = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || event.isPrimary === false) return
    if ((event.target as Element | null)?.closest('button')) return
    const el = rootRef.current
    if (!el) return
    const parent = el.parentElement
    const pRect = parent?.getBoundingClientRect()
    const eRect = el.getBoundingClientRect()
    const hasParentBox = Boolean(pRect && pRect.width > 0 && pRect.height > 0)
    const curDx = offsetRef.current.dx
    const curDy = offsetRef.current.dy
    const originLeft = eRect.left - curDx
    const originTop = eRect.top - curDy
    const minDx = hasParentBox ? pRect!.left + 8 - originLeft : -400
    const maxDx = hasParentBox
      ? Math.max(minDx, pRect!.right - 8 - (eRect.width || 264) - originLeft)
      : 600
    const minDy = hasParentBox ? pRect!.top + 8 - originTop : -500
    const maxDy = hasParentBox
      ? Math.max(minDy, pRect!.bottom - 8 - (eRect.height || 32) - originTop)
      : 200

    event.currentTarget.setPointerCapture?.(event.pointerId)
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      baseDx: curDx,
      baseDy: curDy,
      minDx,
      maxDx,
      minDy,
      maxDy,
      moved: false,
    }
  }, [])

  const onDragPointerMove = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    const rawX = event.clientX - state.startX
    const rawY = event.clientY - state.startY
    if (!state.moved && Math.hypot(rawX, rawY) < 4) return
    state.moved = true
    const nextDx = clamp(state.baseDx + rawX, state.minDx, state.maxDx)
    const nextDy = clamp(state.baseDy + rawY, state.minDy, state.maxDy)
    offsetRef.current = { dx: nextDx, dy: nextDy }
    if (rootRef.current) {
      rootRef.current.style.transform = `translate3d(${Math.round(nextDx)}px, ${Math.round(nextDy)}px, 0)`
    }
  }, [])

  const finishDrag = useCallback((event: ReactPointerEvent<HTMLDivElement>) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    dragRef.current = null
    try {
      event.currentTarget.releasePointerCapture(event.pointerId)
    } catch {
      /* capture already released */
    }
    if (state.moved) {
      let { minDx, maxDx, minDy, maxDy } = state
      const el = rootRef.current
      const pRect = el?.parentElement?.getBoundingClientRect()
      const eRect = el?.getBoundingClientRect()
      if (el && pRect && eRect && pRect.width > 0 && pRect.height > 0 && eRect.width > 0 && eRect.height > 0) {
        const originLeft = eRect.left - offsetRef.current.dx
        const originTop = eRect.top - offsetRef.current.dy
        minDx = pRect.left + 8 - originLeft
        maxDx = Math.max(minDx, pRect.right - 8 - eRect.width - originLeft)
        minDy = pRect.top + 8 - originTop
        maxDy = Math.max(minDy, pRect.bottom - 8 - eRect.height - originTop)
      }
      const nextDx = Math.round(clamp(offsetRef.current.dx, minDx, maxDx))
      const nextDy = Math.round(clamp(offsetRef.current.dy, minDy, maxDy))
      offsetRef.current = { dx: nextDx, dy: nextDy }
      if (el) {
        el.style.transform = `translate3d(${nextDx}px, ${nextDy}px, 0)`
      }
      setStored((prev) => ({ ...prev, dx: nextDx, dy: nextDy }))
    }
  }, [])

  const rampBg = useMemo(() => rampCssGradient(activeScale.stops), [activeScale.stops])

  if (stored.collapsed) {
    return (
      <div
        ref={rootRef}
        data-map-scale-bar="collapsed"
        style={{
          transform: `translate3d(${Math.round(stored.dx)}px, ${Math.round(stored.dy)}px, 0)`,
          contain: 'layout style paint',
        }}
        className={cn('absolute bottom-10 left-3 z-10', className)}
      >
        <button
          type="button"
          onClick={() => setStored((prev) => ({ ...prev, collapsed: false }))}
          aria-label="Mostrar escala de color"
          title={`Mostrar escala: ${activeScale.shortLabel}`}
          className="inline-flex h-11 w-11 items-center justify-center rounded-control border border-line bg-panel/95 p-1.5 shadow-ui transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:border-line-strong active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:h-8 sm:w-8"
        >
          <span
            aria-hidden="true"
            className="h-2.5 w-full rounded-chip border border-line/60"
            style={{ background: rampBg }}
          />
        </button>
      </div>
    )
  }

  const canCycle = activeScales.length > 1

  return (
    <div
      ref={rootRef}
      role="region"
      aria-label={`Escala de color: ${activeScale.shortLabel}`}
      data-map-scale-bar="expanded"
      data-scale-id={activeScale.id}
      onPointerDown={onDragPointerDown}
      onPointerMove={onDragPointerMove}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
      onLostPointerCapture={finishDrag}
      onDoubleClick={() => setStored((prev) => ({ ...prev, dx: 0, dy: 0 }))}
      style={{
        transform: `translate3d(${Math.round(stored.dx)}px, ${Math.round(stored.dy)}px, 0)`,
        contain: 'layout style paint',
      }}
      className={cn(
        'absolute bottom-10 left-3 z-10 flex h-9 w-[264px] max-w-[calc(100%-1.5rem)] touch-none cursor-grab select-none items-center gap-1.5 rounded-control border border-line bg-panel/95 px-2 shadow-ui active:cursor-grabbing sm:h-8',
        className,
      )}
    >
      {canCycle ? (
        <button
          type="button"
          onClick={() => setCycleIndex((value) => (value + 1) % activeScales.length)}
          aria-label={`Cambiar escala activa (${activeScale.shortLabel}, ${safeIndex + 1} de ${activeScales.length})`}
          title="Cambiar escala de capa"
          className="inline-flex h-6 shrink-0 items-center gap-1 rounded-chip px-1 text-caption font-semibold text-fg transition-colors hover:bg-panel-2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
        >
          <span className="truncate max-w-[66px]">{activeScale.shortLabel}</span>
          <span className="nums text-fg-3">
            {safeIndex + 1}/{activeScales.length}
          </span>
        </button>
      ) : (
        <span className="shrink-0 truncate max-w-[68px] text-caption font-semibold text-fg">
          {activeScale.shortLabel}
        </span>
      )}

      <span className="nums shrink-0 text-caption text-fg-3">{activeScale.minLabel}</span>

      <div className="relative flex h-4 min-w-0 flex-1 items-center">
        <div
          aria-hidden="true"
          className="h-2 w-full rounded-chip border border-line/60"
          style={{ background: rampBg }}
        />
        <span
          ref={pipRef}
          aria-hidden="true"
          data-scale-pip=""
          style={{ opacity: 0, transform: 'translate3d(0%, 0, 0)' }}
          className="pointer-events-none absolute inset-0 flex items-center"
        >
          <span className="block h-3.5 w-0.5 -translate-x-1/2 rounded-chip bg-fg ring-1 ring-panel" />
        </span>
      </div>

      <span className="nums shrink-0 text-caption text-fg-3">{activeScale.maxLabel}</span>

      <span
        ref={readoutRef}
        aria-hidden="true"
        data-scale-readout=""
        style={{ opacity: 0 }}
        className="nums pointer-events-none hidden w-14 shrink-0 truncate text-right text-caption font-semibold text-fg sm:inline"
      />

      <button
        type="button"
        onClick={() => setStored((prev) => ({ ...prev, collapsed: true }))}
        aria-label="Contraer escala de color"
        className="-mr-1 inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-chip text-fg-3 transition-colors hover:bg-panel-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent sm:h-6 sm:w-6"
      >
        <Minus aria-hidden className="h-3 w-3" />
      </button>
    </div>
  )
})
