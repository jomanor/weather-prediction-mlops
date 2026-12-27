import {
  Activity,
  Building2,
  Cloud,
  CloudRain,
  Droplets,
  Flame,
  Gauge,
  Globe,
  GripVertical,
  Map as MapIcon,
  MapPin,
  Mountain,
  Plane,
  Radar,
  SunMoon,
  Thermometer,
  Umbrella,
  Waves,
  Wind,
  X,
} from 'lucide-react'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import type { BasemapId } from '@/app/preferences'
import { cn } from '@/lib/cn'
import type { UnitSystem } from '@/lib/format'
import { rubberband } from '@/lib/spring'

import type { AircraftStatus } from './aircraft'
import {
  LAYER_CATALOG,
  layerById,
  type LayerIconKey,
  type LayerPref,
  type MapLayerSpec,
} from './layer-catalog'
import { WEATHER_PREVIEW_OPTIONS, type WeatherPreviewMode } from './weather-field'

export const LAYERS_UI_KEY = 'meteoml.map.layers-ui.v1'

export type SceneBasemapId = BasemapId | 'voyager'

export interface City3DPreset {
  id: string
  label: string
  center: readonly [number, number]
  zoom: number
  pitch: number
  bearing: number
}

export const CITY_3D_PRESETS: readonly City3DPreset[] = [
  { id: 'madrid', label: 'Madrid', center: [-3.705, 40.42], zoom: 15.2, pitch: 52, bearing: -18 },
  { id: 'barcelona', label: 'Barcelona', center: [2.165, 41.392], zoom: 15.2, pitch: 52, bearing: -24 },
  { id: 'bilbao', label: 'Bilbao', center: [-2.935, 43.263], zoom: 15.2, pitch: 52, bearing: -16 },
  { id: 'sevilla', label: 'Sevilla', center: [-5.993, 37.388], zoom: 15.2, pitch: 52, bearing: -18 },
]

export interface MapViewLike {
  getContainer(): HTMLElement
}

export interface MapLayersControlProps {
  layers: readonly LayerPref[]
  catalog?: readonly MapLayerSpec[]
  onVisibleChange: (id: string, visible: boolean) => void
  onOpacityChange: (id: string, opacity: number) => void
  onMove: (id: string, direction: 'up' | 'down') => void
  onReorder: (id: string, beforeId: string | null) => void
  basemap: BasemapId
  onBasemapChange: (basemap: BasemapId) => void
  /** Optional scene-level basemap (supports Voyager swatch cleanly). */
  sceneBasemap?: SceneBasemapId
  onSceneBasemapChange?: (basemap: SceneBasemapId) => void
  units?: UnitSystem
  unavailable?: Readonly<Record<string, string>>
  errors?: Readonly<Record<string, string>>
  aircraftStatus?: AircraftStatus
  aircraftCount?: number
  onZoomToAircraft?: () => void
  /* 3D Scene & Weather FX studio controls. */
  is3D?: boolean
  onToggle3D?: () => void
  autoTilt?: boolean
  onAutoTiltChange?: (enabled: boolean) => void
  urbanDeflection?: boolean
  onUrbanDeflectionChange?: (enabled: boolean) => void
  weatherPreview?: WeatherPreviewMode
  onWeatherPreviewChange?: (mode: WeatherPreviewMode) => void
  onFlyToCity3D?: (preset: City3DPreset) => void
}

export function motionEnabled(): boolean {
  if (typeof window === 'undefined') return false
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches === true) return false
  const mode = document.documentElement.dataset.motion
  return mode !== 'subtle' && mode !== 'off'
}

export function LayerIcon({
  icon,
  className,
}: {
  icon?: LayerIconKey
  className?: string
}) {
  const cls = cn('h-3.5 w-3.5 shrink-0', className)
  switch (icon) {
    case 'wind':
      return <Wind aria-hidden className={cls} />
    case 'cloud-rain':
      return <CloudRain aria-hidden className={cls} />
    case 'cloud':
      return <Cloud aria-hidden className={cls} />
    case 'building':
      return <Building2 aria-hidden className={cls} />
    case 'thermometer':
      return <Thermometer aria-hidden className={cls} />
    case 'flame':
      return <Flame aria-hidden className={cls} />
    case 'droplets':
      return <Droplets aria-hidden className={cls} />
    case 'gauge':
      return <Gauge aria-hidden className={cls} />
    case 'activity':
      return <Activity aria-hidden className={cls} />
    case 'umbrella':
      return <Umbrella aria-hidden className={cls} />
    case 'radar':
      return <Radar aria-hidden className={cls} />
    case 'sun-moon':
      return <SunMoon aria-hidden className={cls} />
    case 'waves':
      return <Waves aria-hidden className={cls} />
    case 'mountain':
      return <Mountain aria-hidden className={cls} />
    case 'map':
      return <MapIcon aria-hidden className={cls} />
    case 'plane':
      return <Plane aria-hidden className={cls} />
    case 'globe':
      return <Globe aria-hidden className={cls} />
    default:
      return <MapPin aria-hidden className={cls} />
  }
}

function AircraftStatusLine({
  status,
  count,
  onZoomToAircraft,
  touch,
}: {
  status: AircraftStatus
  count: number
  onZoomToAircraft: (() => void) | undefined
  touch: boolean
}) {
  const textClass = cn('text-caption leading-tight text-fg-3', touch && 'text-body')
  if (status === 'skipped' && onZoomToAircraft) {
    return (
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <p className={textClass}>Acerca el mapa para ver vuelos</p>
        <button
          type="button"
          onClick={onZoomToAircraft}
          className={cn(
            'inline-flex items-center rounded-control border border-line px-2 text-label text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none',
            touch ? 'min-h-11' : 'min-h-7',
          )}
        >
          Acercar el mapa
        </button>
      </div>
    )
  }
  if (status === 'skipped') return <p className={cn('mt-1', textClass)}>Acerca el mapa para ver vuelos</p>
  if (status === 'unavailable') {
    return <p className={cn('mt-1', textClass, 'text-warn')}>Tráfico aéreo no disponible</p>
  }
  if (status === 'loading') return <p className={cn('mt-1', textClass)}>Cargando vuelos…</p>
  if (status === 'ready' && count === 0) {
    return <p className={cn('mt-1', textClass)}>Sin vuelos en esta vista</p>
  }
  if (status === 'idle') return <p className={cn('mt-1', textClass)}>Tráfico aéreo en espera</p>
  return null
}

interface LayerRowProps {
  spec: MapLayerSpec
  pref: LayerPref
  idPrefix: string
  touch: boolean
  onHide: () => void
  onOpacityChange: (id: string, opacity: number) => void
  onReorderKey: (event: ReactKeyboardEvent<HTMLElement>, id: string, index: number) => void
  onDragPointerDown: (event: ReactPointerEvent<HTMLElement>, id: string, index: number) => void
  setRowElement: (id: string, element: HTMLDivElement | null) => void
  index: number
  dragging: boolean
  error?: string
  unavailable?: string
  aircraftStatus?: AircraftStatus
  aircraftCount: number
  onZoomToAircraft?: () => void
}

/**
 * Active Z-stack row: direct grip drag handle, inline compact opacity slider,
 * and 1-click hide button. Zero nested `Leyenda` disclosures!
 */
function ActiveLayerRow({
  spec,
  pref,
  idPrefix,
  touch,
  onHide,
  onOpacityChange,
  onReorderKey,
  onDragPointerDown,
  setRowElement,
  index,
  dragging,
  error,
  unavailable,
  aircraftStatus,
  aircraftCount,
  onZoomToAircraft,
}: LayerRowProps) {
  const sliderId = `${idPrefix}-opacity-${spec.id}`
  const percent = Math.round(pref.opacity * 100)

  return (
    <div
      ref={(element) => setRowElement(spec.id, element)}
      data-layer-id={spec.id}
      data-dragging={dragging ? 'true' : undefined}
      className={cn(
        'relative rounded-control border border-line/70 bg-panel px-1.5 py-1.5',
        dragging && 'z-10 border-accent shadow-window',
      )}
    >
      <div className={cn('flex items-center gap-1', touch ? 'min-h-11' : 'min-h-7')}>
        <button
          type="button"
          aria-label={`Reordenar ${spec.label}`}
          onPointerDown={(event) => onDragPointerDown(event, spec.id, index)}
          onKeyDown={(event) => onReorderKey(event, spec.id, index)}
          className={cn(
            'inline-flex shrink-0 cursor-grab touch-none items-center justify-center rounded-control text-fg-3 hover:text-fg active:cursor-grabbing focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            touch ? 'h-11 w-10' : 'h-7 w-6',
          )}
        >
          <GripVertical aria-hidden className="h-3.5 w-3.5" />
        </button>

        <LayerIcon icon={spec.icon} className="text-fg-2" />

        <span
          onPointerDown={(event) => onDragPointerDown(event, spec.id, index)}
          className="min-w-0 flex-1 cursor-grab touch-pan-y select-none truncate text-label font-medium text-fg"
        >
          {spec.label}
        </span>

        <button
          type="button"
          onClick={onHide}
          aria-label={`Ocultar ${spec.label}`}
          className={cn(
            'inline-flex shrink-0 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none',
            touch ? 'h-11 w-11' : 'h-7 w-7',
          )}
        >
          <X aria-hidden className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Inline compact opacity slider directly inside the active row. */}
      <div className="mt-1 flex items-center gap-2 pl-7 pr-1">
        <input
          id={sliderId}
          type="range"
          min={0}
          max={100}
          step={5}
          value={percent}
          onChange={(event) => onOpacityChange(spec.id, Number(event.target.value) / 100)}
          aria-label={`Opacidad de ${spec.label}`}
          aria-valuetext={`${percent} %`}
          className={cn(
            'min-w-0 flex-1 cursor-pointer accent-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            touch ? 'h-11' : 'h-4',
          )}
        />
        <span className="nums w-9 shrink-0 text-right text-caption text-fg-3">{percent} %</span>
      </div>

      {unavailable ? (
        <p className="mt-1 pl-7 text-caption leading-tight text-warn">{unavailable}</p>
      ) : null}
      {spec.id === 'aircraft' && aircraftStatus ? (
        <div className="pl-7">
          <AircraftStatusLine
            status={aircraftStatus}
            count={aircraftCount}
            onZoomToAircraft={onZoomToAircraft}
            touch={touch}
          />
        </div>
      ) : null}
      {error ? (
        <p role="status" className="mt-1 pl-7 text-caption leading-tight text-warn">
          {error}
        </p>
      ) : null}
    </div>
  )
}

interface DragGeometry {
  id: string
  top: number
  height: number
}

interface DragState {
  id: string
  pointerId: number
  startY: number
  fromIndex: number
  containerTop: number
  rows: DragGeometry[]
  handle: HTMLElement
  dragging: boolean
  beforeId: string | null
  lastVisual: number
}

interface ActiveLayerListProps {
  active: ReadonlyArray<{ pref: LayerPref; spec: MapLayerSpec }>
  station: MapLayerSpec | undefined
  idPrefix: string
  touch: boolean
  onHide: (id: string) => void
  onOpacityChange: (id: string, opacity: number) => void
  onMove: (id: string, direction: 'up' | 'down') => void
  onReorder: (id: string, beforeId: string | null) => void
  onAnnounce: (message: string) => void
  errors: Readonly<Record<string, string>>
  unavailable: Readonly<Record<string, string>>
  aircraftStatus?: AircraftStatus
  aircraftCount: number
  onZoomToAircraft?: () => void
}

function ActiveLayerList({
  active,
  station,
  idPrefix,
  touch,
  onHide,
  onOpacityChange,
  onMove,
  onReorder,
  onAnnounce,
  errors,
  unavailable,
  aircraftStatus,
  aircraftCount,
  onZoomToAircraft,
}: ActiveLayerListProps) {
  const listRef = useRef<HTMLDivElement>(null)
  const indicatorRef = useRef<HTMLDivElement>(null)
  const rowEls = useRef(new Map<string, HTMLDivElement>())
  const dragRef = useRef<DragState | null>(null)
  const listenersRef = useRef<(() => void) | null>(null)
  const flipRef = useRef<Map<string, number> | null>(null)
  const settleTimersRef = useRef(new Set<number>())
  const settleFrameRef = useRef<number | null>(null)
  const [draggingId, setDraggingId] = useState<string | null>(null)

  const clearSettleTimers = useCallback(() => {
    if (settleFrameRef.current !== null) {
      cancelAnimationFrame(settleFrameRef.current)
      settleFrameRef.current = null
    }
    for (const timer of settleTimersRef.current) window.clearTimeout(timer)
    settleTimersRef.current.clear()
  }, [])

  const scheduleCleanup = useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(() => {
      settleTimersRef.current.delete(id)
      fn()
    }, ms)
    settleTimersRef.current.add(id)
  }, [])

  const setRowElement = useCallback((id: string, element: HTMLDivElement | null) => {
    if (element) rowEls.current.set(id, element)
    else rowEls.current.delete(id)
  }, [])

  const clearDrag = useCallback((preserveTransform = false) => {
    const state = dragRef.current
    dragRef.current = null
    listenersRef.current?.()
    listenersRef.current = null
    if (state && !preserveTransform) {
      const element = rowEls.current.get(state.id)
      if (element) {
        element.style.transition = ''
        element.style.transform = ''
      }
    }
    if (indicatorRef.current) indicatorRef.current.style.opacity = '0'
    setDraggingId(null)
  }, [])

  const abortDrag = useCallback(() => {
    const state = dragRef.current
    flipRef.current = null
    clearSettleTimers()
    if (state) {
      try {
        state.handle.releasePointerCapture(state.pointerId)
      } catch {
        /* capture may already be gone */
      }
    }
    clearDrag(false)
  }, [clearDrag, clearSettleTimers])

  const handlePointerMove = useCallback((event: PointerEvent) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    const delta = event.clientY - state.startY
    if (!state.dragging) {
      if (Math.abs(delta) < 4) return
      state.dragging = true
      event.preventDefault()
      try {
        state.handle.setPointerCapture(event.pointerId)
      } catch {
        /* window listeners remain active */
      }
      setDraggingId(state.id)
      const lifted = rowEls.current.get(state.id)
      if (lifted) lifted.style.transition = 'none'
    }

    const start = state.rows[state.fromIndex]
    const first = state.rows[0]
    const last = state.rows[state.rows.length - 1]
    if (!start || !first || !last) return
    const min = first.top - start.top
    const max = last.top + last.height - (start.top + start.height)
    let visual = delta
    if (visual < min) visual = min + rubberband(visual - min, 56, 0.55)
    else if (visual > max) visual = max + rubberband(visual - max, 56, 0.55)
    state.lastVisual = visual

    const element = rowEls.current.get(state.id)
    if (element) element.style.transform = `translate3d(0, ${visual}px, 0)`

    const without = state.rows.filter((_, index) => index !== state.fromIndex)
    let drop = without.length
    for (let index = 0; index < without.length; index += 1) {
      const row = without[index]
      if (event.clientY < row.top + row.height / 2) {
        drop = index
        break
      }
    }
    state.beforeId = without[drop]?.id ?? null

    const containerTop = state.containerTop
    const slot = without[drop]
    const indicatorY = slot
      ? slot.top - containerTop
      : without.length
        ? without[without.length - 1].top + without[without.length - 1].height - containerTop
        : 0
    if (indicatorRef.current) {
      indicatorRef.current.style.transform = `translate3d(0, ${indicatorY}px, 0)`
      indicatorRef.current.style.opacity = '1'
    }
  }, [])

  const handlePointerUp = useCallback(
    (event: PointerEvent) => {
      const state = dragRef.current
      if (!state || event.pointerId !== state.pointerId) return
      if (!state.dragging) {
        clearDrag(false)
        return
      }

      clearSettleTimers()
      const originalNext = state.rows[state.fromIndex + 1]?.id ?? null
      const changed = state.beforeId !== originalNext
      const before = new Map<string, number>()
      for (const row of state.rows) {
        const element = rowEls.current.get(row.id)
        if (element) before.set(row.id, element.getBoundingClientRect().top)
      }
      flipRef.current = changed ? before : null

      const beforeId = state.beforeId
      const liftedVisual = state.lastVisual
      try {
        state.handle.releasePointerCapture(state.pointerId)
      } catch {
        /* already released */
      }

      if (changed) {
        clearDrag(false)
        const element = rowEls.current.get(state.id)
        if (element) element.style.transform = 'translate3d(0, 0, 0)'
        onReorder(state.id, beforeId)
      } else {
        clearDrag(true)
        const element = rowEls.current.get(state.id)
        if (element) {
          if (motionEnabled() && Math.abs(liftedVisual) >= 1) {
            element.style.transition = 'none'
            element.style.transform = `translate3d(0, ${liftedVisual}px, 0)`
            settleFrameRef.current = requestAnimationFrame(() => {
              settleFrameRef.current = null
              element.style.transition = 'transform 180ms var(--ease-ui)'
              element.style.transform = 'translate3d(0, 0, 0)'
              scheduleCleanup(() => {
                element.style.transition = ''
                element.style.transform = ''
              }, 220)
            })
          } else {
            element.style.transition = ''
            element.style.transform = 'translate3d(0, 0, 0)'
          }
        }
      }
    },
    [clearDrag, clearSettleTimers, onReorder, scheduleCleanup],
  )

  const handleDragKeyDown = useCallback(
    (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || !dragRef.current) return
      event.preventDefault()
      abortDrag()
    },
    [abortDrag],
  )

  const onDragPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLElement>, id: string, fromIndex: number) => {
      if (event.button !== 0 || event.isPrimary === false) return
      event.stopPropagation()
      clearSettleTimers()
      const containerTop = listRef.current?.getBoundingClientRect().top ?? 0
      const rows: DragGeometry[] = []
      for (const entry of active) {
        const element = rowEls.current.get(entry.spec.id)
        if (!element) continue
        const rect = element.getBoundingClientRect()
        rows.push({ id: entry.spec.id, top: rect.top, height: rect.height })
      }
      dragRef.current = {
        id,
        pointerId: event.pointerId,
        startY: event.clientY,
        fromIndex,
        containerTop,
        rows,
        handle: event.currentTarget,
        dragging: false,
        beforeId: active[fromIndex + 1]?.spec.id ?? null,
        lastVisual: 0,
      }
      const cleanup = () => {
        window.removeEventListener('pointermove', handlePointerMove)
        window.removeEventListener('pointerup', handlePointerUp)
        window.removeEventListener('pointercancel', abortDrag)
        window.removeEventListener('keydown', handleDragKeyDown)
      }
      listenersRef.current = cleanup
      window.addEventListener('pointermove', handlePointerMove)
      window.addEventListener('pointerup', handlePointerUp)
      window.addEventListener('pointercancel', abortDrag)
      window.addEventListener('keydown', handleDragKeyDown)
    },
    [abortDrag, active, clearSettleTimers, handleDragKeyDown, handlePointerMove, handlePointerUp],
  )

  const onReorderKey = useCallback(
    (event: ReactKeyboardEvent<HTMLElement>, id: string, index: number) => {
      if (!event.altKey) return
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return
      event.preventDefault()
      const direction = event.key === 'ArrowUp' ? 'up' : 'down'
      onMove(id, direction)
      const target = Math.max(0, Math.min(active.length - 1, index + (direction === 'up' ? -1 : 1)))
      const label = active[index]?.spec.label ?? id
      onAnnounce(`${label}, posición ${target + 1} de ${active.length}`)
    },
    [active, onAnnounce, onMove],
  )

  useEffect(
    () => () => {
      clearSettleTimers()
      clearDrag(false)
    },
    [clearDrag, clearSettleTimers],
  )

  useLayoutEffect(() => {
    const before = flipRef.current
    flipRef.current = null
    if (!before || !motionEnabled()) return
    const inverted: Array<{ element: HTMLElement }> = []
    for (const [id, top] of before) {
      const element = rowEls.current.get(id)
      if (!element) continue
      const delta = top - element.getBoundingClientRect().top
      if (Math.abs(delta) < 1) continue
      element.style.transition = 'none'
      element.style.transform = `translate3d(0, ${delta}px, 0)`
      inverted.push({ element })
    }
    if (!inverted.length) return
    /* Flush inverted transform so the subsequent transition never coalesces before first paint. */
    void inverted[0].element.offsetWidth
    let started = false
    const frame = requestAnimationFrame(() => {
      started = true
      for (const { element } of inverted) {
        element.style.transition = 'transform 180ms var(--ease-ui)'
        element.style.transform = 'translate3d(0, 0, 0)'
      }
      scheduleCleanup(() => {
        for (const { element } of inverted) {
          element.style.transition = ''
          element.style.transform = ''
        }
      }, 220)
    })
    return () => {
      cancelAnimationFrame(frame)
      if (!started) {
        for (const { element } of inverted) {
          element.style.transition = ''
          element.style.transform = ''
        }
      }
    }
  }, [active, scheduleCleanup])

  return (
    <div className="space-y-2">
      {active.length === 0 ? (
        <p className="py-3 text-center text-caption text-fg-3">
          Sin capas activas. Elige en Explorar.
        </p>
      ) : (
        <div ref={listRef} className="relative flex flex-col gap-1.5">
          {active.map(({ pref, spec }, index) => (
            <ActiveLayerRow
              key={spec.id}
              spec={spec}
              pref={pref}
              idPrefix={idPrefix}
              touch={touch}
              onHide={() => onHide(spec.id)}
              onOpacityChange={onOpacityChange}
              onReorderKey={onReorderKey}
              onDragPointerDown={onDragPointerDown}
              setRowElement={setRowElement}
              index={index}
              dragging={draggingId === spec.id}
              error={errors[spec.id]}
              unavailable={unavailable[spec.id]}
              aircraftStatus={aircraftStatus}
              aircraftCount={aircraftCount}
              onZoomToAircraft={onZoomToAircraft}
            />
          ))}
          <div
            ref={indicatorRef}
            aria-hidden="true"
            data-testid="map-layer-drop-indicator"
            className="map-layer-drop-indicator pointer-events-none absolute inset-x-0 top-0 h-0.5 rounded-chip bg-accent opacity-0"
          />
        </div>
      )}

      {station ? (
        <div className="flex items-center justify-between gap-2 border-t border-line pt-2 text-caption text-fg-3">
          <span className="inline-flex items-center gap-1.5 text-label text-fg-2">
            <LayerIcon icon={station.icon} className="text-fg-3" />
            {station.label}
          </span>
          <span>Siempre visibles</span>
        </div>
      ) : null}
    </div>
  )
}

const BASEMAP_SWATCHES: ReadonlyArray<{
  id: SceneBasemapId
  label: string
  bg: string
  accent: string
  road: string
}> = [
  { id: 'positron', label: 'Claro', bg: '#eef1f5', accent: '#cbd4e1', road: '#ffffff' },
  { id: 'dark', label: 'Oscuro', bg: '#151922', accent: '#273041', road: '#38465e' },
  { id: 'voyager', label: 'Voyager', bg: '#ebe7dc', accent: '#c9d7bd', road: '#ffffff' },
  { id: 'topo', label: 'Relieve', bg: '#dde6d5', accent: '#b7c7a5', road: '#c9a679' },
]

export type StudioTab = 'explore' | 'active' | 'scene'

export interface LayerStudioContentProps extends MapLayersControlProps {
  idPrefix: string
  touch?: boolean
  defaultTab?: StudioTab
}

/**
 * Shared 3-tab Map Studio content rendered identically inside desktop
 * `MapStudioDock` and phone `MobileMapLayers`:
 * - `Explorar`: 2-col visual layer toggle cards grouped by Atmosphere / Surface / Synoptic & 3D
 * - `Activas`: drag-reorder Z-stack + inline opacity sliders (zero `Leyenda` accordions!)
 * - `Escena`: visual basemap swatches, 3D & wind physics switches, 3D city jumps, weather preview
 */
export function LayerStudioContent({
  idPrefix,
  layers,
  catalog = LAYER_CATALOG,
  onVisibleChange,
  onOpacityChange,
  onMove,
  onReorder,
  basemap,
  onBasemapChange,
  sceneBasemap,
  onSceneBasemapChange,
  unavailable = {},
  errors = {},
  aircraftStatus,
  aircraftCount = 0,
  onZoomToAircraft,
  is3D = false,
  onToggle3D,
  autoTilt = true,
  onAutoTiltChange,
  urbanDeflection = true,
  onUrbanDeflectionChange,
  weatherPreview = 'live',
  onWeatherPreviewChange,
  onFlyToCity3D,
  touch = false,
  defaultTab = 'explore',
}: LayerStudioContentProps) {
  const [tab, setTab] = useState<StudioTab>(defaultTab)
  const [announcement, setAnnouncement] = useState('')
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([])

  const active = [...layers].reverse().flatMap((pref) => {
    const spec = layerById(pref.id, catalog)
    return pref.visible && spec?.userToggle ? [{ pref, spec }] : []
  })
  const station = catalog.find((spec) => !spec.userToggle)
  const visibleMap = new Map(layers.map((pref) => [pref.id, pref.visible]))

  const announce = useCallback((message: string) => setAnnouncement(message), [])

  const tabs: ReadonlyArray<{ id: StudioTab; label: string }> = [
    { id: 'explore', label: 'Explorar' },
    { id: 'active', label: `Activas (${active.length})` },
    { id: 'scene', label: 'Escena' },
  ]
  const activeTabId = `${idPrefix}-tab-${tab}`

  const onTabKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const index = tabs.findIndex((entry) => entry.id === tab)
    let next: number
    if (event.key === 'ArrowRight') next = (index + 1) % tabs.length
    else if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = tabs.length - 1
    else return
    event.preventDefault()
    setTab(tabs[next].id)
    tabRefs.current[next]?.focus()
  }

  const toggleSpec = (spec: MapLayerSpec) => {
    const currentlyOn = visibleMap.get(spec.id) === true
    onVisibleChange(spec.id, !currentlyOn)
    announce(currentlyOn ? `${spec.label} ocultada` : `${spec.label} activada`)
  }

  const hideLayer = (id: string) => {
    const label = layerById(id, catalog)?.label ?? id
    onVisibleChange(id, false)
    announce(`${label} ocultada`)
  }

  const togglable = catalog.filter((spec) => spec.userToggle)
  const exploreGroups: ReadonlyArray<{
    title: string
    hint?: string
    items: MapLayerSpec[]
  }> = [
    {
      title: 'Atmósfera viva',
      items: togglable.filter((s) => s.category === 'atmosphere'),
    },
    {
      title: 'Superficie',
      hint: 'elige una',
      items: togglable.filter((s) => s.exclusiveGroup === 'surface'),
    },
    {
      title: 'Sinóptica y 3D',
      items: togglable.filter(
        (s) => s.category !== 'atmosphere' && s.exclusiveGroup !== 'surface',
      ),
    },
  ].filter((group) => group.items.length > 0)

  const resolvedBasemap: SceneBasemapId = sceneBasemap ?? basemap
  const selectBasemap = (next: SceneBasemapId) => {
    if (onSceneBasemapChange) {
      onSceneBasemapChange(next)
    } else {
      onBasemapChange(next)
    }
  }

  return (
    <div className="flex min-h-0 flex-col">
      <div
        role="tablist"
        aria-label="Secciones del estudio de capas"
        onKeyDown={onTabKeyDown}
        className="grid grid-cols-3 gap-0.5 rounded-control bg-panel-2 p-0.5"
      >
        {tabs.map((entry, index) => {
          const selected = tab === entry.id
          return (
            <button
              key={entry.id}
              ref={(element) => {
                tabRefs.current[index] = element
              }}
              id={`${idPrefix}-tab-${entry.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={`${idPrefix}-tabpanel`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setTab(entry.id)}
              className={cn(
                'nums inline-flex items-center justify-center truncate rounded-chip px-1.5 text-caption font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                selected ? 'bg-panel font-semibold text-fg shadow-ui' : 'text-fg-2 hover:text-fg',
                touch ? 'min-h-11 text-label' : 'min-h-7',
              )}
            >
              {entry.label}
            </button>
          )
        })}
      </div>

      <div
        id={`${idPrefix}-tabpanel`}
        role="tabpanel"
        aria-labelledby={activeTabId}
        className="flex min-h-0 flex-col pb-3 pt-2.5"
      >
        {tab === 'explore' ? (
          <div className="space-y-3">
            {exploreGroups.map((group) => (
              <section key={group.title}>
                <div className="mb-1.5 flex items-baseline justify-between gap-2">
                  <h3 className="label">{group.title}</h3>
                  {group.hint ? (
                    <span className="text-caption text-fg-3">{group.hint}</span>
                  ) : null}
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {group.items.map((spec) => {
                    const on = visibleMap.get(spec.id) === true
                    const hasError = Boolean(errors[spec.id] || unavailable[spec.id])
                    return (
                      <button
                        key={spec.id}
                        type="button"
                        aria-pressed={on}
                        title={spec.description}
                        onClick={() => toggleSpec(spec)}
                        className={cn(
                          'flex items-center gap-1.5 rounded-control border px-2 text-left transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none',
                          touch ? 'min-h-11 py-1.5' : 'min-h-9 py-1',
                          on
                            ? 'border-accent bg-accent-soft text-fg'
                            : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                        )}
                      >
                        <LayerIcon
                          icon={spec.icon}
                          className={on ? 'text-accent' : 'text-fg-3'}
                        />
                        <span className="min-w-0 flex-1 text-caption font-medium leading-tight">
                          {spec.shortLabel ?? spec.label}
                        </span>
                        <span
                          aria-hidden="true"
                          className={cn(
                            'h-1.5 w-1.5 shrink-0 rounded-full',
                            hasError
                              ? 'bg-warn'
                              : on
                                ? 'bg-accent'
                                : 'bg-line-strong/40',
                          )}
                        />
                      </button>
                    )
                  })}
                </div>
              </section>
            ))}
          </div>
        ) : null}

        {tab === 'active' ? (
          <ActiveLayerList
            active={active}
            station={station}
            idPrefix={idPrefix}
            touch={touch}
            onHide={hideLayer}
            onOpacityChange={onOpacityChange}
            onMove={onMove}
            onReorder={onReorder}
            onAnnounce={announce}
            errors={errors}
            unavailable={unavailable}
            aircraftStatus={aircraftStatus}
            aircraftCount={aircraftCount}
            onZoomToAircraft={onZoomToAircraft}
          />
        ) : null}

        {tab === 'scene' ? (
          <div className="space-y-3.5">
            {/* Visual Basemap Swatch Selector */}
            <section>
              <div className="label mb-1.5">Mapa base</div>
              <div
                id={`${idPrefix}-basemap`}
                role="radiogroup"
                aria-label="Mapa base"
                className="grid grid-cols-2 gap-1.5"
              >
                {BASEMAP_SWATCHES.map((swatch) => {
                  const selected = resolvedBasemap === swatch.id
                  return (
                    <button
                      key={swatch.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => selectBasemap(swatch.id)}
                      className={cn(
                        'flex items-center gap-2 rounded-control border px-2 py-1.5 text-left transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none',
                        touch ? 'min-h-11' : 'min-h-9',
                        selected
                          ? 'border-accent bg-accent-soft text-fg'
                          : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                      )}
                    >
                      <span
                        aria-hidden="true"
                        style={{ backgroundColor: swatch.bg }}
                        className="relative h-5 w-6 shrink-0 overflow-hidden rounded-chip border border-line"
                      >
                        <span
                          style={{ backgroundColor: swatch.accent }}
                          className="absolute bottom-0 left-0 right-0 h-2"
                        />
                        <span
                          style={{ backgroundColor: swatch.road }}
                          className="absolute left-1 top-1 h-px w-4 rotate-12"
                        />
                      </span>
                      <span className="truncate text-caption font-medium">{swatch.label}</span>
                    </button>
                  )
                })}
              </div>
            </section>

            {/* 1-Click 3D City Showcase Jumps */}
            {onFlyToCity3D ? (
              <section>
                <div className="label mb-1.5">Ciudades en 3D</div>
                <div role="group" aria-label="Ciudades en 3D" className="grid grid-cols-2 gap-1.5">
                  {CITY_3D_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => onFlyToCity3D(preset)}
                      className={cn(
                        'inline-flex items-center justify-center gap-1 rounded-control border border-line bg-panel px-2 text-caption font-medium text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:border-line-strong hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none',
                        touch ? 'min-h-11' : 'min-h-8',
                      )}
                    >
                      <Building2 aria-hidden className="h-3 w-3 text-fg-3" />
                      {preset.label}
                    </button>
                  ))}
                </div>
              </section>
            ) : null}

            {/* 3D Camera & Urban Wind Physics Switches */}
            <section className="space-y-1.5">
              <div className="label">Cámara 3D y viento urbano</div>
              {onToggle3D ? (
                <SceneToggleRow
                  label="Vista 3D (52°)"
                  checked={is3D}
                  onChange={() => onToggle3D()}
                  touch={touch}
                />
              ) : null}
              {onAutoTiltChange ? (
                <SceneToggleRow
                  label="Auto-inclinación urbana"
                  checked={autoTilt}
                  onChange={onAutoTiltChange}
                  touch={touch}
                />
              ) : null}
              {onUrbanDeflectionChange ? (
                <SceneToggleRow
                  label="Deflexión en edificios"
                  checked={urbanDeflection}
                  onChange={onUrbanDeflectionChange}
                  touch={touch}
                />
              ) : null}
            </section>

            {/* Live Weather FX Preview Mode */}
            {onWeatherPreviewChange ? (
              <section>
                <div className="mb-1.5 flex items-baseline justify-between gap-2">
                  <span className="label">Clima en vivo</span>
                  {weatherPreview !== 'live' ? (
                    <span className="rounded-chip border border-accent bg-accent-soft px-1.5 py-0.5 text-caption font-semibold text-fg">
                      Vista previa
                    </span>
                  ) : (
                    <span className="text-caption text-fg-3">Datos reales</span>
                  )}
                </div>
                <div
                  role="radiogroup"
                  aria-label="Modo de clima en vivo"
                  className="flex flex-wrap gap-1"
                >
                  {WEATHER_PREVIEW_OPTIONS.map((opt) => {
                    const selected = weatherPreview === opt.id
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={selected}
                        onClick={() => onWeatherPreviewChange(opt.id)}
                        className={cn(
                          'inline-flex items-center rounded-control border px-2 text-caption font-medium transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none',
                          touch ? 'min-h-11' : 'min-h-7',
                          selected
                            ? 'border-accent bg-accent-soft text-fg'
                            : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                        )}
                      >
                        {opt.label}
                      </button>
                    )
                  })}
                </div>
                {weatherPreview !== 'live' ? (
                  <p className="mt-1.5 text-caption leading-tight text-fg-3">
                    Simulación activa. Pulsa «En vivo» para datos reales.
                  </p>
                ) : null}
              </section>
            ) : null}
          </div>
        ) : null}
      </div>

      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>
    </div>
  )
}

function SceneToggleRow({
  label,
  checked,
  onChange,
  touch,
}: {
  label: string
  checked: boolean
  onChange: (next: boolean) => void
  touch: boolean
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={cn(
        'flex w-full items-center justify-between gap-2 rounded-control border border-line bg-panel px-2.5 text-left text-caption font-medium text-fg-2 transition-colors hover:border-line-strong hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
        touch ? 'min-h-11' : 'min-h-8',
      )}
    >
      <span className="truncate">{label}</span>
      <span
        aria-hidden="true"
        className={cn(
          'inline-flex h-4 w-7 shrink-0 items-center rounded-full p-0.5 transition-colors',
          checked ? 'bg-accent' : 'bg-panel-2 ring-1 ring-line-strong ring-inset',
        )}
      >
        <span
          className={cn(
            'h-3 w-3 rounded-full transition-transform',
            checked ? 'translate-x-3 bg-accent-fg' : 'translate-x-0 bg-fg-3',
          )}
        />
      </span>
    </button>
  )
}

/** Backward-compatible export alias for tests or callers referencing `LayerSettings`. */
export const LayerSettings = LayerStudioContent
