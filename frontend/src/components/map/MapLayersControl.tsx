import { ChevronDown, GripVertical, Layers, PanelLeftClose, Plus } from 'lucide-react'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from 'react'

import type { BasemapId } from '@/app/preferences'
import { cn } from '@/lib/cn'
import { convertWind, windUnit, type UnitSystem } from '@/lib/format'
import { RAMP_DOMAINS, RAMP_STEPS, rampToken } from '@/lib/ramps'

import type { AircraftStatus } from './aircraft'
import {
  LAYER_CATALOG,
  layerById,
  type LayerLegendSpec,
  type LayerPref,
  type MapLayerSpec,
} from './layer-catalog'

/** Sidebar width, in CSS px, of the expanded and collapsed tracks (v3 §3). */
export const LAYERS_UI_KEY = 'meteoml.map.layers-ui.v1'
const LAYERS_UI_VERSION = 1
const MIN_PANEL_WIDTH = 240
const MAX_PANEL_WIDTH = 420
const DEFAULT_PANEL_WIDTH = 256
const RAIL_WIDTH = 48

export interface MapViewLike {
  getContainer(): HTMLElement
}

export interface MapLayersControlProps {
  layers: readonly LayerPref[]
  catalog?: readonly MapLayerSpec[]
  onVisibleChange: (id: string, visible: boolean) => void
  onOpacityChange: (id: string, opacity: number) => void
  onMove: (id: string, direction: 'up' | 'down') => void
  /** One call per completed drag: place `id` just above `beforeId` (null = bottom). */
  onReorder: (id: string, beforeId: string | null) => void
  basemap: BasemapId
  onBasemapChange: (basemap: BasemapId) => void
  /** The preference that drives every displayed wind value, legend included. */
  units?: UnitSystem
  /** Per-layer notices, keyed by catalogue id (e.g. a feed that is down). */
  unavailable?: Readonly<Record<string, string>>
  /** Per-layer load failures, keyed by catalogue id. */
  errors?: Readonly<Record<string, string>>
  /** Aircraft feed state, surfaced on its own row while the layer is on. */
  aircraftStatus?: AircraftStatus
  aircraftCount?: number
  /** Eases to zoom 10 keeping the centre, so the airspace fits the budget. */
  onZoomToAircraft?: () => void
}

export interface MapLayersPanelProps extends MapLayersControlProps {
  /** Shared RAF scheduler: at most one `map.resize()` per frame. */
  scheduleResize?: () => void
  /** The grid root whose `--map-layers-w` track this panel owns. */
  workspaceRef?: RefObject<HTMLElement | null>
}

/**
 * Motion the user asked for. `data-motion` is written by the preferences
 * provider; the OS query covers the first paint before it is applied.
 */
export function motionEnabled(): boolean {
  if (typeof window === 'undefined') return false
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches === true) return false
  const mode = document.documentElement.dataset.motion
  return mode !== 'subtle' && mode !== 'off'
}

function clampPanelWidth(value: number): number {
  return Math.min(MAX_PANEL_WIDTH, Math.max(MIN_PANEL_WIDTH, value))
}

function defaultLayersUi(): { open: boolean; width: number } {
  const wide =
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia('(min-width:1280px)').matches
      : true
  return { open: wide, width: DEFAULT_PANEL_WIDTH }
}

function readLayersUi(): { open: boolean; width: number } {
  const fallback = defaultLayersUi()
  try {
    const raw = localStorage.getItem(LAYERS_UI_KEY)
    if (!raw) return fallback
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return fallback
    const record = parsed as Record<string, unknown>
    if (record.version !== LAYERS_UI_VERSION || typeof record.open !== 'boolean') {
      return fallback
    }
    return {
      open: record.open,
      width:
        typeof record.width === 'number' && Number.isFinite(record.width)
          ? clampPanelWidth(record.width)
          : fallback.width,
    }
  } catch {
    /* Corrupt JSON must not block the map: defaults, same as the layer prefs. */
    return fallback
  }
}

function writeLayersUi(ui: { open: boolean; width: number }): void {
  try {
    localStorage.setItem(
      LAYERS_UI_KEY,
      JSON.stringify({ version: LAYERS_UI_VERSION, open: ui.open, width: ui.width }),
    )
  } catch {
    /* Private mode: the state stays in memory and the map keeps working. */
  }
}

function legendTicks(legend: LayerLegendSpec, units: UnitSystem): string[] {
  const domain = legend.domain ?? RAMP_DOMAINS[legend.ramp]
  if (legend.format === 'wind') {
    const step = (domain[1] - domain[0]) / 4
    /* Same bins as the canvas (`MAP_WIND_DOMAIN`), displayed in the unit the
       rest of the app uses: 0/5/10/15/20 km/h → 0/3/6/9/12+ mph. */
    return [
      domain[0],
      domain[0] + step,
      domain[0] + step * 2,
      domain[0] + step * 3,
    ].map((value) => String(Math.round(convertWind(value, units)))).concat(
      `${Math.round(convertWind(domain[1], units))}+ ${windUnit(units)}`,
    )
  }
  return [`${domain[0]}°`, `${domain[1]}°`]
}

/**
 * One layer's ramp, under its own disclosure (v3 §6). Never a layer toggle and
 * never a global block: the legend explains the row that owns it.
 */
function LayerLegend({ legend, units }: { legend: LayerLegendSpec; units: UnitSystem }) {
  const ticks = legendTicks(legend, units)
  return (
    <div className="mt-2 border-t border-line/60 pt-2">
      <p className="text-label font-semibold text-fg-3">{legend.title}</p>
      <div className="mt-1 flex h-1 overflow-hidden rounded-chip" aria-hidden="true">
        {Array.from({ length: RAMP_STEPS[legend.ramp] }, (_, step) => (
          <span key={step} className="flex-1" style={{ background: rampToken(legend.ramp, step) }} />
        ))}
      </div>
      <div className="nums mt-1 flex items-baseline justify-between gap-2 text-caption text-fg-3">
        {ticks.map((tick) => (
          <span key={tick} className="whitespace-nowrap">
            {tick}
          </span>
        ))}
      </div>
      <p className="mt-1 text-caption leading-tight text-fg-3">{legend.hint}</p>
    </div>
  )
}

interface LegendDisclosureProps {
  label: string
  legends: readonly LayerLegendSpec[]
  touch: boolean
  idPrefix: string
  units: UnitSystem
}

function LegendDisclosure({ label, legends, touch, idPrefix, units }: LegendDisclosureProps) {
  const [open, setOpen] = useState(false)
  const id = `${idPrefix}-legend-${label.replace(/\s+/g, '-')}`
  if (!legends.length) return null
  return (
    <div className="mt-1">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((value) => !value)}
        className={cn(
          'flex w-full items-center justify-between gap-2 text-left text-label text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
          touch ? 'min-h-11' : 'min-h-7',
        )}
      >
        <span className="truncate">Leyenda</span>
        <ChevronDown
          aria-hidden
          className={cn('h-3.5 w-3.5 shrink-0 transition-transform', !open && '-rotate-90')}
        />
      </button>
      <div id={id} hidden={!open}>
        {open
          ? legends.map((legend) => (
              <LayerLegend
                key={`${legend.ramp}-${legend.title}`}
                legend={legend}
                units={units}
              />
            ))
          : null}
      </div>
    </div>
  )
}

/** The aircraft feed's five states, inline on its own row; never a modal. */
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
            'inline-flex items-center rounded-control border border-line px-2 text-label text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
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
  open: boolean
  onToggle: () => void
  onHide: () => void
  onOpacityChange: (id: string, opacity: number) => void
  onReorderKey: (event: ReactKeyboardEvent<HTMLElement>, id: string, index: number) => void
  onDragPointerDown: (event: ReactPointerEvent<HTMLElement>, id: string, index: number) => void
  setRowElement: (id: string, element: HTMLDivElement | null) => void
  registerFocus: (id: string, element: HTMLButtonElement | null) => void
  index: number
  dragging: boolean
  draggable: boolean
  units: UnitSystem
  error?: string
  unavailable?: string
  aircraftStatus?: AircraftStatus
  aircraftCount: number
  onZoomToAircraft?: () => void
  vectorBasemapMissing: boolean
}

function LayerRow({
  spec,
  pref,
  idPrefix,
  touch,
  open,
  onToggle,
  onHide,
  onOpacityChange,
  onReorderKey,
  onDragPointerDown,
  setRowElement,
  registerFocus,
  index,
  dragging,
  draggable,
  units,
  error,
  unavailable,
  aircraftStatus,
  aircraftCount,
  onZoomToAircraft,
  vectorBasemapMissing,
}: LayerRowProps) {
  const sliderId = `${idPrefix}-opacity-${spec.id}`
  const settingsId = `${idPrefix}-settings-${spec.id}`
  const noteId = `${idPrefix}-note-${spec.id}`
  const percent = Math.round(pref.opacity * 100)

  return (
    <div
      ref={(element) => setRowElement(spec.id, element)}
      data-layer-id={spec.id}
      data-dragging={dragging ? 'true' : undefined}
      className={cn(
        'relative rounded-[3px] border border-transparent',
        dragging && 'z-10 border-line-strong bg-panel shadow-ui',
      )}
    >
      <div className={cn('flex items-center gap-1', touch ? 'min-h-12' : 'min-h-10')}>
        <button
          type="button"
          aria-label={
            draggable
              ? `Reordenar ${spec.label}`
              : `${spec.label}: siempre sobre el mapa base, sin reordenar`
          }
          aria-disabled={!draggable || undefined}
          onPointerDown={
            draggable
              ? (event) => onDragPointerDown(event, spec.id, index)
              : undefined
          }
          onKeyDown={
            draggable ? (event) => onReorderKey(event, spec.id, index) : undefined
          }
          className={cn(
            'inline-flex shrink-0 touch-none items-center justify-center rounded text-fg-3 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            draggable
              ? 'cursor-grab hover:text-fg active:cursor-grabbing'
              : 'cursor-default opacity-50',
            touch ? 'h-12 w-11' : 'h-10 w-8',
          )}
        >
          <GripVertical aria-hidden className="h-3.5 w-3.5" />
        </button>

        {/* The name is a second drag surface, except on a control (v3 §4.3). */}
        <span
          onPointerDown={
            draggable
              ? (event) => onDragPointerDown(event, spec.id, index)
              : undefined
          }
          className={cn(
            'min-w-0 flex-1 touch-pan-y select-none truncate text-label text-fg-2',
            draggable && 'cursor-grab',
          )}
        >
          {spec.label}
        </span>

        <button
          ref={(element) => registerFocus(spec.id, element)}
          type="button"
          aria-label={`Ajustes de ${spec.label}`}
          aria-expanded={open}
          aria-controls={settingsId}
          onClick={onToggle}
          className={cn(
            'inline-flex shrink-0 items-center justify-center rounded text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            touch ? 'h-12 w-11' : 'h-10 w-8',
          )}
        >
          <ChevronDown
            aria-hidden
            className={cn('h-3.5 w-3.5 transition-transform', open && 'rotate-180')}
          />
        </button>
      </div>

      {open ? (
        <div id={settingsId} className="pb-2 pl-8 pr-1">
          <div className="flex items-center gap-2">
            <input
              id={sliderId}
              type="range"
              min={0}
              max={100}
              step={5}
              value={percent}
              onChange={(event) =>
                onOpacityChange(spec.id, Number(event.target.value) / 100)
              }
              aria-label={`Opacidad de ${spec.label}`}
              aria-valuetext={`${percent} %`}
              className={cn(
                'min-w-0 flex-1 cursor-pointer accent-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
                touch ? 'h-11' : 'h-6',
              )}
            />
            <span className="nums w-10 shrink-0 text-right text-caption text-fg-2">
              {percent} %
            </span>
          </div>

          <LegendDisclosure
            label={spec.label}
            legends={spec.legend ?? []}
            touch={touch}
            idPrefix={idPrefix}
            units={units}
          />

          {vectorBasemapMissing ? (
            <p id={noteId} className="mt-1 text-caption leading-tight text-fg-3">
              Disponible con Positron u Oscuro
            </p>
          ) : spec.note ? (
            <p className="mt-1 text-caption leading-tight text-fg-3">{spec.note}</p>
          ) : null}
          {unavailable ? (
            <p className="mt-1 text-caption leading-tight text-warn">{unavailable}</p>
          ) : null}
          {spec.id === 'aircraft' && aircraftStatus ? (
            <AircraftStatusLine
              status={aircraftStatus}
              count={aircraftCount}
              onZoomToAircraft={onZoomToAircraft}
              touch={touch}
            />
          ) : null}
          {error ? (
            <p role="status" className="mt-1 text-caption leading-tight text-warn">
              {error}
            </p>
          ) : null}

          <button
            type="button"
            onClick={onHide}
            className={cn(
              'mt-2 inline-flex items-center rounded-control border border-line px-2 text-label text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
              touch ? 'min-h-11' : 'min-h-7',
            )}
          >
            Ocultar capa
          </button>
        </div>
      ) : null}
    </div>
  )
}

/** Estaciones is fixed: always visible, never dragged, no opacity control. */
function StationRow({
  spec,
  idPrefix,
  touch,
  units,
}: {
  spec: MapLayerSpec | undefined
  idPrefix: string
  touch: boolean
  units: UnitSystem
}) {
  if (!spec) return null
  return (
    <div className={cn('flex items-center gap-1', touch ? 'min-h-12' : 'min-h-10')}>
      <span className="min-w-0 flex-1 truncate text-label text-fg-2">{spec.label}</span>
      <span className="shrink-0 text-caption text-fg-3">Siempre visibles</span>
      <LegendDisclosure
        label={spec.label}
        legends={spec.legend ?? []}
        touch={touch}
        idPrefix={idPrefix}
        units={units}
      />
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
  openRows: ReadonlySet<string>
  onToggleRow: (id: string) => void
  onHide: (id: string) => void
  onOpacityChange: (id: string, opacity: number) => void
  onMove: (id: string, direction: 'up' | 'down') => void
  onReorder: (id: string, beforeId: string | null) => void
  onAnnounce: (message: string) => void
  registerFocus: (id: string, element: HTMLButtonElement | null) => void
  errors: Readonly<Record<string, string>>
  unavailable: Readonly<Record<string, string>>
  aircraftStatus?: AircraftStatus
  aircraftCount: number
  onZoomToAircraft?: () => void
  basemap: BasemapId
  units: UnitSystem
}

/**
 * Active overlays, top → bottom. Drag lives here: geometry and transforms are
 * read/written through refs, with one React commit at the start of the gesture
 * and one reorder call on release (v3 §4.4, §7).
 */
function ActiveLayerList({
  active,
  station,
  idPrefix,
  touch,
  openRows,
  onToggleRow,
  onHide,
  onOpacityChange,
  onMove,
  onReorder,
  onAnnounce,
  registerFocus,
  errors,
  unavailable,
  aircraftStatus,
  aircraftCount,
  onZoomToAircraft,
  basemap,
  units,
}: ActiveLayerListProps) {
  const listRef = useRef<HTMLDivElement>(null)
  const indicatorRef = useRef<HTMLDivElement>(null)
  const rowEls = useRef(new Map<string, HTMLDivElement>())
  const dragRef = useRef<DragState | null>(null)
  const listenersRef = useRef<(() => void) | null>(null)
  const flipRef = useRef<Map<string, number> | null>(null)
  const [draggingId, setDraggingId] = useState<string | null>(null)

  const setRowElement = useCallback((id: string, element: HTMLDivElement | null) => {
    if (element) rowEls.current.set(id, element)
    else rowEls.current.delete(id)
  }, [])


  const clearDrag = useCallback(() => {
    const state = dragRef.current
    dragRef.current = null
    listenersRef.current?.()
    listenersRef.current = null
    if (state) {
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
    if (state) {
      try {
        state.handle.releasePointerCapture(state.pointerId)
      } catch {
        /* capture may already be gone */
      }
    }
    clearDrag()
  }, [clearDrag])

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
        /* Safari may reject capture; the window listeners still work */
      }
      setDraggingId(state.id)
      /* A previous FLIP leaves a 180 ms transition on the row; a pointer must
         track 1:1, never ease behind the finger. */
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
    if (visual < min) visual = min - Math.min(24, (min - visual) * 0.35)
    else if (visual > max) visual = max + Math.min(24, (visual - max) * 0.35)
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

    const containerTop = listRef.current?.getBoundingClientRect().top ?? 0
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
        clearDrag()
        return
      }

      const originalNext = state.rows[state.fromIndex + 1]?.id ?? null
      const changed = state.beforeId !== originalNext
      const before = new Map<string, number>()
      for (const row of state.rows) {
        const element = rowEls.current.get(row.id)
        if (element) before.set(row.id, element.getBoundingClientRect().top)
      }
      flipRef.current = changed ? before : null

      const beforeId = state.beforeId
      try {
        state.handle.releasePointerCapture(state.pointerId)
      } catch {
        /* already released */
      }
      clearDrag()
      /* Settle the lifted row from wherever it was to its slot; `clearDrag`
         removed the transform, so re-apply the destination after it. */
      const element = rowEls.current.get(state.id)
      if (element) {
        element.style.transition = motionEnabled() ? 'transform 180ms var(--ease-ui)' : ''
        element.style.transform = 'translate3d(0, 0, 0)'
        if (motionEnabled()) {
          window.setTimeout(() => {
            element.style.transition = ''
            element.style.transform = ''
          }, 220)
        }
      }
      if (changed) onReorder(state.id, beforeId)
    },
    [clearDrag, onReorder],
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
      /* The map must never see the gesture that will move a row (v3 §7). */
      event.stopPropagation()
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
    [abortDrag, active, handleDragKeyDown, handlePointerMove, handlePointerUp],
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

  useEffect(() => () => clearDrag(), [clearDrag])

  /* FLIP only after the commit: measure once, invert once, settle in 180 ms. */
  useLayoutEffect(() => {
    const before = flipRef.current
    flipRef.current = null
    if (!before) return
    if (!motionEnabled()) return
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
    const frame = requestAnimationFrame(() => {
      for (const { element } of inverted) {
        element.style.transition = 'transform 180ms var(--ease-ui)'
        element.style.transform = 'translate3d(0, 0, 0)'
      }
      /* Clear the inline transition, or the next drag would start eased. */
      window.setTimeout(() => {
        for (const { element } of inverted) {
          element.style.transition = ''
          element.style.transform = ''
        }
      }, 220)
    })
    return () => cancelAnimationFrame(frame)
  }, [active])

  return (
    <div>
      <div ref={listRef} className="relative flex flex-col gap-0.5">
        {active.map(({ pref, spec }, index) => (
          <LayerRow
            key={spec.id}
            spec={spec}
            pref={pref}
            idPrefix={idPrefix}
            touch={touch}
            open={openRows.has(spec.id)}
            onToggle={() => onToggleRow(spec.id)}
            onHide={() => onHide(spec.id)}
            onOpacityChange={onOpacityChange}
            onReorderKey={onReorderKey}
            onDragPointerDown={onDragPointerDown}
            setRowElement={setRowElement}
            registerFocus={registerFocus}
            index={index}
            dragging={draggingId === spec.id}
            draggable={spec.renderer !== 'wind'}
            units={units}
            error={errors[spec.id]}
            unavailable={unavailable[spec.id]}
            aircraftStatus={aircraftStatus}
            aircraftCount={aircraftCount}
            onZoomToAircraft={onZoomToAircraft}
            vectorBasemapMissing={spec.vectorBasemapOnly === true && basemap === 'topo'}
          />
        ))}
        <div
          ref={indicatorRef}
          aria-hidden="true"
          data-testid="map-layer-drop-indicator"
          className="map-layer-drop-indicator pointer-events-none absolute inset-x-0 top-0 h-0.5 rounded-chip bg-accent opacity-0"
        />
      </div>
      <StationRow spec={station} idPrefix={idPrefix} touch={touch} units={units} />
    </div>
  )
}

type LayersTab = 'active' | 'catalog'

interface LayerSettingsProps extends MapLayersControlProps {
  idPrefix: string
  touch?: boolean
}

/**
 * The controls once: tabs, rows, catalogue and basemap. Both surfaces render
 * this with their own id prefix, so no behaviour forks between desktop and
 * phone (v3 §4.1).
 */
export function LayerSettings({
  idPrefix,
  layers,
  catalog = LAYER_CATALOG,
  onVisibleChange,
  onOpacityChange,
  onMove,
  onReorder,
  basemap,
  onBasemapChange,
  units = 'metric',
  unavailable = {},
  errors = {},
  aircraftStatus,
  aircraftCount = 0,
  onZoomToAircraft,
  touch = false,
}: LayerSettingsProps) {
  const [tab, setTab] = useState<LayersTab>('active')
  const [openRows, setOpenRows] = useState<ReadonlySet<string>>(() => new Set())
  const [announcement, setAnnouncement] = useState('')
  const [focusRequest, setFocusRequest] = useState<{
    target: 'add' | 'catalogue' | 'row'
    id?: string
    key: number
  } | null>(null)

  const tabRefs = useRef<Array<HTMLButtonElement | null>>([])
  const addButtonRef = useRef<HTMLButtonElement>(null)
  const addRefs = useRef(new Map<string, HTMLButtonElement>())
  const rowRefs = useRef(new Map<string, HTMLButtonElement>())
  const pendingFocus = useRef<'catalogue' | 'add' | null>(null)
  const lastAdded = useRef<string | null>(null)
  const focusKey = useRef(0)

  const requestFocus = useCallback((target: 'add' | 'catalogue' | 'row', id?: string) => {
    focusKey.current += 1
    setFocusRequest({ target, id, key: focusKey.current })
  }, [])

  const active = [...layers].reverse().flatMap((pref) => {
    const spec = layerById(pref.id, catalog)
    return pref.visible && spec?.userToggle ? [{ pref, spec }] : []
  })
  const station = catalog.find((spec) => !spec.userToggle)
  const available = catalog.filter((spec) => {
    if (!spec.userToggle) return false
    const pref = layers.find((entry) => entry.id === spec.id)
    return pref?.visible === false
  })

  const announce = useCallback((message: string) => setAnnouncement(message), [])

  const tabs: Array<{ id: LayersTab; label: string }> = [
    { id: 'active', label: 'Activas' },
    { id: 'catalog', label: 'Catálogo' },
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

  const onToggleRow = (id: string) => {
    setOpenRows((previous) => {
      const next = new Set(previous)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const addLayer = (spec: MapLayerSpec) => {
    onVisibleChange(spec.id, true)
    lastAdded.current = spec.id
    announce(`${spec.label} añadida`)
    pendingFocus.current = 'catalogue'
    /* Aircraft explains its zoom budget as soon as it is on (v3 §10); other
       layers start closed so the list stays quiet. */
    if (spec.id === 'aircraft') {
      setOpenRows((previous) => new Set(previous).add(spec.id))
    }
  }

  const hideLayer = (id: string) => {
    const label = layerById(id, catalog)?.label ?? id
    onVisibleChange(id, false)
    lastAdded.current = null
    announce(`${label} ocultada`)
    pendingFocus.current = 'add'
  }

  const showCatalogue = () => {
    setTab('catalog')
    pendingFocus.current = 'catalogue'
  }

  const showActive = () => {
    setTab('active')
    const target = lastAdded.current ?? active[0]?.spec.id
    if (!target) return
    const spec = layerById(target, catalog)
    const needsDetail =
      unavailable[target] !== undefined ||
      (spec?.vectorBasemapOnly === true && basemap === 'topo') ||
      (target === 'aircraft' && aircraftStatus !== undefined && aircraftStatus !== 'ready')
    if (needsDetail) {
      setOpenRows((previous) => new Set(previous).add(target))
    }
    requestFocus('row', target)
  }

  /* Focus follows the props update: after an add, the next available button;
     after a hide, the primary Add button. */
  useEffect(() => {
    const pending = pendingFocus.current
    if (!pending) return
    pendingFocus.current = null
    if (pending === 'add') requestFocus('add')
    else requestFocus('catalogue')
  }, [tab, layers, requestFocus])

  useEffect(() => {
    if (!focusRequest) return
    if (focusRequest.target === 'add') addButtonRef.current?.focus()
    else if (focusRequest.target === 'catalogue') {
      const next = available
        .map((spec) => addRefs.current.get(spec.id))
        .find((element): element is HTMLButtonElement => element !== undefined && !element.disabled)
      if (next) next.focus()
      else addButtonRef.current?.focus()
    } else if (focusRequest.id) {
      rowRefs.current.get(focusRequest.id)?.focus()
    }
    setFocusRequest(null)
  }, [available, focusRequest])

  return (
    <div className="flex min-h-0 flex-col">
      <div role="tablist" aria-label="Vistas de capas" onKeyDown={onTabKeyDown} className="flex gap-1 border-b border-line">
        {tabs.map((entry, index) => (
          <button
            key={entry.id}
            ref={(element) => {
              tabRefs.current[index] = element
            }}
            id={`${idPrefix}-tab-${entry.id}`}
            type="button"
            role="tab"
            aria-selected={tab === entry.id}
            aria-controls={`${idPrefix}-tabpanel`}
            tabIndex={tab === entry.id ? 0 : -1}
            onClick={() => setTab(entry.id)}
            className={cn(
              '-mb-px border-b-2 px-2 text-label focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
              tab === entry.id
                ? 'border-accent font-semibold text-fg'
                : 'border-transparent text-fg-2 hover:text-fg',
              touch ? 'min-h-11' : 'min-h-8',
            )}
          >
            {entry.label}
          </button>
        ))}
      </div>

      <div
        id={`${idPrefix}-tabpanel`}
        role="tabpanel"
        aria-labelledby={activeTabId}
        className="flex min-h-0 flex-col pt-2"
      >
        {tab === 'active' ? (
          <ActiveLayerList
            active={active}
            station={station}
            idPrefix={idPrefix}
            touch={touch}
            openRows={openRows}
            onToggleRow={onToggleRow}
            onHide={hideLayer}
            onOpacityChange={onOpacityChange}
            onMove={onMove}
            onReorder={onReorder}
            onAnnounce={announce}
            registerFocus={(id, element) => {
              if (element) rowRefs.current.set(id, element)
              else rowRefs.current.delete(id)
            }}
            errors={errors}
            unavailable={unavailable}
            aircraftStatus={aircraftStatus}
            aircraftCount={aircraftCount}
            onZoomToAircraft={onZoomToAircraft}
            basemap={basemap}
            units={units}
          />
        ) : (
          <div className="flex flex-col gap-2">
            {available.length ? (
              available.map((spec) => {
                const blocked = spec.vectorBasemapOnly === true && basemap === 'topo'
                return (
                  <div key={spec.id} className="border-t border-line/60 pt-2 first:border-t-0 first:pt-0">
                    <p className="text-label text-fg">{spec.label}</p>
                    {spec.description ? (
                      <p className="mt-0.5 text-caption leading-tight text-fg-3">
                        {spec.description}
                      </p>
                    ) : null}
                    {blocked ? (
                      <p className="mt-0.5 text-caption leading-tight text-fg-3">
                        Disponible con Positron u Oscuro
                      </p>
                    ) : null}
                    <button
                      ref={(element) => {
                        if (element) addRefs.current.set(spec.id, element)
                        else addRefs.current.delete(spec.id)
                      }}
                      type="button"
                      aria-label={`Añadir ${spec.label}`}
                      disabled={blocked}
                      onClick={() => addLayer(spec)}
                      className={cn(
                        'mt-1 inline-flex items-center gap-1 rounded-control border border-line px-2 text-label text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50',
                        touch ? 'min-h-11' : 'min-h-8',
                      )}
                    >
                      <Plus aria-hidden className="h-3.5 w-3.5" />
                      Añadir
                    </button>
                  </div>
                )
              })
            ) : (
              <p className="text-caption text-fg-3">Todas las capas están activas</p>
            )}
          </div>
        )}

        <div className="mt-2 flex flex-col gap-1.5">
          {tab === 'active' ? (
            <button
              ref={addButtonRef}
              type="button"
              onClick={showCatalogue}
              className={cn(
                'inline-flex items-center justify-center gap-1.5 rounded-control border border-line bg-panel-2 px-2 text-label font-medium text-fg hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
                touch ? 'min-h-11' : 'min-h-8',
              )}
            >
              <Plus aria-hidden className="h-3.5 w-3.5" />
              Añadir capa
            </button>
          ) : (
            <button
              type="button"
              onClick={showActive}
              className={cn(
                'inline-flex items-center justify-center rounded-control border border-line bg-panel-2 px-2 text-label font-medium text-fg hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
                touch ? 'min-h-11' : 'min-h-8',
              )}
            >
              Ver capas activas
            </button>
          )}

          <label className="label block" htmlFor={`${idPrefix}-basemap`}>
            Mapa base
          </label>
          <select
            id={`${idPrefix}-basemap`}
            value={basemap}
            onChange={(event) => onBasemapChange(event.target.value as BasemapId)}
            className={cn(
              'h-7 w-full truncate rounded-control border border-line bg-panel-2 py-0 pl-1.5 pr-7 text-[16px] leading-none text-fg-2 focus:border-accent focus:outline-none',
              !touch && 'sm:text-xs',
              touch && 'h-11 text-[16px]',
            )}
          >
            <option value="positron">Claro (Carto)</option>
            <option value="dark">Oscuro (Carto)</option>
            <option value="topo">Relieve (OpenTopoMap)</option>
          </select>
        </div>
      </div>

      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>
    </div>
  )
}

interface ResizeGesture {
  pointerId: number
  startX: number
  startWidth: number
}

/**
 * Desktop sidebar and rail (v3 §3). The track width is a CSS variable written
 * from refs while the pointer moves; React commits once on release. `open` and
 * `width` persist under `meteoml.map.layers-ui.v1`.
 */
export function MapLayersPanel({ workspaceRef, scheduleResize, ...settings }: MapLayersPanelProps) {
  const [ui, setUi] = useState(readLayersUi)
  const panelRef = useRef<HTMLDivElement>(null)
  const separatorRef = useRef<HTMLDivElement>(null)
  const railButtonRef = useRef<HTMLButtonElement>(null)
  const collapseButtonRef = useRef<HTMLButtonElement>(null)
  const frameRef = useRef<number | null>(null)
  const widthRef = useRef(ui.width)
  const dragRef = useRef<ResizeGesture | null>(null)
  const returnToRail = useRef(false)
  const focusCollapse = useRef(false)
  const [resizing, setResizing] = useState(false)

  const trackWidth = ui.open ? ui.width : RAIL_WIDTH
  const activeOverlays = settings.layers.filter((pref) => {
    const spec = layerById(pref.id, settings.catalog ?? LAYER_CATALOG)
    return pref.visible && spec?.userToggle
  }).length

  /* The grid root may not have its ref yet on the first layout pass (children
     run their layout effects first), so fall back to the panel's parent. */
  const gridRoot = () =>
    workspaceRef?.current ?? panelRef.current?.parentElement ?? panelRef.current

  const writeTrack = useCallback(
    (value: number) => {
      gridRoot()?.style.setProperty('--map-layers-w', `${value}px`)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [workspaceRef],
  )

  /* The grid root owns the variable; this runs before paint on every commit. */
  useLayoutEffect(() => {
    widthRef.current = ui.width
    writeTrack(trackWidth)
    const workspace = gridRoot()
    if (workspace) workspace.dataset.layersOpen = ui.open ? 'true' : 'false'
  }, [trackWidth, ui.open, ui.width, workspaceRef, writeTrack])

  useEffect(() => {
    scheduleResize?.()
  }, [trackWidth, scheduleResize])

  useEffect(() => {
    return () => {
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current)
      document.body.style.cursor = ''
    }
  }, [])

  useEffect(() => {
    if (ui.open) {
      if (!focusCollapse.current) return
      focusCollapse.current = false
      collapseButtonRef.current?.focus()
    } else if (returnToRail.current) {
      returnToRail.current = false
      railButtonRef.current?.focus()
    }
  }, [ui.open])

  const commitUi = (next: { open: boolean; width: number }) => {
    widthRef.current = next.width
    setUi(next)
    writeLayersUi(next)
    writeTrack(next.open ? next.width : RAIL_WIDTH)
  }

  const collapse = () => {
    if (!ui.open) return
    returnToRail.current = true
    commitUi({ open: false, width: ui.width })
  }

  const expand = () => {
    if (ui.open) return
    focusCollapse.current = true
    commitUi({ open: true, width: ui.width })
    scheduleResize?.()
  }

  const scheduleFrame = () => {
    if (frameRef.current !== null) return
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null
      scheduleResize?.()
      separatorRef.current?.setAttribute('aria-valuenow', String(widthRef.current))
    })
  }

  const onSeparatorPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || event.isPrimary === false) return
    event.preventDefault()
    event.stopPropagation()
    event.currentTarget.setPointerCapture?.(event.pointerId)
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startWidth: widthRef.current,
    }
    document.body.style.cursor = 'col-resize'
    setResizing(true)
  }

  const onSeparatorPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    const raw = state.startWidth + (event.clientX - state.startX)
    const logical = clampPanelWidth(raw)
    widthRef.current = logical
    let visual = logical
    if (raw < MIN_PANEL_WIDTH) {
      visual = MIN_PANEL_WIDTH - Math.min(16, (MIN_PANEL_WIDTH - raw) * 0.35)
    } else if (raw > MAX_PANEL_WIDTH) {
      visual = MAX_PANEL_WIDTH + Math.min(16, (raw - MAX_PANEL_WIDTH) * 0.35)
    }
    writeTrack(visual)
    scheduleFrame()
  }

  const finishResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    dragRef.current = null
    document.body.style.cursor = ''
    setResizing(false)
    try {
      event.currentTarget.releasePointerCapture(event.pointerId)
    } catch {
      /* already released */
    }
    commitUi({ open: ui.open, width: widthRef.current })
    scheduleResize?.()
  }

  const cancelResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    dragRef.current = null
    document.body.style.cursor = ''
    setResizing(false)
    widthRef.current = state.startWidth
    writeTrack(ui.open ? state.startWidth : RAIL_WIDTH)
    scheduleResize?.()
  }

  const resizeBy = (delta: number) => {
    commitUi({ open: ui.open, width: clampPanelWidth(ui.width + delta) })
  }

  const onSeparatorKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      collapse()
      return
    }
    if (event.key === 'ArrowLeft') {
      event.preventDefault()
      resizeBy(event.shiftKey ? -32 : -16)
    } else if (event.key === 'ArrowRight') {
      event.preventDefault()
      resizeBy(event.shiftKey ? 32 : 16)
    } else if (event.key === 'Home') {
      event.preventDefault()
      commitUi({ open: ui.open, width: MIN_PANEL_WIDTH })
    } else if (event.key === 'End') {
      event.preventDefault()
      commitUi({ open: ui.open, width: MAX_PANEL_WIDTH })
    }
  }

  return (
    <div
      ref={panelRef}
      data-layers-open={ui.open}
      onKeyDown={(event) => {
        if (event.key !== 'Escape' || !ui.open) return
        /* A row drag owns Escape while it is live: abort the drag, keep the
           panel open (v3 §4.4). The drag's own window listener does the abort. */
        if (panelRef.current?.querySelector('[data-dragging="true"]')) return
        event.preventDefault()
        collapse()
      }}
      className={cn(
        'map-layers-panel relative z-20 flex-col border-line bg-panel',
        'hidden md:flex',
        'md:absolute md:left-3 md:top-3 md:max-h-[calc(100%-76px)] md:w-72 md:rounded-panel md:border md:shadow-ui',
        'xl:relative xl:left-auto xl:top-auto xl:z-auto xl:h-full xl:max-h-none xl:w-auto xl:rounded-none xl:border-0 xl:border-r xl:shadow-none',
        !ui.open && 'md:w-12',
      )}
    >
      <div
        inert={!ui.open}
        aria-hidden={!ui.open}
        data-state={ui.open ? 'open' : 'closed'}
        className={cn(
          'flex flex-col overflow-hidden transition-[transform,opacity] ease-[var(--ease-ui)] motion-reduce:transition-none',
          ui.open
            ? 'relative min-h-0 flex-1 translate-x-0 opacity-100 duration-[240ms]'
            : 'pointer-events-none absolute inset-0 -translate-x-4 opacity-0 duration-[120ms]',
        )}
      >
        <div className="flex h-12 shrink-0 items-center justify-between gap-1 border-b border-line px-2">
          <h2 className="px-1 text-h2 font-semibold text-fg">Capas</h2>
          <button
            ref={collapseButtonRef}
            type="button"
            onClick={collapse}
            aria-label="Contraer panel de capas"
            className="-mr-1 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            <PanelLeftClose aria-hidden className="h-4 w-4" />
          </button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 py-2">
          <LayerSettings idPrefix="layers-panel" {...settings} />
        </div>
      </div>

      {!ui.open ? (
        <div className="map-layers-rail flex h-full w-12 shrink-0 flex-col items-center pt-0.5">
          <button
            ref={railButtonRef}
            type="button"
            onClick={expand}
            aria-label="Expandir panel de capas"
            aria-expanded={false}
            className="inline-flex h-11 w-11 items-center justify-center rounded-control text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
          >
            <Layers aria-hidden className="h-4 w-4" />
          </button>
          {activeOverlays > 1 ? (
            <span className="nums mt-0.5 text-caption text-fg-3">{activeOverlays}</span>
          ) : null}
        </div>
      ) : null}

      {ui.open ? (
        <div
          ref={separatorRef}
          role="separator"
          aria-orientation="vertical"
          aria-label="Anchura del panel de capas"
          aria-valuemin={MIN_PANEL_WIDTH}
          aria-valuemax={MAX_PANEL_WIDTH}
          aria-valuenow={ui.width}
          tabIndex={0}
          title="Arrastra para cambiar el ancho"
          onPointerDown={onSeparatorPointerDown}
          onPointerMove={onSeparatorPointerMove}
          onPointerUp={finishResize}
          onPointerCancel={cancelResize}
          onDoubleClick={() => commitUi({ open: ui.open, width: DEFAULT_PANEL_WIDTH })}
          onKeyDown={onSeparatorKeyDown}
          className={cn(
            'map-layers-resize absolute -right-1.5 top-0 z-30 h-full w-3 cursor-col-resize touch-none select-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            resizing && 'cursor-col-resize',
          )}
        >
          <span
            aria-hidden="true"
            className={cn(
              'pointer-events-none absolute left-[5px] top-0 h-full w-px bg-line-strong',
              resizing && 'bg-accent',
            )}
          />
        </div>
      ) : null}
    </div>
  )
}


