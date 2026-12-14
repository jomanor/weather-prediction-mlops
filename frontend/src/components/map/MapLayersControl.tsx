import { ArrowDown, ArrowUp, ChevronDown, Layers, X } from 'lucide-react'
import {
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react'

import type { BasemapId } from '@/app/preferences'
import { cn } from '@/lib/cn'
import { RAMP_DOMAINS, RAMP_STEPS, rampToken } from '@/lib/ramps'

import type { AircraftStatus } from './aircraft'
import {
  LAYER_CATALOG,
  layerById,
  type LayerLegendSpec,
  type LayerPref,
  type MapLayerSpec,
} from './layer-catalog'

export const SHEET_ID = 'map-layers-sheet'

export interface MapLayersControlProps {
  layers: readonly LayerPref[]
  catalog?: readonly MapLayerSpec[]
  onVisibleChange: (id: string, visible: boolean) => void
  onOpacityChange: (id: string, opacity: number) => void
  onMove: (id: string, direction: 'up' | 'down') => void
  basemap: BasemapId
  onBasemapChange: (basemap: BasemapId) => void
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

function legendValue(legend: LayerLegendSpec, value: number, index: number): string {
  if (legend.format === 'temperature') return `${value}°`
  return index === 0 ? '0' : `${value}+ km/h`
}

/**
 * The layer controls, once. `touch` swaps the desktop panel's compact rows for
 * 44 px tap rows; the content comes from the catalogue, so a new layer needs
 * no JSX here.
 */
function LayerSettings({
  idPrefix,
  layers,
  catalog = LAYER_CATALOG,
  onVisibleChange,
  onOpacityChange,
  onMove,
  basemap,
  onBasemapChange,
  unavailable = {},
  errors = {},
  aircraftStatus,
  aircraftCount = 0,
  onZoomToAircraft,
  touch = false,
}: MapLayersControlProps & { idPrefix: string; touch?: boolean }) {
  /* The stored array is bottom → top; the control shows the top layer first. */
  const visibleOrder = [...layers].reverse()
  const legends = catalog.flatMap((layer) =>
    (layer.legend ?? []).map((legend) => ({ legend, layer })),
  )

  return (
    <>
      <div className="flex flex-col gap-2">
        {visibleOrder.map((pref, displayIndex) => {
          const layer = layerById(pref.id, catalog)
          if (!layer) return null
          const error = errors[layer.id]
          const canMoveUp = displayIndex > 0
          const canMoveDown = displayIndex < visibleOrder.length - 1
          const percent = Math.round(pref.opacity * 100)
          /* Buildings read the CARTO vector tiles; the raster topo basemap has
             no such source, so the switch explains itself instead of failing. */
          const vectorBasemapMissing = layer.vectorBasemapOnly === true && basemap === 'topo'
          const noteId = `${idPrefix}-note-${layer.id}`
          return (
            <div key={layer.id} className="flex flex-col gap-0.5">
              <label
                htmlFor={`${idPrefix}-layer-${layer.id}`}
                aria-describedby={vectorBasemapMissing ? noteId : undefined}
                className={cn(
                  'flex min-w-0 items-center gap-2 text-label text-fg-2 hover:text-fg',
                  vectorBasemapMissing ? 'cursor-not-allowed opacity-60' : 'cursor-pointer',
                  touch && 'min-h-11 text-body',
                )}
              >
                <input
                  id={`${idPrefix}-layer-${layer.id}`}
                  type="checkbox"
                  className={cn('accent-[var(--accent)]', touch ? 'h-4 w-4' : 'h-3.5 w-3.5')}
                  checked={pref.visible}
                  disabled={vectorBasemapMissing}
                  onChange={(event) => onVisibleChange(layer.id, event.target.checked)}
                />
                <span className="truncate">{layer.label}</span>
              </label>

              <div className="flex items-center gap-1 pl-5 sm:pl-5">
                <button
                  type="button"
                  onClick={() => onMove(layer.id, 'up')}
                  disabled={!canMoveUp}
                  aria-label={`Subir ${layer.label}`}
                  className={cn(
                    'inline-flex shrink-0 items-center justify-center rounded text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-30',
                    touch ? 'h-11 w-11' : 'h-5 w-5',
                  )}
                >
                  <ArrowUp aria-hidden className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={() => onMove(layer.id, 'down')}
                  disabled={!canMoveDown}
                  aria-label={`Bajar ${layer.label}`}
                  className={cn(
                    'inline-flex shrink-0 items-center justify-center rounded text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-30',
                    touch ? 'h-11 w-11' : 'h-5 w-5',
                  )}
                >
                  <ArrowDown aria-hidden className="h-3 w-3" />
                </button>

                <label className="flex min-w-0 flex-1 items-center gap-1.5">
                  <span className="sr-only">Opacidad de {layer.label}</span>
                  <span className="label shrink-0">Op.</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={5}
                    value={percent}
                    onChange={(event) => onOpacityChange(layer.id, Number(event.target.value) / 100)}
                    aria-label={`Opacidad de ${layer.label}`}
                    aria-valuetext={`${percent} %`}
                    className={cn(
                      'min-w-0 flex-1 cursor-pointer accent-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
                      touch ? 'h-11' : 'h-4',
                    )}
                  />
                </label>
              </div>

              {vectorBasemapMissing ? (
                <p id={noteId} className="pl-5 text-caption leading-tight text-fg-3">
                  Disponible con Positron u Oscuro
                </p>
              ) : layer.note && pref.visible ? (
                <p className="pl-5 text-caption leading-tight text-fg-3">{layer.note}</p>
              ) : null}
              {pref.visible && unavailable[layer.id] ? (
                <p className="pl-5 text-caption leading-tight text-warn">
                  {unavailable[layer.id]}
                </p>
              ) : null}
              {pref.visible && layer.id === 'aircraft' && aircraftStatus
                ? aircraftStatusLine(aircraftStatus, aircraftCount, onZoomToAircraft, touch)
                : null}
              {error ? (
                <p role="status" className="pl-5 text-caption leading-tight text-warn">
                  {error}
                </p>
              ) : null}
            </div>
          )
        })}
      </div>

      <label className={cn('label block', touch ? 'mt-3' : 'mt-2.5')} htmlFor={`${idPrefix}-basemap`}>
        Base
      </label>
      <select
        id={`${idPrefix}-basemap`}
        value={basemap}
        onChange={(event) => onBasemapChange(event.target.value as BasemapId)}
        className={cn(
          /* `pr-7` keeps the longest option ("Relieve (OpenTopoMap)", 135.9 px
             at 12 px) clear of the UA dropdown chevron instead of running
             under it. */
          'mt-1 h-7 w-full truncate rounded-[3px] border border-line bg-panel-2 py-0 pl-1.5 pr-7 text-[16px] leading-none text-fg-2 focus:border-accent focus:outline-none',
          /* 16 px on touch keeps iOS from zooming the viewport on focus. */
          !touch && 'sm:text-xs',
          /* 16 px stays: anything smaller makes iOS zoom on focus. */
          touch && 'h-11 text-[16px]',
        )}
      >
        <option value="positron">Claro (Carto)</option>
        <option value="dark">Oscuro (Carto)</option>
        <option value="topo">Relieve (OpenTopoMap)</option>
      </select>

      {legends.length ? (
        <RampLegends
          legends={legends}
          layers={layers}
          onVisibleChange={onVisibleChange}
          touch={touch}
          defaultOpen={!touch}
        />
      ) : null}
    </>
  )
}

/**
 * The aircraft feed has five visible states; each one has a sentence and, when
 * the viewport is out of range, the action that fixes it. Nothing here blocks
 * another layer.
 */
function aircraftStatusLine(
  status: AircraftStatus,
  count: number,
  onZoomToAircraft: (() => void) | undefined,
  touch: boolean,
) {
  const textClass = cn('pl-5 text-caption leading-tight', touch && 'text-body')
  if (status === 'skipped' && onZoomToAircraft) {
    return (
      <div className="flex flex-wrap items-center gap-2 pl-5">
        <p className="text-caption leading-tight text-fg-3">Acerca el mapa para ver vuelos</p>
        <button
          type="button"
          onClick={onZoomToAircraft}
          className={cn(
            'inline-flex items-center rounded-[3px] border border-line px-2 text-label text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
            touch ? 'min-h-11' : 'min-h-7',
          )}
        >
          Acercar el mapa
        </button>
      </div>
    )
  }
  if (status === 'skipped') {
    return <p className={textClass}>Acerca el mapa para ver vuelos</p>
  }
  if (status === 'unavailable') {
    return <p className={cn(textClass, 'text-warn')}>Tráfico aéreo no disponible</p>
  }
  if (status === 'loading') return <p className={textClass}>Cargando vuelos…</p>
  if (status === 'ready' && count === 0) {
    return <p className={textClass}>Sin vuelos en esta vista</p>
  }
  if (status === 'idle') return <p className={textClass}>Tráfico aéreo en espera</p>
  return null
}

/**
 * Legends are declared by their layer in the catalogue. They collapse behind a
 * keyboard-reachable header: closed on the phone sheet, open in the desktop
 * panel, so the map keeps its space at 360–390 px.
 */
function RampLegends({
  legends,
  layers,
  onVisibleChange,
  touch,
  defaultOpen,
}: {
  legends: ReadonlyArray<{ legend: LayerLegendSpec; layer: MapLayerSpec }>
  layers: readonly LayerPref[]
  onVisibleChange: (id: string, visible: boolean) => void
  touch: boolean
  defaultOpen: boolean
}) {
  const [open, setOpen] = useState(defaultOpen)
  const contentId = useId()
  return (
    <div className={cn('border-t border-line', touch ? 'mt-3 pt-1' : 'mt-2.5 pt-2')}>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={contentId}
        onClick={() => setOpen((value) => !value)}
        className={cn(
          'flex w-full items-center justify-between gap-2 text-left text-fg-2 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
          touch ? 'min-h-11' : 'min-h-7',
        )}
      >
        <span className="label truncate">Leyenda</span>
        <ChevronDown
          aria-hidden
          className={cn('h-3.5 w-3.5 shrink-0 transition-transform', !open && '-rotate-90')}
        />
      </button>

      <div id={contentId} hidden={!open} className={cn(open && 'pt-1')}>
        {legends.map(({ legend, layer }) => {
          const pref = layers.find((candidate) => candidate.id === layer.id)
          return (
            <RampLegend
              key={`${layer.id}-${legend.ramp}-${legend.title}`}
              legend={legend}
              visible={pref?.visible ?? true}
              onToggle={
                layer.userToggle && pref
                  ? () => onVisibleChange(layer.id, !pref.visible)
                  : undefined
              }
              className="mt-2 first:mt-0"
            />
          )
        })}
      </div>
    </div>
  )
}

/**
 * One data ramp as a four-step strip with its ends labelled. When the legend
 * belongs to a togglable layer its title is a real `aria-pressed` toggle, so
 * the legend shows or hides that layer, not just the whole legend block.
 */
function RampLegend({
  legend,
  visible = true,
  onToggle,
  className,
}: {
  legend: LayerLegendSpec
  visible?: boolean
  onToggle?: () => void
  className?: string
}) {
  const domain = legend.domain ?? RAMP_DOMAINS[legend.ramp]
  const steps = RAMP_STEPS[legend.ramp]
  return (
    <div className={className}>
      {onToggle ? (
        <button
          type="button"
          aria-label={legend.title}
          aria-pressed={visible}
          onClick={onToggle}
          className="mb-1 flex w-full items-center justify-between gap-2 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          <span className="label truncate">{legend.title}</span>
          <span className="text-caption text-fg-3">{visible ? 'Visible' : 'Oculta'}</span>
        </button>
      ) : (
        <div className="label mb-1">{legend.title}</div>
      )}
      <div className="flex h-2 overflow-hidden rounded-[2px]" aria-hidden="true">
        {Array.from({ length: steps }, (_, step) => (
          <span key={step} className="flex-1" style={{ background: rampToken(legend.ramp, step) }} />
        ))}
      </div>
      {/* Three columns with minmax(0,1fr) for the hint: labels can never run
          into each other, and the hint truncates rather than overflow. */}
      <div className="nums mt-0.5 grid grid-cols-[auto_minmax(0,1fr)_auto] items-baseline gap-1 text-caption text-fg-3">
        <span className="whitespace-nowrap">{legendValue(legend, domain[0], 0)}</span>
        <span className="truncate text-center">{legend.hint}</span>
        <span className="whitespace-nowrap">{legendValue(legend, domain[1], 1)}</span>
      </div>
    </div>
  )
}

/**
 * Desktop (>= `sm`): a column docked *next to* the map, not floating over it.
 *
 * Floating inside the map hid ~230x460 px of the canvas and covered the
 * bottom-right zoom control whenever the list grew; as a sibling column the
 * map keeps its full hit area and the panel scrolls on its own.
 */
export function MapLayersPanel(props: MapLayersControlProps) {
  return (
    <div className="hidden w-44 shrink-0 overflow-y-auto border-l border-line bg-panel p-2.5 sm:block">
      <div className="label mb-1.5">Capas</div>
      <LayerSettings idPrefix="layers-panel" {...props} />
    </div>
  )
}

/**
 * Phone (`< sm`): the panel collapses into a 44 px "Capas" button over the map
 * and a bottom sheet with the same content. The sheet stops above the bottom
 * navigation (`--nav-h` + `--safe-bottom`), scrolls if it outgrows the screen
 * and closes on backdrop tap, Escape or its close button — **not** on a layer
 * or basemap change: "radar on + dark basemap" must cost two taps, not four.
 *
 * Both surfaces are in the DOM and switched by CSS: `display: none` takes the
 * hidden one out of the tab order, so no control is ever unreachable and no
 * media query has to run before the first paint.
 */
export function MobileMapLayers(props: MapLayersControlProps) {
  const [open, setOpen] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const sheetRef = useRef<HTMLDivElement>(null)
  const closeRef = useRef<HTMLButtonElement>(null)

  /* Escape closes from anywhere, focus lands on the close button and goes back
     to the button that opened the sheet, so the next Tab does not restart at
     the top of the page. */
  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      setOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    closeRef.current?.focus()
    const trigger = triggerRef.current
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      trigger?.focus()
    }
  }, [open])

  /* Keep Tab inside the sheet while it is open. */
  const onSheetKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Tab') return
    const root = sheetRef.current
    if (!root) return
    const focusable = Array.from(
      root.querySelectorAll<HTMLElement>('button, input, select, [href]'),
    ).filter((node) => !node.hasAttribute('disabled'))
    if (focusable.length < 2) return
    const first = focusable[0]
    const last = focusable[focusable.length - 1]
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault()
      last.focus()
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault()
      first.focus()
    }
  }

  const close = () => setOpen(false)

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen(true)}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-controls={open ? SHEET_ID : undefined}
        className="absolute right-2 top-2 z-10 inline-flex min-h-11 items-center gap-1.5 rounded-[3px] border border-line bg-panel px-3 text-label font-medium text-fg shadow-ui sm:hidden"
      >
        <Layers aria-hidden className="h-4 w-4 text-fg-2" />
        Capas
      </button>

      {open ? (
        <div
          className="fixed inset-0 z-50 flex items-end bg-fg/25 sm:hidden"
          onPointerDown={(event) => {
            if (event.target === event.currentTarget) close()
          }}
        >
          <div
            ref={sheetRef}
            id={SHEET_ID}
            role="dialog"
            aria-modal="true"
            aria-label="Capas del mapa"
            onKeyDown={onSheetKeyDown}
            className="animate-in w-full overflow-y-auto rounded-t-[var(--radius-panel)] border-t border-line bg-panel px-4 pt-3 pb-3 shadow-sheet"
            /* Clear of the fixed bottom nav and the iOS home indicator. */
            style={{
              marginBottom: 'calc(var(--nav-h) + var(--safe-bottom))',
              maxHeight: 'calc(100svh - var(--nav-h) - var(--safe-bottom) - 3.5rem)',
            }}
          >
            <div className="mb-1 flex items-center justify-between">
              <h2 className="text-h2 font-semibold text-fg">Capas</h2>
              <button
                ref={closeRef}
                type="button"
                onClick={close}
                aria-label="Cerrar capas"
                className="-mr-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-[3px] text-fg-3 hover:text-fg"
              >
                <X aria-hidden className="h-4 w-4" />
              </button>
            </div>

            <LayerSettings
              idPrefix="layers-sheet"
              touch
              {...props}
            />
          </div>
        </div>
      ) : null}
    </>
  )
}
