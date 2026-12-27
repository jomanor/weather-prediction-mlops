import {
  ArrowDown,
  ArrowUp,
  Columns2,
  GripVertical,
  RectangleHorizontal,
  X,
} from 'lucide-react'
import {
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import { useCities } from '@/api/queries'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented, type SegmentedOption } from '@/components/ui/Segmented'
import {
  DIURNAL_DAY_OPTIONS,
  HOUR_OPTIONS,
  VERIFICATION_DAY_OPTIONS,
  WIND_DAY_OPTIONS,
  type DashboardWidget,
  type WidgetConfig,
  type WidgetDays,
  type WidgetHours,
} from '@/features/dashboard/types'
import {
  WIDGET_BODIES,
  resolveWidgetCity,
  widgetDays,
  widgetDefinition,
  widgetHours,
  widgetSpan,
} from '@/features/dashboard/widgets'
import { cn } from '@/lib/cn'

function formatDayOption(value: WidgetDays): string {
  if (value === 1) return '24 h'
  if (value === 3) return '72 h'
  return `${value} d`
}

function buildDaySegments(
  base: readonly WidgetDays[],
  current: WidgetDays,
): ReadonlyArray<SegmentedOption<WidgetDays>> {
  const list: WidgetDays[] = [...base]
  if (!list.includes(current)) list.push(current)
  return list.map((value) => ({ value, label: formatDayOption(value) }))
}

const HOUR_SEGMENTS: ReadonlyArray<SegmentedOption<WidgetHours>> = HOUR_OPTIONS.map((value) => ({
  value,
  label: value === 168 ? '7 d' : `${value} h`,
}))

const COMPACT_HOUR_SEGMENTS: ReadonlyArray<SegmentedOption<WidgetHours>> = (
  [24, 48, 72] as const
).map((value) => ({
  value,
  label: `${value} h`,
}))

const DRAG_HYSTERESIS_PX = 5

interface WidgetCardProps {
  widget: DashboardWidget
  /** Position in the layout, 0-based — the up/down buttons are disabled at the ends. */
  index: number
  total: number
  isDragging?: boolean
  isDropTarget?: boolean
  registerCardRef?: (id: string, node: HTMLLIElement | null) => void
  onChange: (id: string, patch: WidgetConfig) => void
  onMove: (id: string, delta: -1 | 1) => void
  onRemove: (id: string) => void
  onDragStart?: (id: string) => void
  onDragOver?: (targetId: string | null) => void
  onDragEnd?: (sourceId: string, targetId: string | null) => void
}

function resolveDropTargetId(clientX: number, clientY: number): string | null {
  if (typeof document.elementsFromPoint !== 'function') return null
  const hits = document.elementsFromPoint(clientX, clientY)
  for (const el of hits) {
    const card = el.closest<HTMLElement>('[data-widget-id]')
    if (card?.dataset.widgetId) return card.dataset.widgetId
  }
  return null
}

/**
 * One card of `/panel`: direct pointer drag handle + accessible `Subir`/`Bajar`
 * reorder buttons, `1× / 2×` desktop span toggle, contextual control strip,
 * and prop-driven meteorological view body.
 */
export const WidgetCard = memo(function WidgetCard({
  widget,
  index,
  total,
  isDragging = false,
  isDropTarget = false,
  registerCardRef,
  onChange,
  onMove,
  onRemove,
  onDragStart,
  onDragOver,
  onDragEnd,
}: WidgetCardProps) {
  const definition = widgetDefinition(widget.type)
  const Body = WIDGET_BODIES[widget.type]
  const citySelectId = useId()

  const { data: cityList } = useCities()
  const cityNames = useMemo(() => (cityList ?? []).map((city) => city.name), [cityList])

  const city = resolveWidgetCity(widget, cityNames)
  const days = widgetDays(widget, definition)
  const hours = widgetHours(widget, definition)
  const span = widgetSpan(widget, definition)

  const diurnalSegments = useMemo(
    () => buildDaySegments(DIURNAL_DAY_OPTIONS, days),
    [days],
  )
  const windSegments = useMemo(
    () => buildDaySegments(WIND_DAY_OPTIONS, days),
    [days],
  )
  const mlSegments = useMemo(
    () => buildDaySegments(VERIFICATION_DAY_OPTIONS, days),
    [days],
  )

  const handleCitiesChange = useCallback(
    (nextCities: string[]) => onChange(widget.id, { cities: nextCities }),
    [onChange, widget.id],
  )

  const activeDragCleanupRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    return () => {
      activeDragCleanupRef.current?.()
      activeDragCleanupRef.current = null
    }
  }, [])

  const onHandlePointerDown = (event: ReactPointerEvent<HTMLButtonElement>) => {
    if ((typeof event.button === 'number' && event.button !== 0) || total < 2 || !onDragStart || !onDragEnd) {
      return
    }
    if (activeDragCleanupRef.current) return
    event.preventDefault()

    const handle = event.currentTarget
    const pointerId = event.pointerId
    const startX = event.clientX
    const startY = event.clientY
    let dragging = false
    let latestTarget: string | null = null
    let finished = false

    try {
      if (pointerId !== undefined) handle.setPointerCapture?.(pointerId)
    } catch {
      /* jsdom or synthetic events without active pointer id */
    }

    const matchesPointer = (ev: PointerEvent) =>
      ev.pointerId === undefined || pointerId === undefined || ev.pointerId === pointerId

    const detach = () => {
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', handleUp)
      window.removeEventListener('pointercancel', handleCancel)
      try {
        if (pointerId !== undefined && handle.hasPointerCapture?.(pointerId)) {
          handle.releasePointerCapture(pointerId)
        }
      } catch {
        /* Ignore release errors on detached nodes */
      }
      if (activeDragCleanupRef.current === cancelOnUnmount) {
        activeDragCleanupRef.current = null
      }
    }

    const handleMove = (moveEvent: PointerEvent) => {
      if (!matchesPointer(moveEvent)) return
      const dx = moveEvent.clientX - startX
      const dy = moveEvent.clientY - startY
      if (!dragging && Math.hypot(dx, dy) >= DRAG_HYSTERESIS_PX) {
        dragging = true
        onDragStart(widget.id)
      }
      if (!dragging) return
      const target = resolveDropTargetId(moveEvent.clientX, moveEvent.clientY)
      latestTarget = target && target !== widget.id ? target : null
      onDragOver?.(latestTarget)
    }

    const cleanup = (cancelled: boolean, endEvent?: PointerEvent) => {
      if (finished) return
      finished = true
      detach()
      if (!dragging) return
      if (cancelled) {
        onDragEnd(widget.id, null)
        return
      }
      const resolved =
        endEvent !== undefined
          ? resolveDropTargetId(endEvent.clientX, endEvent.clientY)
          : latestTarget
      const finalTarget =
        resolved === widget.id ? null : resolved !== null ? resolved : latestTarget
      onDragEnd(widget.id, finalTarget)
    }

    const handleUp = (upEvent: PointerEvent) => {
      if (!matchesPointer(upEvent)) return
      cleanup(false, upEvent)
    }
    const handleCancel = (cancelEvent: PointerEvent) => {
      if (!matchesPointer(cancelEvent)) return
      cleanup(true)
    }
    const cancelOnUnmount = () => cleanup(true)

    activeDragCleanupRef.current = cancelOnUnmount
    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', handleUp)
    window.addEventListener('pointercancel', handleCancel)
  }

  const useCompactHours = widget.type === 'meteogram' || widget.type === 'barometer'
  const effectiveHours: WidgetHours = useCompactHours && hours === 168 ? 72 : hours

  return (
    <li
      ref={(node) => registerCardRef?.(widget.id, node)}
      data-widget-id={widget.id}
      data-dragging={isDragging ? 'true' : undefined}
      data-drop-target={isDropTarget ? 'true' : undefined}
      className={cn(
        'motion-ui min-w-0',
        span === 2 && 'lg:col-span-2',
        isDragging && 'opacity-65',
        isDropTarget && 'rounded-panel ring-2 ring-accent ring-offset-2 ring-offset-bg',
      )}
    >
      <Panel
        flush
        className={cn(
          'min-w-0 overflow-hidden',
          isDragging && 'border-accent',
        )}
      >
        <PanelHeader
          title={
            <span className="flex items-center gap-1.5">
              {total > 1 ? (
                <button
                  type="button"
                  aria-label={`Arrastrar ${definition.title}`}
                  title="Arrastra para reordenar"
                  onPointerDown={onHandlePointerDown}
                  className="hidden h-7 w-6 shrink-0 cursor-grab items-center justify-center rounded-chip text-fg-3 touch-none hover:bg-panel-2 hover:text-fg active:cursor-grabbing md:inline-flex"
                >
                  <GripVertical aria-hidden="true" className="h-4 w-4" />
                </button>
              ) : null}
              <span>{definition.title}</span>
            </span>
          }
          actions={
            <>
              <Button
                size="sm"
                variant="ghost"
                aria-pressed={span === 2}
                aria-label={
                  span === 2
                    ? `Reducir ancho de ${definition.title}`
                    : `Ampliar ancho de ${definition.title}`
                }
                title={span === 2 ? 'Cambiar a media anchura (1×)' : 'Ampliar a ancho completo (2×)'}
                onClick={() => onChange(widget.id, { span: span === 2 ? 1 : 2 })}
                className="nums hidden lg:inline-flex"
              >
                {span === 2 ? (
                  <RectangleHorizontal aria-hidden="true" className="h-3.5 w-3.5" />
                ) : (
                  <Columns2 aria-hidden="true" className="h-3.5 w-3.5" />
                )}
                <span>{span}×</span>
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label={`Subir ${definition.title}`}
                disabled={index === 0}
                onClick={() => onMove(widget.id, -1)}
              >
                <ArrowUp aria-hidden="true" className="h-4 w-4" />
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label={`Bajar ${definition.title}`}
                disabled={index === total - 1}
                onClick={() => onMove(widget.id, 1)}
              >
                <ArrowDown aria-hidden="true" className="h-4 w-4" />
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label={`Quitar ${definition.title}`}
                onClick={() => onRemove(widget.id)}
              >
                <X aria-hidden="true" className="h-4 w-4" />
              </Button>
            </>
          }
        />

        {definition.controls.length > 0 ? (
          <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-line px-4 py-2">
            {definition.controls.includes('city') ? (
              <div className="flex min-w-0 items-center gap-2">
                <label htmlFor={citySelectId} className="label shrink-0">
                  Estación
                </label>
                <select
                  id={citySelectId}
                  value={city}
                  onChange={(event) => onChange(widget.id, { city: event.target.value })}
                  className="h-11 min-w-0 max-w-full rounded-control border border-line bg-panel px-2 text-body text-fg focus:border-accent focus:outline-none md:h-8 md:text-label pointer-coarse:h-11"
                >
                  {cityNames.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            ) : null}

            {definition.controls.includes('days') ? (
              <div className="flex items-center gap-2">
                <span className="label" aria-hidden="true">
                  Ventana
                </span>
                <Segmented
                  value={days}
                  onChange={(value) => onChange(widget.id, { days: value })}
                  options={diurnalSegments}
                  label={`Ventana · ${definition.title}`}
                />
              </div>
            ) : null}

            {definition.controls.includes('wind-days') ? (
              <div className="flex items-center gap-2">
                <span className="label" aria-hidden="true">
                  Ventana
                </span>
                <Segmented
                  value={days}
                  onChange={(value) => onChange(widget.id, { days: value })}
                  options={windSegments}
                  label={`Ventana · ${definition.title}`}
                />
              </div>
            ) : null}

            {definition.controls.includes('ml-days') ? (
              <div className="flex items-center gap-2">
                <span className="label" aria-hidden="true">
                  Ventana
                </span>
                <Segmented
                  value={days}
                  onChange={(value) => onChange(widget.id, { days: value })}
                  options={mlSegments}
                  label={`Ventana · ${definition.title}`}
                />
              </div>
            ) : null}

            {definition.controls.includes('hours') ? (
              <div className="flex items-center gap-2">
                <span className="label" aria-hidden="true">
                  Rango
                </span>
                <Segmented
                  value={effectiveHours}
                  onChange={(value) => onChange(widget.id, { hours: value })}
                  options={useCompactHours ? COMPACT_HOUR_SEGMENTS : HOUR_SEGMENTS}
                  label={`Rango · ${definition.title}`}
                />
              </div>
            ) : null}
          </div>
        ) : null}

        <div className="min-w-0 p-3">
          <Body
            city={city}
            cities={widget.cities}
            days={days}
            hours={effectiveHours}
            onCitiesChange={handleCitiesChange}
          />
        </div>
      </Panel>
    </li>
  )
})
