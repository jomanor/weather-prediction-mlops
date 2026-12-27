import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from 'react'

import { useOptionalPreferences } from '@/app/preferences'
import {
  MAX_COLUMN_WIDTH,
  MIN_COLUMN_WIDTH,
  reorderColumn,
  type TableColumn,
} from '@/lib/table-columns'

const DEFAULT_HYSTERESIS_PX = 6
const AUTOFIT_SLACK_PX = 36
const FALLBACK_CHAR_PX = 7.5

export interface DraggableColumnsTable<Row> {
  columns: readonly TableColumn<Row>[]
  visible: readonly TableColumn<Row>[]
  move: (id: string, delta: -1 | 1) => void
  resize: (id: string, width: number) => void
  /** Optional direct reorder callback; when omitted, applies `reorderColumn` via batched `move` calls. */
  reorder?: (sourceId: string, targetId: string, place: 'before' | 'after') => void
  toggle?: (id: string) => void
  reset?: () => void
}

export interface UseDraggableColumnsOptions<Row> {
  table: DraggableColumnsTable<Row>
  /** Ref to the `<table>` element (used for `<col>`, FLIP `<th>` snapshots, and canvas auto-fit). */
  tableRef: RefObject<HTMLTableElement | null>
  /** Horizontal pointer distance in px before drag begins (preserves click-to-sort). Default 6. */
  hysteresisPx?: number
  /** Disable pointer drag/resize (e.g. coarse touch override). */
  disabled?: boolean
}

export interface HeaderDragProps {
  'data-col-id': string
  'data-dragging'?: 'true'
  tabIndex?: number
  onPointerDown: (event: ReactPointerEvent<HTMLTableCellElement>) => void
  onClickCapture: (event: ReactMouseEvent<HTMLTableCellElement>) => void
  onKeyDown: (event: ReactKeyboardEvent<HTMLTableCellElement>) => void
}

export interface ColumnResizeHandleProps {
  role: 'separator'
  'aria-orientation': 'vertical'
  'aria-label': string
  'aria-valuemin': number
  'aria-valuemax': number
  'aria-valuenow': number
  'data-resizing'?: 'true'
  tabIndex: number
  title: string
  onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void
  onDoubleClick: (event: ReactMouseEvent<HTMLElement>) => void
  onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => void
}

export interface UseDraggableColumnsResult<Row> {
  /** Ref for the floating drag ghost pill (positioned directly via GPU `translate3d`). */
  ghostRef: RefObject<HTMLDivElement | null>
  /** Ref for the 2 px vertical accent drop insertion indicator (positioned via `translate3d`). */
  indicatorRef: RefObject<HTMLDivElement | null>
  /** Currently dragged column id, or `null` when idle. Flips only at drag start/end. */
  draggingId: string | null
  /** Currently dragged column label for the ghost pill. */
  draggingLabel: string | null
  /** Currently resized column id, or `null` when idle. Flips only at resize start/end. */
  resizingId: string | null
  /** Ref callback registering each configurable `<th>` for FLIP settle animations. */
  registerHeader: (id: string) => (node: HTMLTableCellElement | null) => void
  /** Spread onto each configurable `<th>`. */
  getHeaderProps: (column: TableColumn<Row>) => HeaderDragProps
  /** Spread onto each column's right-edge resize separator. */
  getResizeHandleProps: (column: TableColumn<Row>) => ColumnResizeHandleProps
  /** Measure visible header and cell text via offscreen canvas (0 forced reflow) and commit fitted width. */
  autoFitColumn: (columnId: string) => number | null
  /** Polite screen-reader announcement for reorder, resize and auto-fit actions. */
  announcement: string
}

interface CachedHeaderRect {
  id: string
  left: number
  right: number
  width: number
  midX: number
}

let cachedMeasureContext: CanvasRenderingContext2D | null | undefined

function getMeasureContext(): CanvasRenderingContext2D | null {
  if (cachedMeasureContext !== undefined) return cachedMeasureContext
  if (typeof document === 'undefined') {
    cachedMeasureContext = null
    return null
  }
  if (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent)) {
    cachedMeasureContext = null
    return null
  }
  try {
    const canvas = document.createElement('canvas')
    cachedMeasureContext = canvas.getContext('2d')
  } catch {
    cachedMeasureContext = null
  }
  return cachedMeasureContext
}

function measureTextPx(text: string, font: string): number {
  const trimmed = text.trim()
  if (!trimmed) return 0
  const ctx = getMeasureContext()
  if (ctx) {
    ctx.font = font
    return ctx.measureText(trimmed).width
  }
  return trimmed.length * FALLBACK_CHAR_PX
}

function columnBounds<Row>(column: TableColumn<Row>): { min: number; max: number } {
  const min = column.min ?? MIN_COLUMN_WIDTH
  const max = Math.max(min, column.max ?? MAX_COLUMN_WIDTH)
  return { min, max }
}

function clampPx(value: number, min: number, max: number): number {
  return Math.round(Math.min(max, Math.max(min, value)))
}

function findColElement(
  tableEl: HTMLTableElement | null,
  columnId: string,
  cellIndex: number,
): HTMLTableColElement | null {
  if (!tableEl) return null
  const cols = Array.from(tableEl.querySelectorAll<HTMLTableColElement>('colgroup col'))
  const byId = cols.find((col) => col.dataset.colId === columnId)
  if (byId) return byId
  return cols[cellIndex] ?? null
}

/**
 * Pure zero-reflow width measurement for double-click border auto-fit.
 * Uses a cached offscreen `<canvas>` 2D context over the `<th>` label and all
 * rendered `<td>` values in that column, clamped to `[min, max]`.
 */
export function measureAutoFitWidth<Row>(
  tableEl: HTMLTableElement | null,
  column: TableColumn<Row>,
): number {
  const { min, max } = columnBounds(column)
  if (!tableEl) return clampPx(column.width, min, max)

  const headers = Array.from(tableEl.querySelectorAll<HTMLTableCellElement>('thead th'))
  const th = headers.find((node) => node.dataset.colId === column.id)
  const cellIndex = th ? th.cellIndex : -1

  const headerFont =
    (th && typeof getComputedStyle === 'function' ? getComputedStyle(th).font : '') ||
    '600 12px sans-serif'
  let widest = measureTextPx(th?.textContent || column.label, headerFont)

  if (cellIndex >= 0) {
    const rows = Array.from(tableEl.querySelectorAll<HTMLTableRowElement>('tbody tr'))
    let bodyFont = ''
    for (const row of rows) {
      const cell = row.cells[cellIndex]
      if (!cell) continue
      if (!bodyFont && typeof getComputedStyle === 'function') {
        bodyFont = getComputedStyle(cell).font || '400 14px sans-serif'
      }
      const text = cell.textContent ?? ''
      const width = measureTextPx(text, bodyFont || '400 14px sans-serif')
      if (width > widest) widest = width
    }
  }

  return clampPx(Math.ceil(widest + AUTOFIT_SLACK_PX), min, max)
}

/**
 * Direct ad-hoc table column drag-to-reorder and border resize hook:
 * - 6 px horizontal hysteresis keeps sort-button clicks crisp and conflict-free
 * - Ref-driven floating ghost pill + 2 px vertical accent drop bar (0 rerenders/frame)
 * - 180 ms FLIP settle animation on shifted `<th>` elements (skipped under reduced motion)
 * - Direct `<col>.style.width` mutation on border resize (0 rerenders/frame) + double-click auto-fit
 * - Full keyboard parity: `Alt + ArrowLeft/Right` reorder + `role="separator"` Arrow resize
 */
export function useDraggableColumns<Row>({
  table,
  tableRef,
  hysteresisPx = DEFAULT_HYSTERESIS_PX,
  disabled = false,
}: UseDraggableColumnsOptions<Row>): UseDraggableColumnsResult<Row> {
  const prefs = useOptionalPreferences()
  const ghostRef = useRef<HTMLDivElement | null>(null)
  const indicatorRef = useRef<HTMLDivElement | null>(null)
  const headerNodesRef = useRef(new Map<string, HTMLTableCellElement>())
  const beforeFlipLeftsRef = useRef<Map<string, number> | null>(null)
  const pendingFocusRef = useRef<{ columnId: string; element: HTMLElement | null } | null>(null)
  const suppressClickRef = useRef(false)
  const suppressTimerRef = useRef<number | null>(null)
  const activeInteractionCleanupRef = useRef<(() => void) | null>(null)

  const tableApiRef = useRef(table)
  tableApiRef.current = table

  const [draggingId, setDraggingId] = useState<string | null>(null)
  const [draggingLabel, setDraggingLabel] = useState<string | null>(null)
  const [resizingId, setResizingId] = useState<string | null>(null)
  const [announcement, setAnnouncement] = useState('')

  const shouldAnimate = useCallback(() => {
    if (prefs) return prefs.effectiveMotion === 'full'
    if (typeof document !== 'undefined') {
      const mode = document.documentElement.dataset.motion
      if (mode === 'off' || mode === 'subtle') return false
    }
    return true
  }, [prefs])

  const snapshotHeaderLefts = useCallback(() => {
    const map = new Map<string, number>()
    for (const [id, node] of headerNodesRef.current.entries()) {
      map.set(id, node.getBoundingClientRect().left)
    }
    beforeFlipLeftsRef.current = map
  }, [])

  const commitReorder = useCallback(
    (sourceId: string, targetId: string, place: 'before' | 'after') => {
      const api = tableApiRef.current
      const currentColumns = [...api.columns]
      const nextColumns = reorderColumn(currentColumns, sourceId, targetId, place)
      if (nextColumns === currentColumns) return false

      snapshotHeaderLefts()

      if (api.reorder) {
        api.reorder(sourceId, targetId, place)
        return true
      }

      /* Compatibility bridge for standard `useTableColumns` (`move` only):
         React 19 batches synchronous functional updates into one render & write. */
      const fromIndex = currentColumns.findIndex((column) => column.id === sourceId)
      const toIndex = nextColumns.findIndex((column) => column.id === sourceId)
      if (fromIndex < 0 || toIndex < 0 || fromIndex === toIndex) return false
      const step: -1 | 1 = toIndex > fromIndex ? 1 : -1
      const steps = Math.abs(toIndex - fromIndex)
      for (let index = 0; index < steps; index += 1) {
        api.move(sourceId, step)
      }
      return true
    },
    [snapshotHeaderLefts],
  )

  /* Restore focus onto the reordered header (or its inner sort button) after DOM moves. */
  const visibleOrderKey = table.visible.map((column) => column.id).join(',')
  useLayoutEffect(() => {
    const pending = pendingFocusRef.current
    if (!pending) return
    pendingFocusRef.current = null
    const th = headerNodesRef.current.get(pending.columnId)
    const target =
      pending.element && pending.element.isConnected && th?.contains(pending.element)
        ? pending.element
        : th
    if (target && document.activeElement !== target) {
      target.focus({ preventScroll: true })
    }
  }, [visibleOrderKey])

  /* Run 180 ms FLIP settle on shifted headers whenever visible order changes. */
  useLayoutEffect(() => {
    const before = beforeFlipLeftsRef.current
    beforeFlipLeftsRef.current = null
    if (!before || !shouldAnimate()) return

    const animated: HTMLTableCellElement[] = []
    for (const [id, node] of headerNodesRef.current.entries()) {
      const previousLeft = before.get(id)
      if (previousLeft === undefined) continue
      const delta = previousLeft - node.getBoundingClientRect().left
      if (Math.abs(delta) < 1) continue
      node.style.transition = 'none'
      node.style.transform = `translate3d(${Math.round(delta)}px, 0, 0)`
      animated.push(node)
    }

    if (!animated.length) return

    let rafId = 0
    let timeoutId = 0
    const clearStyles = () => {
      for (const node of animated) {
        node.style.removeProperty('transition')
        node.style.removeProperty('transform')
      }
    }

    /* Flush the inverted transform so the next rAF always transitions cleanly. */
    void animated[0].offsetWidth

    rafId = requestAnimationFrame(() => {
      for (const node of animated) {
        node.style.transition = 'transform var(--motion-base) var(--ease-ui)'
        node.style.transform = 'translate3d(0, 0, 0)'
      }
      timeoutId = window.setTimeout(clearStyles, 220)
    })

    return () => {
      cancelAnimationFrame(rafId)
      window.clearTimeout(timeoutId)
      clearStyles()
    }
  }, [visibleOrderKey, shouldAnimate])

  useEffect(() => {
    return () => {
      activeInteractionCleanupRef.current?.()
      activeInteractionCleanupRef.current = null
      if (suppressTimerRef.current !== null) window.clearTimeout(suppressTimerRef.current)
    }
  }, [])

  const registerHeader = useCallback(
    (id: string) => (node: HTMLTableCellElement | null) => {
      if (node) headerNodesRef.current.set(id, node)
      else headerNodesRef.current.delete(id)
    },
    [],
  )

  const autoFitColumn = useCallback(
    (columnId: string): number | null => {
      const column = tableApiRef.current.columns.find((entry) => entry.id === columnId)
      if (!column) return null
      const fitted = measureAutoFitWidth(tableRef.current, column)
      const th = headerNodesRef.current.get(columnId)
      const colEl = findColElement(tableRef.current, columnId, th?.cellIndex ?? -1)
      if (colEl) colEl.style.width = `${fitted}px`
      tableApiRef.current.resize(columnId, fitted)
      setAnnouncement(`Columna ${column.label} ajustada a ${fitted} píxeles`)
      return fitted
    },
    [tableRef],
  )

  const getHeaderProps = useCallback(
    (column: TableColumn<Row>): HeaderDragProps => ({
      'data-col-id': column.id,
      ...(draggingId === column.id ? { 'data-dragging': 'true' as const } : {}),
      tabIndex: disabled ? undefined : 0,
      onPointerDown: (event: ReactPointerEvent<HTMLTableCellElement>) => {
        if (disabled || event.button !== 0) return
        if (activeInteractionCleanupRef.current) return
        const target = event.target as Element | null
        if (target?.closest('[role="separator"], input, select, textarea, [data-no-drag]')) {
          return
        }

        const handle = event.currentTarget
        const pointerId = event.pointerId
        const startX = event.clientX
        const startRect = handle.getBoundingClientRect()
        const grabOffsetX = startX - startRect.left
        const tableRect = tableRef.current?.getBoundingClientRect()

        let active = false
        let cachedRects: CachedHeaderRect[] = []
        let dropTarget: { targetId: string; place: 'before' | 'after'; x: number } | null = null

        const hideOverlays = () => {
          if (ghostRef.current) ghostRef.current.style.opacity = '0'
          if (indicatorRef.current) indicatorRef.current.style.opacity = '0'
        }

        const matchesPointer = (ev: PointerEvent) =>
          ev.pointerId === undefined || pointerId === undefined || ev.pointerId === pointerId

        const onMove = (moveEvent: PointerEvent) => {
          if (!matchesPointer(moveEvent)) return
          const dx = moveEvent.clientX - startX

          if (!active) {
            if (Math.abs(dx) < hysteresisPx) return
            active = true
            try {
              handle.setPointerCapture?.(pointerId)
            } catch {
              /* jsdom fallback */
            }
            /* Snapshot all visible `<th>` rects ONCE at drag start (0 per-move layout reads). */
            cachedRects = tableApiRef.current.visible
              .map((entry) => {
                const node = headerNodesRef.current.get(entry.id)
                if (!node) return null
                const rect = node.getBoundingClientRect()
                return {
                  id: entry.id,
                  left: rect.left,
                  right: rect.right,
                  width: rect.width,
                  midX: rect.left + rect.width / 2,
                }
              })
              .filter((entry): entry is CachedHeaderRect => entry !== null)

            setDraggingId(column.id)
            setDraggingLabel(column.label)
          }

          /* Update floating ghost pill via direct GPU translate3d (0 React commits). */
          if (ghostRef.current) {
            ghostRef.current.style.opacity = '1'
            ghostRef.current.style.transform = `translate3d(${Math.round(moveEvent.clientX - grabOffsetX)}px, ${Math.round(startRect.top)}px, 0)`
          }

          /* Resolve target column boundary from cached rects. */
          const others = cachedRects.filter((entry) => entry.id !== column.id)
          if (!others.length) {
            dropTarget = null
            if (indicatorRef.current) indicatorRef.current.style.opacity = '0'
            return
          }

          let chosen: { targetId: string; place: 'before' | 'after'; x: number } | null = null
          for (const candidate of others) {
            if (moveEvent.clientX <= candidate.midX) {
              chosen = { targetId: candidate.id, place: 'before', x: candidate.left }
              break
            }
          }
          if (!chosen) {
            const last = others[others.length - 1]
            chosen = { targetId: last.id, place: 'after', x: last.right }
          }
          dropTarget = chosen

          if (indicatorRef.current) {
            const barTop = Math.round(tableRect?.top ?? startRect.top)
            const barHeight = Math.round(tableRect?.height || startRect.height || 36)
            indicatorRef.current.style.opacity = '1'
            indicatorRef.current.style.height = `${barHeight}px`
            indicatorRef.current.style.transform = `translate3d(${Math.round(chosen.x - 1)}px, ${barTop}px, 0)`
          }
        }

        const detach = () => {
          window.removeEventListener('pointermove', onMove)
          window.removeEventListener('pointerup', onUp)
          window.removeEventListener('pointercancel', onCancel)
          window.removeEventListener('keydown', onEscape)
          try {
            if (handle.hasPointerCapture?.(pointerId)) handle.releasePointerCapture(pointerId)
          } catch {
            /* Ignore */
          }
          hideOverlays()
          if (activeInteractionCleanupRef.current === detach) {
            activeInteractionCleanupRef.current = null
          }
        }

        const cleanup = () => {
          detach()
          setDraggingId(null)
          setDraggingLabel(null)
        }

        const armClickSuppression = () => {
          suppressClickRef.current = true
          if (suppressTimerRef.current !== null) window.clearTimeout(suppressTimerRef.current)
          suppressTimerRef.current = window.setTimeout(() => {
            suppressClickRef.current = false
            suppressTimerRef.current = null
          }, 0)
        }

        const onUp = (upEvent: PointerEvent) => {
          if (!matchesPointer(upEvent)) return
          const wasActive = active
          const targetDrop = dropTarget
          cleanup()
          if (!wasActive) return
          armClickSuppression()
          if (targetDrop) {
            const moved = commitReorder(column.id, targetDrop.targetId, targetDrop.place)
            if (moved) {
              setAnnouncement(`Columna ${column.label} reordenada`)
            }
          }
        }

        const onCancel = (cancelEvent: PointerEvent) => {
          if (!matchesPointer(cancelEvent)) return
          const wasActive = active
          cleanup()
          if (wasActive) armClickSuppression()
        }

        const onEscape = (keyEvent: KeyboardEvent) => {
          if (keyEvent.key !== 'Escape') return
          keyEvent.preventDefault()
          const wasActive = active
          cleanup()
          if (wasActive) {
            armClickSuppression()
            setAnnouncement('Reordenación cancelada')
          }
        }

        activeInteractionCleanupRef.current = detach
        window.addEventListener('pointermove', onMove)
        window.addEventListener('pointerup', onUp)
        window.addEventListener('pointercancel', onCancel)
        window.addEventListener('keydown', onEscape)
      },
      onClickCapture: (event: ReactMouseEvent<HTMLTableCellElement>) => {
        if (!suppressClickRef.current) return
        event.preventDefault()
        event.stopPropagation()
        suppressClickRef.current = false
      },
      onKeyDown: (event: ReactKeyboardEvent<HTMLTableCellElement>) => {
        if (
          disabled ||
          !event.altKey ||
          event.ctrlKey ||
          event.metaKey ||
          (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')
        ) {
          return
        }
        const target = event.target as HTMLElement | null
        if (
          target &&
          (target.tagName === 'INPUT' ||
            target.tagName === 'TEXTAREA' ||
            target.tagName === 'SELECT' ||
            target.isContentEditable ||
            Boolean(target.closest?.('[contenteditable="true"]')))
        ) {
          return
        }

        /* Always prevent Chrome's Alt+ArrowLeft/Right Back/Forward navigation on table headers. */
        event.preventDefault()
        event.stopPropagation()

        const visible = tableApiRef.current.visible
        const index = visible.findIndex((entry) => entry.id === column.id)
        if (index < 0) return

        const delta = event.key === 'ArrowLeft' ? -1 : 1
        const neighbor = visible[index + delta]
        if (!neighbor) return

        pendingFocusRef.current = {
          columnId: column.id,
          element: document.activeElement instanceof HTMLElement ? document.activeElement : null,
        }
        const moved = commitReorder(
          column.id,
          neighbor.id,
          delta < 0 ? 'before' : 'after',
        )
        if (moved) {
          setAnnouncement(
            `Columna ${column.label} movida a la ${delta < 0 ? 'izquierda' : 'derecha'}`,
          )
        } else {
          pendingFocusRef.current = null
        }
      },
    }),
    [commitReorder, disabled, draggingId, hysteresisPx, tableRef],
  )

  const getResizeHandleProps = useCallback(
    (column: TableColumn<Row>): ColumnResizeHandleProps => {
      const { min, max } = columnBounds(column)
      return {
        role: 'separator',
        'aria-orientation': 'vertical',
        'aria-label': `Cambiar ancho de ${column.label}`,
        'aria-valuemin': min,
        'aria-valuemax': max,
        'aria-valuenow': column.width,
        ...(resizingId === column.id ? { 'data-resizing': 'true' as const } : {}),
        tabIndex: 0,
        title: 'Arrastra para ajustar ancho · doble clic para autoajustar',
        onPointerDown: (event: ReactPointerEvent<HTMLElement>) => {
          if (disabled || event.button !== 0) return
          if (activeInteractionCleanupRef.current) return
          event.stopPropagation()
          event.preventDefault()

          const handle = event.currentTarget
          const pointerId = event.pointerId
          const startX = event.clientX
          const th = headerNodesRef.current.get(column.id)
          const renderedWidth = th?.getBoundingClientRect().width
          const startWidth = clampPx(
            renderedWidth && renderedWidth > 0 ? renderedWidth : column.width,
            min,
            max,
          )
          const colEl = findColElement(tableRef.current, column.id, th?.cellIndex ?? -1)
          let latestWidth = startWidth

          try {
            handle.setPointerCapture?.(pointerId)
          } catch {
            /* jsdom fallback */
          }
          setResizingId(column.id)

          const matchesPointer = (ev: PointerEvent) =>
            ev.pointerId === undefined || pointerId === undefined || ev.pointerId === pointerId

          const onMove = (moveEvent: PointerEvent) => {
            if (!matchesPointer(moveEvent)) return
            const nextWidth = clampPx(startWidth + (moveEvent.clientX - startX), min, max)
            latestWidth = nextWidth
            /* Direct DOM mutation: 0 React commits per pointermove frame. */
            if (colEl) colEl.style.width = `${nextWidth}px`
            handle.setAttribute('aria-valuenow', String(nextWidth))
          }

          const detach = () => {
            window.removeEventListener('pointermove', onMove)
            window.removeEventListener('pointerup', onEnd)
            window.removeEventListener('pointercancel', onEnd)
            try {
              if (handle.hasPointerCapture?.(pointerId)) handle.releasePointerCapture(pointerId)
            } catch {
              /* Ignore */
            }
            if (activeInteractionCleanupRef.current === detach) {
              activeInteractionCleanupRef.current = null
            }
          }

          const onEnd = (endEvent: PointerEvent) => {
            if (!matchesPointer(endEvent)) return
            detach()
            setResizingId(null)
            if (latestWidth !== column.width) {
              tableApiRef.current.resize(column.id, latestWidth)
              setAnnouncement(`Ancho de ${column.label}: ${latestWidth} píxeles`)
            }
          }

          activeInteractionCleanupRef.current = detach
          window.addEventListener('pointermove', onMove)
          window.addEventListener('pointerup', onEnd)
          window.addEventListener('pointercancel', onEnd)
        },
        onDoubleClick: (event: ReactMouseEvent<HTMLElement>) => {
          event.stopPropagation()
          autoFitColumn(column.id)
        },
        onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => {
          /* Let Alt+Arrow bubble to <th> so column reordering works even from the resize handle. */
          if (event.altKey || event.ctrlKey || event.metaKey) return
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            autoFitColumn(column.id)
            return
          }
          const step = event.shiftKey ? 2 : 10
          let nextWidth: number | null = null
          if (event.key === 'ArrowLeft') nextWidth = clampPx(column.width - step, min, max)
          else if (event.key === 'ArrowRight') nextWidth = clampPx(column.width + step, min, max)
          else if (event.key === 'Home') nextWidth = min
          else if (event.key === 'End') nextWidth = max
          if (nextWidth === null) return

          event.preventDefault()
          event.stopPropagation()
          const th = headerNodesRef.current.get(column.id)
          const colEl = findColElement(tableRef.current, column.id, th?.cellIndex ?? -1)
          if (colEl) colEl.style.width = `${nextWidth}px`
          tableApiRef.current.resize(column.id, nextWidth)
          setAnnouncement(`Ancho de ${column.label}: ${nextWidth} píxeles`)
        },
      }
    },
    [autoFitColumn, disabled, resizingId, tableRef],
  )

  return {
    ghostRef,
    indicatorRef,
    draggingId,
    draggingLabel,
    resizingId,
    registerHeader,
    getHeaderProps,
    getResizeHandleProps,
    autoFitColumn,
    announcement,
  }
}
