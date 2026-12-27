import { GripVertical } from 'lucide-react'
import { useEffect, useState, type ReactNode, type RefObject } from 'react'
import { createPortal } from 'react-dom'

import {
  useDraggableColumns,
  type DraggableColumnsTable,
} from '@/hooks/useDraggableColumns'
import { cn } from '@/lib/cn'
import type { TableColumn } from '@/lib/table-columns'

export interface DraggableColGroupProps<Row> {
  columns: readonly TableColumn<Row>[]
  /** Optional leading utility column widths in px (e.g. `[36]` for an expander button). */
  leadingWidths?: readonly number[]
  /** Optional trailing utility column widths in px. */
  trailingWidths?: readonly number[]
  /**
   * `'px'` writes explicit pixel widths (`style={{ width: column.width }}`).
   * `'percent'` distributes leading, data, and trailing widths proportionally
   * (`(w / total) * 100%`) so all `<col>` widths sum to exactly `100%` with
   * zero horizontal overflow until resized.
   */
  mode?: 'px' | 'percent'
}

/**
 * Matching `<colgroup>` carrying `data-col-id` on every configurable `<col>`
 * so direct border dragging mutates `<col>.style.width` at 60-120 fps with
 * zero React re-renders.
 */
export function DraggableColGroup<Row>({
  columns,
  leadingWidths = [],
  trailingWidths = [],
  mode = 'px',
}: DraggableColGroupProps<Row>) {
  const total =
    mode === 'percent'
      ? Math.max(
          1,
          leadingWidths.reduce((sum, width) => sum + width, 0) +
            columns.reduce((sum, column) => sum + column.width, 0) +
            trailingWidths.reduce((sum, width) => sum + width, 0),
        )
      : 1

  const formatWidth = (width: number) =>
    mode === 'percent' ? `${(width / total) * 100}%` : width

  return (
    <colgroup>
      {leadingWidths.map((width, index) => (
        <col key={`lead-${index}`} style={{ width: formatWidth(width) }} />
      ))}
      {columns.map((column) => (
        <col
          key={column.id}
          data-col-id={column.id}
          style={{ width: formatWidth(column.width) }}
        />
      ))}
      {trailingWidths.map((width, index) => (
        <col key={`trail-${index}`} style={{ width: formatWidth(width) }} />
      ))}
    </colgroup>
  )
}

export interface DraggableTableHeaderProps<Row> {
  table: DraggableColumnsTable<Row>
  /** Ref to the owning `<table>` element. */
  tableRef: RefObject<HTMLTableElement | null>
  /** Custom inner renderer for each `<th>` (e.g. a sort button). Defaults to `column.label`. */
  renderHeader?: (column: TableColumn<Row>) => ReactNode
  /** Optional leading utility `<th>` cell(s) before configurable columns (e.g. expander). */
  leading?: ReactNode
  /** Optional trailing utility `<th>` cell(s) after configurable columns. */
  trailing?: ReactNode
  /** Extra classes for the header `<tr>`. */
  className?: string
  /** Extra classes for each configurable `<th>`. */
  cellClassName?: string | ((column: TableColumn<Row>) => string)
  /** Disable pointer dragging/resizing. */
  disabled?: boolean
}

interface ContextMenuState {
  columnId: string
  label: string
  x: number
  y: number
}

/**
 * Drop-in `<thead>` header row delivering ad-hoc direct manipulation on every
 * data table:
 * - Drag any column header to reorder (6 px click-to-sort hysteresis, floating
 *   ghost pill, 2 px accent drop line, 180 ms FLIP settle)
 * - Drag any right border to resize `<col>` directly at 60 fps (double-click to
 *   auto-fit via offscreen canvas)
 * - Right-click any header for instant Auto-fit / Hide / Reset without leaving
 *   the table
 * - Full keyboard parity (`Alt + ArrowLeft/Right`, `role="separator"` Arrows)
 */
export function DraggableTableHeader<Row>({
  table,
  tableRef,
  renderHeader,
  leading,
  trailing,
  className,
  cellClassName,
  disabled = false,
}: DraggableTableHeaderProps<Row>) {
  const drag = useDraggableColumns({ table, tableRef, disabled })
  const [menu, setMenu] = useState<ContextMenuState | null>(null)

  useEffect(() => {
    if (!menu) return
    const close = () => setMenu(null)
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close()
    }
    window.addEventListener('pointerdown', close)
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('scroll', close, { passive: true })
    return () => {
      window.removeEventListener('pointerdown', close)
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('scroll', close)
    }
  }, [menu])

  const canHide = Boolean(table.toggle && table.visible.length > 1)
  const portalTarget = typeof document !== 'undefined' ? document.body : null

  return (
    <>
      <tr className={cn('border-b border-line', className)}>
        {leading}
        {table.visible.map((column, columnIndex) => {
          const headerProps = drag.getHeaderProps(column)
          const resizeProps = drag.getResizeHandleProps(column)
          const isRight = column.align === 'right'
          const isLast = columnIndex === table.visible.length - 1 && !trailing
          const extraCellClass =
            typeof cellClassName === 'function' ? cellClassName(column) : cellClassName

          return (
            <th
              key={column.id}
              ref={drag.registerHeader(column.id)}
              scope="col"
              title={column.hint}
              {...headerProps}
              onContextMenu={(event) => {
                if (disabled) return
                event.preventDefault()
                setMenu({
                  columnId: column.id,
                  label: column.label,
                  x: Math.min(event.clientX, (window.innerWidth || 1280) - 200),
                  y: Math.min(event.clientY, (window.innerHeight || 800) - 140),
                })
              }}
              className={cn(
                'label group/th relative select-none px-2 py-2 align-middle',
                !disabled && 'cursor-grab active:cursor-grabbing',
                isRight ? 'text-right' : 'text-left',
                drag.draggingId === column.id && 'opacity-45',
                extraCellClass,
              )}
            >
              <div
                className={cn(
                  'flex min-w-0 items-center gap-1',
                  isRight ? 'justify-end' : 'justify-start',
                )}
              >
                {!disabled ? (
                  <GripVertical
                    aria-hidden="true"
                    className="h-3 w-3 shrink-0 text-fg-3/70 opacity-0 transition-opacity group-hover/th:opacity-100 group-focus-within/th:opacity-100 pointer-coarse:hidden"
                  />
                ) : null}
                <span className="min-w-0 truncate">
                  {renderHeader ? renderHeader(column) : column.label}
                </span>
              </div>

              {!disabled ? (
                <div
                  {...resizeProps}
                  className={cn(
                    'group/resize absolute top-0 z-20 h-full w-2.5 cursor-col-resize touch-none select-none',
                    isLast ? 'right-0' : '-right-[5px]',
                  )}
                >
                  <span
                    aria-hidden="true"
                    className={cn(
                      'pointer-events-none absolute top-1.5 bottom-1.5 w-px bg-line transition-colors group-hover/resize:w-0.5 group-hover/resize:bg-accent group-data-[resizing=true]/resize:w-0.5 group-data-[resizing=true]/resize:bg-accent',
                      isLast ? 'right-0' : 'left-[4px]',
                    )}
                  />
                </div>
              ) : null}
            </th>
          )
        })}
        {trailing}
      </tr>

      {portalTarget
        ? createPortal(
            <>
              <div
                ref={drag.ghostRef}
                aria-hidden="true"
                style={{ opacity: 0 }}
                className="pointer-events-none fixed left-0 top-0 z-50 rounded-control border border-accent bg-panel px-2.5 py-1 text-caption font-semibold text-fg shadow-window"
              >
                {drag.draggingLabel}
              </div>
              <div
                ref={drag.indicatorRef}
                aria-hidden="true"
                style={{ opacity: 0 }}
                className="pointer-events-none fixed left-0 top-0 z-50 w-0.5 bg-accent"
              />
              <p role="status" aria-live="polite" className="sr-only">
                {drag.announcement}
              </p>
              {menu ? (
                <div
                  role="menu"
                  aria-label={`Opciones de columna ${menu.label}`}
                  style={{ left: menu.x, top: menu.y }}
                  onPointerDown={(event) => event.stopPropagation()}
                  className="fixed z-50 w-48 rounded-panel border border-line-strong bg-panel p-1 shadow-window"
                >
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      drag.autoFitColumn(menu.columnId)
                      setMenu(null)
                    }}
                    className="flex w-full items-center rounded-control px-2.5 py-1.5 text-left text-caption font-medium text-fg hover:bg-panel-2"
                  >
                    Autoajustar columna
                  </button>
                  {canHide ? (
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        table.toggle?.(menu.columnId)
                        setMenu(null)
                      }}
                      className="flex w-full items-center rounded-control px-2.5 py-1.5 text-left text-caption font-medium text-fg hover:bg-panel-2"
                    >
                      Ocultar columna
                    </button>
                  ) : null}
                  {table.reset ? (
                    <button
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        table.reset?.()
                        setMenu(null)
                      }}
                      className="mt-0.5 flex w-full items-center border-t border-line px-2.5 pt-1.5 pb-1 text-left text-caption font-medium text-fg-2 hover:bg-panel-2 hover:text-fg"
                    >
                      Restablecer columnas
                    </button>
                  ) : null}
                </div>
              ) : null}
            </>,
            portalTarget,
          )
        : null}
    </>
  )
}
