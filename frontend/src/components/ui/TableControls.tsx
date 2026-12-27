import { ChevronDown, ChevronUp, Columns3 } from 'lucide-react'
import { useCallback, useEffect, useId, useRef, useState } from 'react'

import { Button } from '@/components/ui/Button'
import type { TableColumn } from '@/lib/table-columns'
import { cn } from '@/lib/cn'

interface TableColumnsMenuProps<Row> {
  columns: readonly TableColumn<Row>[]
  onToggle: (id: string) => void
  onMove: (id: string, delta: -1 | 1) => void
  onResize: (id: string, width: number) => void
  onReset: () => void
}

/**
 * The column editor: show/hide, order and width, all keyboard-operable.
 *
 * Reordering is two buttons per column rather than drag-and-drop (a pointer-only
 * gesture would lock keyboard users out of their own layout), and the width is a
 * number input for the same reason. The menu is a plain button + panel, not a
 * dialog: it does not block the page, so Escape and an outside click both close
 * it and focus returns to the trigger.
 */
export function TableColumnsMenu<Row>({
  columns,
  onToggle,
  onMove,
  onResize,
  onReset,
}: TableColumnsMenuProps<Row>) {
  const [open, setOpen] = useState(false)
  const [position, setPosition] = useState<{
    top: number
    right: number
    height: number
    flipped: boolean
  } | null>(null)
  const panelId = useId()
  const trigger = useRef<HTMLButtonElement>(null)

  /* The panel is `position: fixed`: anchored to the trigger but outside the
     table panel's `overflow-hidden`, so a short table or the bottom navigation
     cannot clip it. It flips above the trigger when there is no room below. */
  const openAt = useCallback(() => {
    const rect = trigger.current?.getBoundingClientRect()
    if (!rect) return
    const height = Math.min(352, window.innerHeight - 24)
    const below = window.innerHeight - rect.bottom
    const flipped = below < height + 8
    const top = !flipped ? rect.bottom + 4 : Math.max(8, rect.top - height - 4)
    setPosition({ top, right: Math.max(8, window.innerWidth - rect.right), height, flipped })
    setOpen(true)
  }, [])

  useEffect(() => {
    if (!open) return
    const close = () => setOpen(false)
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      close()
      trigger.current?.focus()
    }
    window.addEventListener('keydown', onKey)
    /* Anchored coordinates go stale as soon as the page moves. */
    window.addEventListener('scroll', close, { passive: true })
    window.addEventListener('resize', close)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener('scroll', close)
      window.removeEventListener('resize', close)
    }
  }, [open])

  return (
    <div className="relative">
      <Button
        ref={trigger}
        size="sm"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        onClick={() => (open ? setOpen(false) : openAt())}
      >
        <Columns3 aria-hidden className="h-3.5 w-3.5 text-fg-3" />
        Columnas
      </Button>

      {open ? (
        <>
          <div
            aria-hidden="true"
            className="fixed inset-0 z-20"
            onClick={() => setOpen(false)}
          />
          <div
            id={panelId}
            role="group"
            aria-label="Columnas de la tabla"
            style={
              position
                ? { top: position.top, right: position.right, maxHeight: position.height }
                : undefined
            }
            className={cn(
              'popover-surface fixed z-50 flex w-88 max-w-[calc(100vw-2rem)] flex-col rounded-panel border border-line bg-panel p-2 shadow-ui',
              position?.flipped ? 'origin-bottom-right' : 'origin-top-right',
            )}
          >
            <ul className="min-h-0 flex-1 space-y-0.5 overflow-y-auto overscroll-contain">
              {columns.map((column, index) => (
                <li key={column.id} className="flex items-center gap-1.5 rounded-control py-1 pl-1.5">
                  <input
                    type="checkbox"
                    id={`${panelId}-${column.id}`}
                    checked={column.visible}
                    onChange={() => onToggle(column.id)}
                    className="h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
                  />
                  <label
                    htmlFor={`${panelId}-${column.id}`}
                    className="flex min-h-11 min-w-0 flex-1 items-center truncate text-body text-fg md:min-h-7 pointer-coarse:min-h-11"
                  >
                    {column.label}
                  </label>
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={`Mover ${column.label} arriba`}
                    disabled={index === 0}
                    onClick={() => onMove(column.id, -1)}
                  >
                    <ChevronUp aria-hidden className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={`Mover ${column.label} abajo`}
                    disabled={index === columns.length - 1}
                    onClick={() => onMove(column.id, 1)}
                  >
                    <ChevronDown aria-hidden className="h-3.5 w-3.5" />
                  </Button>
                  <input
                    type="number"
                    inputMode="numeric"
                    min={column.min}
                    max={column.max}
                    step={8}
                    value={column.width}
                    aria-label={`Ancho de ${column.label} en píxeles`}
                    onChange={(event) => onResize(column.id, Number(event.target.value))}
                    className="nums h-11 w-16 shrink-0 rounded-control border border-line bg-panel-2 px-1.5 text-right text-body text-fg focus:border-accent focus:outline-none md:h-7 pointer-coarse:h-11"
                  />
                </li>
              ))}
            </ul>
            <div className="mt-2 flex shrink-0 items-center justify-between border-t border-line px-1.5 pt-2">
              <span className="text-label text-fg-3">Se guarda en este navegador</span>
              <Button size="sm" variant="ghost" onClick={onReset}>
                Restablecer
              </Button>
            </div>
          </div>
        </>
      ) : null}
    </div>
  )
}

interface TableFilterRowProps<Row> {
  columns: readonly TableColumn<Row>[]
  filters: Readonly<Record<string, string>>
  onChange: (id: string, value: string) => void
  /** Cells before the first configurable column (the row expander, for example). */
  leading?: number
  className?: string
}

/**
 * One filter input per visible column. Values match what the cell shows, so
 * "8,3" finds a temperature and "produ" finds the production stage; the filter
 * compares accent- and case-insensitively (`lib/table-columns`).
 */
export function TableFilterRow<Row>({
  columns,
  filters,
  onChange,
  leading = 0,
  className,
}: TableFilterRowProps<Row>) {
  return (
    <tr className={cn('border-b border-line/60', className)}>
      {Array.from({ length: leading }, (_, index) => (
        <th key={`lead-${index}`} scope="col" aria-hidden="true" className="px-1 py-1" />
      ))}
      {columns.map((column) => (
        <th
          key={column.id}
          scope="col"
          className={cn(
            'min-w-0 overflow-hidden px-2 py-1 font-normal',
            column.align === 'right' ? 'text-right' : 'text-left',
          )}
        >
          <input
            type="search"
            value={filters[column.id] ?? ''}
            onChange={(event) => onChange(column.id, event.target.value)}
            aria-label={`Filtrar por ${column.label}`}
            placeholder="Filtrar"
            className="h-11 w-full min-w-0 max-w-full rounded-control border border-line bg-panel-2 px-1.5 text-body text-fg placeholder:text-fg-3 focus:border-accent focus:outline-none md:h-7 pointer-coarse:h-11"
          />
        </th>
      ))}
    </tr>
  )
}
