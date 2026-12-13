import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import {
  defaultColumns,
  hasActiveFilters,
  moveColumn,
  parseStoredColumns,
  resizeColumn,
  serializeColumns,
  tableStorageKey,
  toggleColumn,
  type ColumnSpec,
  type TableColumn,
} from '@/lib/table-columns'

const WIDE_QUERY = '(min-width: 640px)'

/** `matchMedia` kept in sync: the default column set depends on the viewport. */
function useWideViewport(): boolean {
  const [wide, setWide] = useState(
    () => typeof window !== 'undefined' && window.matchMedia?.(WIDE_QUERY).matches === true,
  )
  useEffect(() => {
    const media = window.matchMedia?.(WIDE_QUERY)
    if (!media) return
    const update = () => setWide(media.matches)
    update()
    media.addEventListener?.('change', update)
    return () => media.removeEventListener?.('change', update)
  }, [])
  return wide
}

interface ColumnState<Row> {
  columns: TableColumn<Row>[]
  /** True once the user changed something: their set wins over viewport defaults. */
  custom: boolean
}

function readState<Row>(
  tableId: string,
  specs: readonly ColumnSpec<Row>[],
  wide: boolean,
): ColumnState<Row> {
  try {
    const stored = parseStoredColumns(localStorage.getItem(tableStorageKey(tableId)), specs, wide)
    if (stored) return { columns: stored, custom: true }
  } catch {
    /* Storage can be unavailable (private mode, quota); defaults still work. */
  }
  return { columns: defaultColumns(specs, wide), custom: false }
}

export interface TableColumns<Row> {
  /** Every column, in the user's order, with its visibility and width. */
  columns: TableColumn<Row>[]
  visible: TableColumn<Row>[]
  wide: boolean
  isVisible: (id: string) => boolean
  toggle: (id: string) => void
  move: (id: string, delta: -1 | 1) => void
  resize: (id: string, width: number) => void
  reset: () => void
  filters: Readonly<Record<string, string>>
  filtersActive: boolean
  setFilter: (id: string, value: string) => void
  clearFilters: () => void
}

/**
 * Per-table column layout and value filters.
 *
 * `specs` must be stable (a module-level constant): it is the table's field
 * list, not a render product.
 */
export function useTableColumns<Row>(
  tableId: string,
  specs: readonly ColumnSpec<Row>[],
): TableColumns<Row> {
  const wide = useWideViewport()
  const [state, setState] = useState(() => readState(tableId, specs, wide))
  const [filters, setFilters] = useState<Record<string, string>>({})

  /* Until the user saves a layout, the default set follows the viewport. */
  useEffect(() => {
    if (state.custom) return
    setState((current) =>
      current.custom
        ? current
        : { columns: defaultColumns(specs, wide), custom: false },
    )
  }, [wide, specs, state.custom])

  /*
   * A saved layout stores order, visibility and width — never the cell
   * factories. When `specs` is rebuilt for another reason (the unit switch
   * changes every value formatter), the retained columns must pick up the new
   * spec or the filters keep matching the units they were built for.
   */
  const specsRef = useRef(specs)
  useEffect(() => {
    if (specsRef.current === specs) return
    specsRef.current = specs
    setState((current) => {
      if (!current.custom) return current
      const byId = new Map(specs.map((spec) => [spec.id, spec]))
      const columns = current.columns.flatMap((column) => {
        const spec = byId.get(column.id)
        return spec ? [{ ...spec, visible: column.visible, width: column.width }] : []
      })
      return { columns, custom: true }
    })
  }, [specs])

  const key = tableStorageKey(tableId)
  useEffect(() => {
    if (!state.custom) return
    try {
      localStorage.setItem(key, serializeColumns(state.columns))
    } catch {
      /* Persisting is best-effort; the table still works for this session. */
    }
  }, [key, state])

  const apply = useCallback(
    (update: (columns: TableColumn<Row>[]) => TableColumn<Row>[]) => {
      setState((current) => {
        const columns = update(current.columns)
        return columns === current.columns ? current : { columns, custom: true }
      })
    },
    [],
  )

  const toggle = useCallback((id: string) => apply((columns) => toggleColumn(columns, id)), [apply])
  const move = useCallback(
    (id: string, delta: -1 | 1) => apply((columns) => moveColumn(columns, id, delta)),
    [apply],
  )
  const resize = useCallback(
    (id: string, width: number) => apply((columns) => resizeColumn(columns, id, width)),
    [apply],
  )
  const reset = useCallback(() => {
    try {
      localStorage.removeItem(key)
    } catch {
      /* Nothing to remove if storage is unavailable. */
    }
    setState({ columns: defaultColumns(specs, wide), custom: false })
  }, [key, specs, wide])

  const setFilter = useCallback((id: string, value: string) => {
    setFilters((current) => ({ ...current, [id]: value }))
  }, [])
  const clearFilters = useCallback(() => setFilters({}), [])

  const visible = useMemo(() => state.columns.filter((column) => column.visible), [state.columns])
  // Only filters on *visible* columns narrow the rows (`filterRows` skips a
  // hidden column's filter), so the indicator must follow the same rule: a
  // filtered-then-hidden column leaves every row visible and must not claim
  // the table is filtered.
  const filtersActive = useMemo(
    () => visible.some((column) => hasActiveFilters({ [column.id]: filters[column.id] ?? "" })),
    [visible, filters],
  )
  const isVisible = useCallback(
    (id: string) => state.columns.some((column) => column.id === id && column.visible),
    [state.columns],
  )

  return {
    columns: state.columns,
    visible,
    wide,
    isVisible,
    toggle,
    move,
    resize,
    reset,
    filters,
    filtersActive,
    setFilter,
    clearFilters,
  }
}
