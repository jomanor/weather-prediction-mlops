/**
 * Column model for the data tables (UI-06).
 *
 * A table declares its fields once (`ColumnSpec`), the user decides which are
 * shown, in what order and how wide, and that layout is stored per table in
 * `localStorage` — there is no account yet (PLAT-02), so the browser is the
 * only scope that exists. The stored blob is parsed defensively: a stale id,
 * a bad width or a corrupt JSON leaves the table with its defaults instead of
 * throwing, and unknown ids are dropped rather than rendered.
 *
 * Widths are pixel hints on a `table-fixed` layout: what the user picks is
 * what the column gets, and long cells truncate (they carry a `title`), so a
 * narrow phone column never pushes the page sideways.
 */

/** Version in the storage key *and* in the payload: a format change starts fresh. */
export const TABLE_PREFS_VERSION = 1

export const MIN_COLUMN_WIDTH = 56
export const MAX_COLUMN_WIDTH = 480

export interface ColumnSpec<Row> {
  id: string
  label: string
  /** Default width in px; the browser distributes leftover space proportionally. */
  width: number
  min?: number
  max?: number
  align?: 'left' | 'right'
  /** Visible from `sm` up until the user saves a column set of their own. */
  wideOnly?: boolean
  /** Offered in the menu but off until chosen. */
  hidden?: boolean
  /** Tooltip for the header, the same string the header used to carry. */
  hint?: string
  /** Text the per-value filter matches: what the cell actually shows. */
  value: (row: Row) => string
}

export interface TableColumn<Row> extends ColumnSpec<Row> {
  visible: boolean
}

interface StoredColumn {
  id: string
  visible: boolean
  width: number
}

export function tableStorageKey(tableId: string): string {
  return `meteoml.table.${tableId}.v${TABLE_PREFS_VERSION}`
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value)))
}

function bounds(spec: ColumnSpec<unknown>): { min: number; max: number } {
  const min = spec.min ?? MIN_COLUMN_WIDTH
  const max = spec.max ?? MAX_COLUMN_WIDTH
  return { min, max: Math.max(min, max) }
}

/** Defaults for this viewport, before (or instead of) a stored layout. */
export function defaultColumns<Row>(
  specs: readonly ColumnSpec<Row>[],
  wide: boolean,
): TableColumn<Row>[] {
  return specs.map((spec) => {
    const { min, max } = bounds(spec as ColumnSpec<unknown>)
    return {
      ...spec,
      width: clamp(spec.width, min, max),
      visible: spec.hidden ? false : spec.wideOnly ? wide : true,
    }
  })
}

/**
 * Parse one stored layout. Returns `null` when there is nothing usable, so the
 * caller can fall back to the viewport defaults and re-write on first change.
 */
export function parseStoredColumns<Row>(
  raw: string | null,
  specs: readonly ColumnSpec<Row>[],
  wide: boolean,
): TableColumn<Row>[] | null {
  if (!raw) return null
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return null
  }
  if (!parsed || typeof parsed !== 'object') return null
  const record = parsed as Record<string, unknown>
  if (record.version !== TABLE_PREFS_VERSION || !Array.isArray(record.columns)) return null

  const byId = new Map(specs.map((spec) => [spec.id, spec]))
  const known = new Map<string, StoredColumn>()
  for (const entry of record.columns) {
    if (!entry || typeof entry !== 'object') continue
    const candidate = entry as Record<string, unknown>
    const id = candidate.id
    if (typeof id !== 'string' || !byId.has(id) || known.has(id)) continue
    const spec = byId.get(id)!
    const { min, max } = bounds(spec as ColumnSpec<unknown>)
    const width = typeof candidate.width === 'number' && Number.isFinite(candidate.width)
      ? candidate.width
      : spec.width
    known.set(id, { id, visible: candidate.visible === true, width: clamp(width, min, max) })
  }
  if (!known.size) return null

  /* Stored first, in the user's order; a column this build added afterwards
     keeps its default place at the end instead of disappearing. */
  const ordered: TableColumn<Row>[] = [...known.values()].map((stored) => ({
    ...byId.get(stored.id)!,
    visible: stored.visible,
    width: stored.width,
  }))
  for (const spec of specs) {
    if (!known.has(spec.id)) ordered.push(defaultColumns([spec], wide)[0])
  }
  /* A layout with every column off would be a blank table with no way back. */
  if (!ordered.some((column) => column.visible)) {
    const first = ordered.find((column) => !column.hidden) ?? ordered[0]
    first.visible = true
  }
  return ordered
}

export function serializeColumns<Row>(columns: readonly TableColumn<Row>[]): string {
  return JSON.stringify({
    version: TABLE_PREFS_VERSION,
    columns: columns.map(({ id, visible, width }) => ({ id, visible, width })),
  })
}

export function toggleColumn<Row>(columns: TableColumn<Row>[], id: string): TableColumn<Row>[] {
  const next = columns.map((column) =>
    column.id === id ? { ...column, visible: !column.visible } : column,
  )
  /* The last visible column stays: a table with no columns is not a state. */
  return next.some((column) => column.visible) ? next : columns
}

export function moveColumn<Row>(
  columns: TableColumn<Row>[],
  id: string,
  delta: -1 | 1,
): TableColumn<Row>[] {
  const from = columns.findIndex((column) => column.id === id)
  const to = from + delta
  if (from < 0 || to < 0 || to >= columns.length) return columns
  const next = [...columns]
  const moved = next[from]
  next[from] = next[to]
  next[to] = moved
  return next
}

/**
 * Move `sourceId` directly before or after `targetId`, preserving the existing
 * `meteoml.table.<id>.v1` serialized order format. Returns the original array
 * reference when the order would not change.
 */
export function reorderColumn<Row>(
  columns: TableColumn<Row>[],
  sourceId: string,
  targetId: string,
  place: 'before' | 'after' = 'before',
): TableColumn<Row>[] {
  if (sourceId === targetId) return columns
  const from = columns.findIndex((column) => column.id === sourceId)
  const target = columns.findIndex((column) => column.id === targetId)
  if (from < 0 || target < 0) return columns
  const next = [...columns]
  const [moved] = next.splice(from, 1)
  const adjustedTarget = next.findIndex((column) => column.id === targetId)
  const insertAt = place === 'after' ? adjustedTarget + 1 : adjustedTarget
  next.splice(insertAt, 0, moved)
  if (next.every((column, index) => column.id === columns[index].id)) return columns
  return next
}

export function resizeColumn<Row>(
  columns: TableColumn<Row>[],
  id: string,
  width: number,
): TableColumn<Row>[] {
  if (!Number.isFinite(width)) return columns
  return columns.map((column) => {
    if (column.id !== id) return column
    const { min, max } = bounds(column as ColumnSpec<unknown>)
    return { ...column, width: clamp(width, min, max) }
  })
}

/** Case- and accent-insensitive, so "malaga" finds "Málaga". */
export function normalizeFilterText(value: string): string {
  return value
    .normalize('NFD')
    .replace(/\p{Diacritic}/gu, '')
    .toLocaleLowerCase('es')
    .trim()
}

/**
 * Rows matching every active filter (AND across columns, substring per column).
 * Hidden columns are not filtered: what you cannot see cannot be narrowed by.
 */
export function filterRows<Row>(
  rows: readonly Row[],
  columns: readonly TableColumn<Row>[],
  filters: Readonly<Record<string, string>>,
): Row[] {
  const active = columns
    .filter((column) => column.visible)
    .map((column) => ({ column, query: normalizeFilterText(filters[column.id] ?? '') }))
    .filter((entry) => entry.query.length > 0)
  if (!active.length) return [...rows]
  return rows.filter((row) =>
    active.every(({ column, query }) =>
      normalizeFilterText(column.value(row)).includes(query),
    ),
  )
}

export function hasActiveFilters(filters: Readonly<Record<string, string>>): boolean {
  return Object.values(filters).some((value) => value.trim().length > 0)
}
