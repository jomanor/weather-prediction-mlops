import { ArrowDown, ArrowUp, ArrowUpDown, RotateCcw } from 'lucide-react'
import { memo, useCallback, useLayoutEffect, useMemo, useRef, useState, type MouseEvent } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Button } from '@/components/ui/Button'
import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { EmptyState } from '@/components/ui/Feedback'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { useTableColumns } from '@/hooks/useTableColumns'
import { cn } from '@/lib/cn'
import {
  clamp,
  compassPoint,
  EMPTY,
  formatPercent,
  formatRelative,
  formatTemperature,
  formatWind,
  isNum,
  PRECISION,
  type UnitSystem,
} from '@/lib/format'
import { rampColor } from '@/lib/ramps'
import {
  defaultColumns,
  filterRows,
  MIN_COLUMN_WIDTH,
  type ColumnSpec,
} from '@/lib/table-columns'
import { describeWeather, toneClass } from '@/lib/weather'

export interface StationRow {
  /** Registry name. Rows exist for every monitored station, even before the
   * producer has ingested any observation for them. */
  name: string
  station?: CurrentWeather
  /** Optional predicted rain probability in `[0, 1]` from `/map/stations`. */
  predictedRain?: number | null
}

interface StationTableProps {
  rows: StationRow[]
  /** Optional active city from the map/header; highlights its row non-destructively. */
  selectedCity?: string | null
}

type SortKey = 'name' | 'temperature' | 'rain' | 'wind' | 'age'
interface SortState {
  key: SortKey
  dir: 'asc' | 'desc'
}

const SORTABLE_KEYS = new Set<string>(['name', 'temperature', 'rain', 'wind', 'age'])

function isSortKey(id: string): id is SortKey {
  return SORTABLE_KEYS.has(id)
}

function weatherLabel(row: StationRow): string {
  const station = row.station
  return station ? describeWeather(station.weather_code, station.is_day).label : 'esperando datos'
}

function rainPercent(row: StationRow): number | null {
  return isNum(row.predictedRain) ? clamp(row.predictedRain * 100, 0, 100) : null
}

function windText(row: StationRow, units: UnitSystem): string {
  const station = row.station
  if (!station) return EMPTY
  const point = isNum(station.wind_direction) ? compassPoint(station.wind_direction) : ''
  return `${formatWind(station.wind_speed, units)} ${point}`.trim()
}

function observedMs(row: StationRow): number | null {
  const iso = row.station?.observed_at
  if (!iso) return null
  const ms = new Date(iso).getTime()
  return Number.isFinite(ms) ? ms : null
}

/**
 * The station list's fields. `Estación` carries the weather label under the
 * name; the remaining fields are one value each, formatted exactly as displayed
 * so a filter matches what the reader sees.
 *
 * Defaults fit a 390 px phone cleanly with Estación, Temp. and Último dato (no
 * forced horizontal scroll); Lluvia prev. and Viento join automatically from
 * `sm` up.
 */
function stationColumns(units: UnitSystem): ColumnSpec<StationRow>[] {
  return [
    {
      id: 'name',
      label: 'Estación',
      width: 168,
      min: 112,
      value: (row) => `${row.name} ${weatherLabel(row)}`,
    },
    {
      id: 'temperature',
      label: 'Temp.',
      width: 84,
      min: 68,
      align: 'right',
      value: (row) => formatTemperature(row.station?.temperature ?? null, units),
    },
    {
      id: 'rain',
      label: 'Lluvia prev.',
      width: 96,
      min: 76,
      wideOnly: true,
      align: 'right',
      hint: 'Probabilidad de lluvia prevista',
      value: (row) => formatPercent(rainPercent(row), PRECISION.percent),
    },
    {
      id: 'wind',
      label: 'Viento',
      width: 112,
      min: 88,
      wideOnly: true,
      align: 'right',
      value: (row) => windText(row, units),
    },
    {
      id: 'age',
      label: 'Último dato',
      width: 104,
      min: 84,
      align: 'right',
      hint: 'Tiempo transcurrido desde el último registro',
      value: (row) =>
        row.station ? formatRelative(row.station.observed_at, 'es-ES', 'short') : EMPTY,
    },
  ]
}

function compareNullableNumber(
  left: number | null | undefined,
  right: number | null | undefined,
  dir: 'asc' | 'desc',
): number {
  const leftValid = isNum(left)
  const rightValid = isNum(right)
  /* Stations without a reading sink to the bottom in either sort direction. */
  if (!leftValid && !rightValid) return 0
  if (!leftValid) return 1
  if (!rightValid) return -1
  return dir === 'asc' ? left - right : right - left
}

/**
 * Compact station list: five sortable, filterable, directly draggable and
 * resizable fields with persisted column preferences (`useTableColumns` +
 * `DraggableTableHeader`).
 *
 * Row hover and selection live on `<td>` cells (`group-hover`, `data-selected`
 * + `.row-hover`) rather than `tr::before`, preventing Blink's anonymous
 * table-cell 1-column shift bug. Clicking anywhere on a row opens Estación
 * while keeping the city cell a real semantic `<Link>` for keyboard and
 * middle-click navigation.
 */
export const StationTable = memo(function StationTable({
  rows,
  selectedCity = null,
}: StationTableProps) {
  const { units } = usePreferences()
  const location = useLocation()
  const navigate = useNavigate()
  const tableRef = useRef<HTMLTableElement>(null)
  const preResizeWidthsRef = useRef<Map<string, number> | null>(null)
  const [sort, setSort] = useState<SortState>({ key: 'name', dir: 'asc' })
  const specs = useMemo(() => stationColumns(units), [units])
  const table = useTableColumns('estaciones', specs)
  const columns = table.visible
  const windVisible = table.isVisible('wind')

  const defaultLayout = useMemo(() => defaultColumns(specs, table.wide), [specs, table.wide])
  const hasCustomWidth = useMemo(
    () =>
      table.columns.some((column) => {
        const baseline = defaultLayout.find((entry) => entry.id === column.id)
        return baseline !== undefined && column.width !== baseline.width
      }),
    [table.columns, defaultLayout],
  )

  const captureRenderedWidths = useCallback((): Map<string, number> => {
    const widths = new Map<string, number>()
    const tableEl = tableRef.current
    if (!tableEl) return widths
    for (const th of tableEl.querySelectorAll<HTMLTableCellElement>('thead th[data-col-id]')) {
      const colId = th.dataset.colId
      if (!colId) continue
      const rendered = Math.round(th.getBoundingClientRect().width)
      if (rendered > 0) widths.set(colId, rendered)
    }
    return widths
  }, [])

  /* Snapshot every visible column's rendered pixel width before flipping the
     table from proportional `'percent'` mode to explicit `'px'` mode so the
     first border drag never jolts sideways. */
  const resizeWithSnapshot = useCallback(
    (id: string, width: number) => {
      const captured = preResizeWidthsRef.current
      preResizeWidthsRef.current = null
      if (!hasCustomWidth) {
        const widths = captured && captured.size > 0 ? captured : captureRenderedWidths()
        for (const [colId, rendered] of widths) {
          if (colId !== id) table.resize(colId, rendered)
        }
      }
      table.resize(id, width)
    },
    [captureRenderedWidths, hasCustomWidth, table],
  )

  const tableWithSnapshotResize = useMemo(
    () => ({ ...table, resize: resizeWithSnapshot }),
    [table, resizeWithSnapshot],
  )
  const hasCustomColumns = useMemo(
    () =>
      table.columns.length !== defaultLayout.length ||
      table.columns.some((column, index) => {
        const baseline = defaultLayout[index]
        return (
          !baseline ||
          column.id !== baseline.id ||
          column.visible !== baseline.visible ||
          column.width !== baseline.width
        )
      }),
    [table.columns, defaultLayout],
  )

  const hasRows = rows.length > 0
  const visibleIdsKey = columns.map((column) => column.id).join(',')

  /* Synchronise `aria-sort` onto `DraggableTableHeader`'s `<th>` nodes so
     screen readers and tests get exact WAI-ARIA sort state on every column. */
  useLayoutEffect(() => {
    const tableEl = tableRef.current
    if (!tableEl) return
    for (const th of tableEl.querySelectorAll<HTMLTableCellElement>('thead th[data-col-id]')) {
      const id = th.dataset.colId
      if (!id || !isSortKey(id)) {
        th.removeAttribute('aria-sort')
        continue
      }
      const value = sort.key !== id ? 'none' : sort.dir === 'asc' ? 'ascending' : 'descending'
      th.setAttribute('aria-sort', value)
    }
  }, [sort, visibleIdsKey, hasRows])

  const toggleSort = (key: SortKey) =>
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === 'asc' ? 'desc' : 'asc' }
        : { key, dir: key === 'name' || key === 'age' ? 'asc' : 'desc' },
    )

  /* Keep any params this surface carries; only `city` changes. */
  const stationLink = useCallback(
    (name: string) => {
      const params = new URLSearchParams(location.search)
      params.set('city', name)
      return { pathname: '/estaciones', search: params.toString() }
    },
    [location.search],
  )

  const handleRowClick = useCallback(
    (event: MouseEvent<HTMLTableRowElement>, city: string) => {
      if (event.defaultPrevented || event.button !== 0) return
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
      const target = event.target as HTMLElement | null
      if (target?.closest('a, button, input, select')) return
      if (window.getSelection()?.toString()) return
      navigate(stationLink(city))
    },
    [navigate, stationLink],
  )

  const withObservations = useMemo(() => rows.filter((row) => row.station), [rows])

  const sorted = useMemo(() => {
    const compareName = (a: StationRow, b: StationRow) =>
      a.name.localeCompare(b.name, 'es', { sensitivity: 'base' })

    return [...rows].sort((a, b) => {
      if (sort.key === 'temperature') {
        return (
          compareNullableNumber(a.station?.temperature, b.station?.temperature, sort.dir) ||
          compareName(a, b)
        )
      }
      if (sort.key === 'rain') {
        return compareNullableNumber(rainPercent(a), rainPercent(b), sort.dir) || compareName(a, b)
      }
      if (sort.key === 'wind') {
        return (
          compareNullableNumber(a.station?.wind_speed, b.station?.wind_speed, sort.dir) ||
          compareName(a, b)
        )
      }
      if (sort.key === 'age') {
        /* Ascending age = freshest first (largest timestamp first). */
        const leftTs = observedMs(a)
        const rightTs = observedMs(b)
        const leftAge = leftTs === null ? null : -leftTs
        const rightAge = rightTs === null ? null : -rightTs
        return compareNullableNumber(leftAge, rightAge, sort.dir) || compareName(a, b)
      }
      const byName = compareName(a, b)
      return sort.dir === 'asc' ? byName : -byName
    })
  }, [rows, sort])

  const shown = useMemo(
    () => filterRows(sorted, table.columns, table.filters),
    [sorted, table.columns, table.filters],
  )

  const totalColumnWidth = useMemo(
    () => Math.max(1, columns.reduce((sum, column) => sum + column.width, 0)),
    [columns],
  )
  const minTableWidth = useMemo(
    () => columns.reduce((sum, column) => sum + (column.min ?? MIN_COLUMN_WIDTH), 0),
    [columns],
  )

  if (!rows.length) {
    return <EmptyState title="Sin estaciones registradas" />
  }

  const sortLabel = (key: SortKey, label: string, align?: 'left' | 'right') => {
    const active = sort.key === key
    const SortIcon = active ? (sort.dir === 'asc' ? ArrowUp : ArrowDown) : ArrowUpDown
    return (
      <button
        type="button"
        onClick={() => toggleSort(key)}
        className={cn(
          /* 0 ms sort toggle (high-frequency action); 44 px target on coarse pointers. */
          'inline-flex min-h-6 min-w-0 items-center gap-1 rounded-chip font-semibold hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent pointer-coarse:min-h-11 pointer-coarse:min-w-11',
          align === 'right' && 'justify-end',
          active ? 'text-fg' : 'text-fg-3',
        )}
      >
        <span className="truncate">{label}</span>
        <SortIcon
          aria-hidden="true"
          className={cn('h-3 w-3 shrink-0', active ? 'text-accent' : 'opacity-45')}
        />
      </button>
    )
  }

  const cellStateClass =
    '[@media(hover:hover)_and_(pointer:fine)]:group-hover:bg-accent-soft group-focus-within:bg-accent-soft group-data-[selected=true]:bg-accent-soft'

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-1.5">
        <span className="nums text-caption text-fg-3">
          {table.filtersActive ? `${shown.length} de ${rows.length} estaciones` : null}
        </span>
        <div className="ml-auto flex items-center gap-1.5">
          {table.filtersActive ? (
            <Button size="sm" variant="ghost" onClick={table.clearFilters}>
              Limpiar filtros
            </Button>
          ) : null}
          {hasCustomColumns ? (
            <Button size="sm" variant="ghost" onClick={table.reset}>
              <RotateCcw aria-hidden="true" className="h-3 w-3" />
              Restablecer columnas
            </Button>
          ) : null}
          <TableColumnsMenu
            columns={table.columns}
            onToggle={table.toggle}
            onMove={table.move}
            onResize={resizeWithSnapshot}
            onReset={table.reset}
          />
        </div>
      </div>
      <div
        /* Scroll region keeps sticky headers visible without horizontal scroll
           under default proportional columns. */
        role="region"
        aria-label="Tabla de estaciones"
        tabIndex={0}
        className={cn(
          'overscroll-contain sm:max-h-[420px] xl:max-h-[540px]',
          hasCustomWidth ? 'overflow-auto' : 'overflow-y-auto overflow-x-hidden',
        )}
      >
        <table
          ref={tableRef}
          className="w-full table-fixed border-collapse text-label"
          style={
            hasCustomWidth
              ? { minWidth: Math.max(minTableWidth, totalColumnWidth) }
              : undefined
          }
        >
          <DraggableColGroup columns={columns} mode={hasCustomWidth ? 'px' : 'percent'} />
          <thead
            className="sticky top-0 z-10 bg-panel"
            onPointerDownCapture={(event) => {
              if (hasCustomWidth) return
              const target = event.target as HTMLElement | null
              if (!target?.closest('[role="separator"]')) return
              preResizeWidthsRef.current = captureRenderedWidths()
            }}
          >
            <DraggableTableHeader
              table={tableWithSnapshotResize}
              tableRef={tableRef}
              className="bg-panel"
              cellClassName="bg-panel sm:px-2.5"
              renderHeader={(column) =>
                isSortKey(column.id)
                  ? sortLabel(column.id, column.label, column.align)
                  : column.label
              }
            />
            <TableFilterRow
              columns={columns}
              filters={table.filters}
              onChange={table.setFilter}
              className="bg-panel"
            />
          </thead>
          <tbody>
            {shown.map((row) => {
              const station = row.station
              /* Per-station day/night flag; never the viewer's clock. */
              const weather = station ? describeWeather(station.weather_code, station.is_day) : null
              const Icon = weather?.icon
              const isSelected = selectedCity === row.name
              const rainPct = rainPercent(row)

              return (
                <tr
                  key={row.name}
                  data-selected={isSelected ? 'true' : undefined}
                  onClick={(event) => handleRowClick(event, row.name)}
                  className="density-row row-hover group cursor-pointer border-b border-line/60 last:border-0"
                >
                  {columns.map((column, colIndex) => {
                    const firstCellAccent =
                      colIndex === 0
                        ? 'group-data-[selected=true]:shadow-[inset_2px_0_0_var(--accent)] [@media(hover:hover)_and_(pointer:fine)]:group-hover:shadow-[inset_2px_0_0_var(--accent)] group-focus-within:shadow-[inset_2px_0_0_var(--accent)]'
                        : undefined

                    switch (column.id) {
                      case 'name':
                        return (
                          <td
                            key={column.id}
                            className={cn('px-2 py-2 sm:px-2.5', cellStateClass, firstCellAccent)}
                          >
                            <div className="flex min-w-0 items-center gap-2">
                              {Icon ? (
                                <Icon
                                  aria-hidden="true"
                                  className={cn('h-4 w-4 shrink-0', toneClass[weather!.tone])}
                                />
                              ) : (
                                <span
                                  aria-hidden="true"
                                  className="h-4 w-4 shrink-0 rounded-full border border-dashed border-line-strong"
                                />
                              )}
                              <span className="min-w-0 flex-1">
                                <Link
                                  to={stationLink(row.name)}
                                  className="flex min-h-9 items-center truncate text-label font-medium text-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:block sm:min-h-0 pointer-coarse:flex pointer-coarse:min-h-9"
                                >
                                  <span className="truncate">{row.name}</span>
                                </Link>
                                <span className="flex min-w-0 items-baseline gap-2 text-caption text-fg-3">
                                  <span className="truncate">
                                    {weather?.label ?? 'esperando datos'}
                                  </span>
                                  {!windVisible && station && isNum(station.wind_speed) ? (
                                    <span className="nums shrink-0 sm:hidden">
                                      {formatWind(station.wind_speed, units)}
                                    </span>
                                  ) : null}
                                </span>
                              </span>
                            </div>
                          </td>
                        )
                      case 'temperature':
                        return (
                          <td
                            key={column.id}
                            className={cn(
                              'nums px-2 py-2 text-right text-fg sm:px-2.5',
                              cellStateClass,
                              firstCellAccent,
                            )}
                          >
                            <span className="inline-flex max-w-full items-center justify-end gap-1.5">
                              {isNum(station?.temperature) ? (
                                <span
                                  aria-hidden="true"
                                  data-testid="temp-swatch"
                                  className="h-3.5 w-1 shrink-0 rounded-chip"
                                  style={{ backgroundColor: rampColor('temp', station.temperature) }}
                                />
                              ) : null}
                              <span className="truncate font-semibold">
                                {formatTemperature(station?.temperature ?? null, units)}
                              </span>
                            </span>
                          </td>
                        )
                      case 'rain':
                        return (
                          <td
                            key={column.id}
                            className={cn(
                              'nums px-2 py-2 text-right sm:px-2.5',
                              rainPct !== null && rainPct >= 20
                                ? 'font-medium text-fg'
                                : rainPct !== null && rainPct > 0
                                  ? 'text-fg-2'
                                  : 'text-fg-3',
                              cellStateClass,
                              firstCellAccent,
                            )}
                          >
                            <span className="inline-flex max-w-full items-center justify-end gap-1.5">
                              {rainPct !== null && rainPct > 0 ? (
                                <span
                                  aria-hidden="true"
                                  data-testid="rain-swatch"
                                  className="h-3.5 w-1 shrink-0 rounded-chip"
                                  style={{ backgroundColor: rampColor('rain', rainPct, [0, 100]) }}
                                />
                              ) : null}
                              <span className="truncate">
                                {formatPercent(rainPct, PRECISION.percent)}
                              </span>
                            </span>
                          </td>
                        )
                      case 'wind':
                        return (
                          <td
                            key={column.id}
                            className={cn(
                              'nums px-2 py-2 text-right text-fg-2 sm:px-2.5',
                              cellStateClass,
                              firstCellAccent,
                            )}
                          >
                            <span className="block truncate">
                              {formatWind(station?.wind_speed ?? null, units)}
                              <span className="ml-1 text-fg-3">
                                {isNum(station?.wind_direction)
                                  ? compassPoint(station.wind_direction)
                                  : ''}
                              </span>
                            </span>
                          </td>
                        )
                      case 'age':
                        return (
                          <td
                            key={column.id}
                            className={cn(
                              'px-2 py-2 text-right sm:px-2.5',
                              cellStateClass,
                              firstCellAccent,
                            )}
                          >
                            {station ? (
                              <span className="nums block truncate text-caption text-fg-3">
                                {formatRelative(station.observed_at, 'es-ES', 'short')}
                              </span>
                            ) : (
                              <span className="text-caption text-fg-3">{EMPTY}</span>
                            )}
                          </td>
                        )
                      default:
                        return (
                          <td key={column.id} className={cn(cellStateClass, firstCellAccent)} />
                        )
                    }
                  })}
                </tr>
              )
            })}
            {!shown.length ? (
              <tr>
                <td colSpan={columns.length} className="px-3 py-6 text-center">
                  <p className="text-label text-fg-3">Ninguna estación coincide con los filtros.</p>
                  <Button size="sm" className="mt-2" onClick={table.clearFilters}>
                    Limpiar filtros
                  </Button>
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
        {withObservations.length < rows.length ? (
          <p className="border-t border-line px-3 py-2 text-caption text-fg-3">
            Estaciones sin lecturas recientes aparecen vacías.
          </p>
        ) : null}
      </div>
    </>
  )
})
