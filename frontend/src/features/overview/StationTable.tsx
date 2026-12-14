import { memo, useMemo, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Button } from '@/components/ui/Button'
import { EmptyState } from '@/components/ui/Feedback'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { useTableColumns } from '@/hooks/useTableColumns'
import { cn } from '@/lib/cn'
import {
  compassPoint,
  formatRelative,
  formatTemperature,
  formatWind,
  isNum,
  type UnitSystem,
} from '@/lib/format'
import { filterRows, type ColumnSpec } from '@/lib/table-columns'
import { describeWeather, toneClass } from '@/lib/weather'

export interface StationRow {
  /** Registry name. Rows exist for every monitored station, even before the
   * producer has ingested any observation for them. */
  name: string
  station?: CurrentWeather
}

interface StationTableProps {
  rows: StationRow[]
}

type SortKey = 'name' | 'temperature'
interface SortState {
  key: SortKey
  dir: 'asc' | 'desc'
}

function weatherLabel(row: StationRow): string {
  const station = row.station
  return station ? describeWeather(station.weather_code, station.is_day).label : 'esperando ingesta'
}

function windText(row: StationRow, units: UnitSystem): string {
  const station = row.station
  if (!station) return '—'
  const point = isNum(station.wind_direction) ? compassPoint(station.wind_direction) : ''
  return `${formatWind(station.wind_speed, units)} ${point}`.trim()
}

/**
 * The station list's fields. `Estación` carries the weather label under the
 * name; the other three are one value each, formatted exactly as displayed so a
 * filter matches what the reader sees.
 *
 * Defaults fit a 390 px phone with Estación, Temp and Datos; Viento joins from
 * `sm` up (the set the table used to hard-code).
 */
function stationColumns(units: UnitSystem): ColumnSpec<StationRow>[] {
  return [
    {
      id: 'name',
      label: 'Estación',
      width: 156,
      min: 104,
      value: (row) => `${row.name} ${weatherLabel(row)}`,
    },
    {
      id: 'temperature',
      label: 'Temp',
      width: 80,
      align: 'right',
      value: (row) => formatTemperature(row.station?.temperature ?? null, units),
    },
    {
      id: 'wind',
      label: 'Viento',
      width: 110,
      wideOnly: true,
      align: 'right',
      value: (row) => windText(row, units),
    },
    {
      id: 'age',
      label: 'Datos',
      width: 88,
      align: 'right',
      value: (row) =>
        row.station ? formatRelative(row.station.observed_at, 'es-ES', 'short') : '—',
    },
  ]
}

/**
 * Compact station list: four fields, and the user decides which ones are on,
 * in what order and how wide (UI-06). The layout is stored per table in this
 * browser; filters are per visit.
 *
 * The age column is the per-station fact (S10): the network-wide freshness line
 * on Resumen answers "when did anything arrive", this answers "when did *this*
 * station arrive". It is plain text — the ok/neutral dot that used to precede it
 * repeated the number in colour only.
 *
 * Every row opens Estación. The link is the only interactive element in the row
 * and it stretches over the whole row (`after:inset-0`), so a mouse click
 * anywhere and a keyboard Enter on the link do the same thing.
 */
export const StationTable = memo(function StationTable({ rows }: StationTableProps) {
  const { units } = usePreferences()
  const location = useLocation()
  const [sort, setSort] = useState<SortState>({ key: 'name', dir: 'asc' })
  const specs = useMemo(() => stationColumns(units), [units])
  const table = useTableColumns('estaciones', specs)
  const columns = table.visible

  const toggleSort = (key: SortKey) =>
    setSort((current) =>
      current.key === key
        ? { key, dir: current.dir === 'asc' ? 'desc' : 'asc' }
        : { key, dir: key === 'name' ? 'asc' : 'desc' },
    )

  /* Keep any params this surface carries; only `city` changes. */
  const stationLink = (name: string) => {
    const params = new URLSearchParams(location.search)
    params.set('city', name)
    return { pathname: '/stations', search: params.toString() }
  }

  const withObservations = useMemo(() => rows.filter((row) => row.station), [rows])

  if (!rows.length) {
    return (
      <EmptyState
        title="Sin estaciones registradas"
        description="El registro está vacío: la ingesta no tiene ninguna estación que monitorizar."
      />
    )
  }

  const sorted = [...rows].sort((a, b) => {
    if (sort.key === 'temperature') {
      const left = a.station?.temperature
      const right = b.station?.temperature
      /* Stations without an observation sink to the bottom in either direction. */
      if (left === null || left === undefined) return right === null || right === undefined ? 0 : 1
      if (right === null || right === undefined) return -1
      return sort.dir === 'asc' ? left - right : right - left
    }
    const byName = a.name.localeCompare(b.name, 'es', { sensitivity: 'base' })
    return sort.dir === 'asc' ? byName : -byName
  })

  const shown = filterRows(sorted, table.columns, table.filters)

  const sortLabel = (key: SortKey, label: string) => {
    const active = sort.key === key
    return (
      <button
        type="button"
        onClick={() => toggleSort(key)}
        className={cn(
          /* 24 px tall on a phone is the WCAG 2.2 target-size floor; the
             header cell keeps its own 8 px padding, so only the hit area grows. */
          'inline-flex min-h-6 items-center gap-1 rounded-[2px] font-normal hover:text-fg',
          active ? 'text-fg-2' : 'text-fg-3',
        )}
      >
        {label}
        <span aria-hidden className={cn('text-[9px]', !active && 'opacity-0')}>
          {sort.dir === 'asc' ? '↑' : '↓'}
        </span>
      </button>
    )
  }

  const ariaSort = (id: string): 'ascending' | 'descending' | 'none' | undefined => {
    if (id !== 'name' && id !== 'temperature') return undefined
    if (sort.key !== id) return 'none'
    return sort.dir === 'asc' ? 'ascending' : 'descending'
  }

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-2 py-1.5">
        <span className="text-label text-fg-3">
          {table.filtersActive ? `${shown.length} de ${rows.length} estaciones` : null}
        </span>
        <div className="ml-auto flex items-center gap-2">
          {table.filtersActive ? (
            <Button size="sm" variant="ghost" onClick={table.clearFilters}>
              Limpiar filtros
            </Button>
          ) : null}
          <TableColumnsMenu
            columns={table.columns}
            onToggle={table.toggle}
            onMove={table.move}
            onResize={table.resize}
            onReset={table.reset}
          />
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full table-fixed border-collapse text-xs">
          <colgroup>
            {columns.map((column) => (
              <col key={column.id} style={{ width: column.width }} />
            ))}
          </colgroup>
          <thead>
            <tr className="border-b border-line">
              {columns.map((column) => (
                <th
                  key={column.id}
                  aria-sort={ariaSort(column.id)}
                  title={column.hint}
                  className={cn(
                    'label px-2 py-2 font-normal sm:px-3',
                    column.align === 'right' ? 'text-right' : 'text-left',
                  )}
                >
                  {column.id === 'name' || column.id === 'temperature'
                    ? sortLabel(column.id, column.label)
                    : column.label}
                </th>
              ))}
            </tr>
            <TableFilterRow
              columns={columns}
              filters={table.filters}
              onChange={table.setFilter}
            />
          </thead>
          <tbody>
            {shown.map((row) => {
              const station = row.station
              /* Per-station day/night flag; never the viewer's clock. */
              const weather = station ? describeWeather(station.weather_code, station.is_day) : null
              const Icon = weather?.icon

              return (
                <tr
                  key={row.name}
                  /* Row hover (§3): the tint is a `::before` layer that only
                     changes opacity, so no text or column ever moves. Static
                     under reduced motion through the global rule. */
                  className="relative border-b border-line/60 last:border-0 before:pointer-events-none before:absolute before:inset-0 before:bg-accent-soft before:opacity-0 before:transition-opacity before:duration-[var(--motion-fast)] before:ease-[var(--ease-ui)] before:content-[''] hover:before:opacity-100"
                >
                  {columns.map((column) => {
                    switch (column.id) {
                      case 'name':
                        return (
                          <td key={column.id} className="px-2 py-2 sm:px-3">
                            <div className="flex items-center gap-2.5">
                              {Icon ? (
                                <Icon
                                  aria-hidden
                                  className={cn('h-4 w-4 shrink-0', toneClass[weather!.tone])}
                                />
                              ) : (
                                <span
                                  aria-hidden="true"
                                  className="h-4 w-4 shrink-0 rounded-full border border-dashed border-line-strong"
                                />
                              )}
                              <span className="min-w-0">
                                <Link
                                  to={stationLink(row.name)}
                                  className="block truncate font-medium text-fg after:absolute after:inset-0 after:content-['']"
                                >
                                  {row.name}
                                </Link>
                                <span className="block truncate text-[10px] text-fg-3">
                                  {weather?.label ?? 'esperando ingesta'}
                                </span>
                              </span>
                            </div>
                          </td>
                        )
                      case 'temperature':
                        return (
                          <td
                            key={column.id}
                            className="nums truncate px-2 py-2 text-right text-fg sm:px-3"
                          >
                            {formatTemperature(station?.temperature ?? null, units)}
                          </td>
                        )
                      case 'wind':
                        return (
                          <td key={column.id} className="nums px-2 py-2 text-right text-fg-2 sm:px-3">
                            <span className="block truncate">
                              {formatWind(station?.wind_speed ?? null, units)}
                              <span className="ml-1 text-fg-3">
                                {isNum(station?.wind_direction) ? compassPoint(station!.wind_direction) : ''}
                              </span>
                            </span>
                          </td>
                        )
                      case 'age':
                        return (
                          <td key={column.id} className="px-2 py-2 text-right sm:px-3">
                            {station ? (
                              <span className="nums block truncate text-[11px] text-fg-3">
                                {formatRelative(station.observed_at, 'es-ES', 'short')}
                              </span>
                            ) : (
                              <span className="text-[11px] text-fg-3">—</span>
                            )}
                          </td>
                        )
                      default:
                        return <td key={column.id} />
                    }
                  })}
                </tr>
              )
            })}
            {!shown.length ? (
              <tr>
                <td colSpan={columns.length} className="px-3 py-6 text-center">
                  <p className="text-body text-fg-3">Ninguna estación coincide con los filtros.</p>
                  <Button size="sm" className="mt-2" onClick={table.clearFilters}>
                    Limpiar filtros
                  </Button>
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
        {withObservations.length < rows.length ? (
          <p className="border-t border-line px-3 py-2 text-[11px] text-fg-3">
            Las estaciones sin observación aparecen vacías hasta la próxima ingesta del productor.
          </p>
        ) : null}
      </div>
    </>
  )
})
