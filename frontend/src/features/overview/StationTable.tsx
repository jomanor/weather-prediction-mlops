import { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'

import type { CurrentWeather } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { EmptyState } from '@/components/ui/Feedback'
import { cn } from '@/lib/cn'
import { compassPoint, formatRelative, formatTemperature, formatWind, isNum } from '@/lib/format'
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

/**
 * Compact station list: four fields that fit a 360 px phone — station (with its
 * weather icon), temperature, wind and data age.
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
export function StationTable({ rows }: StationTableProps) {
  const { units } = usePreferences()
  const location = useLocation()
  const [sort, setSort] = useState<SortState>({ key: 'name', dir: 'asc' })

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

  const withObservations = rows.filter((row) => row.station)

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

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        <thead>
          <tr className="border-b border-line">
            <th
              aria-sort={
                sort.key === 'name' ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none'
              }
              className="label px-2 py-2 text-left font-normal sm:px-3"
            >
              {sortLabel('name', 'Estación')}
            </th>
            <th
              aria-sort={
                sort.key === 'temperature'
                  ? sort.dir === 'asc'
                    ? 'ascending'
                    : 'descending'
                  : 'none'
              }
              className="label px-2 py-2 text-right font-normal sm:px-3"
            >
              {sortLabel('temperature', 'Temp')}
            </th>
            <th className="label hidden px-2 py-2 text-right font-normal sm:table-cell sm:px-3">Viento</th>
            <th className="label px-2 py-2 text-right font-normal sm:px-3">Datos</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((row) => {
            const station = row.station
            /* Per-station day/night flag; never the viewer's clock. */
            const weather = station
              ? describeWeather(station.weather_code, station.is_day)
              : null
            const Icon = weather?.icon

            return (
              <tr
                key={row.name}
                className="relative border-b border-line/60 transition-colors last:border-0 hover:bg-panel-2"
              >
                <td className="px-2 py-2 sm:px-3">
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
                <td className="nums whitespace-nowrap px-2 py-2 text-right text-fg sm:px-3">
                  {formatTemperature(station?.temperature ?? null, units)}
                </td>
                <td className="nums hidden whitespace-nowrap px-2 py-2 text-right text-fg-2 sm:table-cell sm:px-3">
                  {formatWind(station?.wind_speed ?? null, units)}
                  <span className="ml-1 text-fg-3">
                    {isNum(station?.wind_direction) ? compassPoint(station!.wind_direction as number) : ''}
                  </span>
                </td>
                <td className="whitespace-nowrap px-2 py-2 text-right sm:px-3">
                  {station ? (
                    <span className="nums text-[11px] text-fg-3">
                      {formatRelative(station.observed_at, 'es-ES', 'short')}
                    </span>
                  ) : (
                    <span className="text-[11px] text-fg-3">—</span>
                  )}
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {withObservations.length < rows.length ? (
        <p className="border-t border-line px-3 py-2 text-[11px] text-fg-3">
          Las estaciones sin observación aparecen vacías hasta la próxima ingesta del productor.
        </p>
      ) : null}
    </div>
  )
}
