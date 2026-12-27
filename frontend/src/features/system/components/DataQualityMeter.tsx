import { Activity, AlertTriangle, CheckCircle2, XCircle } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { Link, useInRouterContext } from 'react-router-dom'

import { useCities, useWeatherQuality } from '@/api/queries'
import type { CityQuality } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { EmptyState, ErrorState, Skeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { Segmented } from '@/components/ui/Segmented'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { useTableColumns } from '@/hooks/useTableColumns'
import { aemetCoveredNames } from '@/lib/aemet-coverage'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatAgeHours,
  formatDateTime,
  formatInteger,
  formatNumber,
  formatPercent,
  formatRelative,
  isNum,
  PRECISION,
} from '@/lib/format'
import { filterRows, type ColumnSpec } from '@/lib/table-columns'

type QualityFilter = 'all' | 'flagged'

const STATUS: Record<
  CityQuality['status'],
  { tone: 'ok' | 'warn' | 'bad'; bar: string; label: string; icon: LucideIcon }
> = {
  ok: { tone: 'ok', bar: 'bg-ok', label: 'Correcto', icon: CheckCircle2 },
  warn: { tone: 'warn', bar: 'bg-warn', label: 'Aviso', icon: AlertTriangle },
  bad: { tone: 'bad', bar: 'bg-bad', label: 'Crítico', icon: XCircle },
}

const SEVERITY: Record<CityQuality['status'], number> = { bad: 0, warn: 1, ok: 2 }

/** Draggable & resizable column spec matching `table-catalog.ts` id `'calidad'`. */
export const QUALITY_COLUMNS: readonly ColumnSpec<CityQuality>[] = [
  {
    id: 'status',
    label: 'Estado',
    width: 96,
    min: 78,
    value: (city) => STATUS[city.status].label,
  },
  {
    id: 'city',
    label: 'Estación',
    width: 132,
    min: 88,
    value: (city) => city.city,
  },
  {
    id: 'completeness',
    label: 'Datos completos',
    width: 132,
    min: 98,
    align: 'right',
    hint: 'Horas recibidas sobre esperadas (7 d)',
    value: (city) => formatPercent(city.completeness * 100, PRECISION.probability),
  },
  {
    id: 'null_rate',
    label: 'Vacíos',
    width: 76,
    min: 64,
    wideOnly: true,
    align: 'right',
    hint: 'Campos vacíos en observaciones',
    value: (city) =>
      isNum(city.null_rate) ? formatPercent(city.null_rate * 100, PRECISION.probability) : EMPTY,
  },
  {
    id: 'max_gap',
    label: 'Hueco máx.',
    width: 86,
    min: 70,
    wideOnly: true,
    align: 'right',
    hint: 'Mayor tramo sin lecturas (7 d)',
    value: (city) =>
      isNum(city.max_gap_hours)
        ? `${formatNumber(city.max_gap_hours, PRECISION.temperature)} h`
        : EMPTY,
  },
  {
    id: 'freshness',
    label: 'Último dato',
    width: 104,
    min: 80,
    align: 'right',
    hint: 'Antigüedad de la última lectura',
    value: (city) => formatAgeHours(city.last_observed_at),
  },
]

/**
 * 14-station Data Quality matrix with draggable/resizable columns, plain-Spanish
 * labels ("Datos completos" and "Último dato"), and clickable station drill-down.
 */
export function DataQualityMeter({ className }: { className?: string }) {
  const quality = useWeatherQuality(7)
  const { data: cityList } = useCities()
  const inRouter = useInRouterContext()
  const [filter, setFilter] = useState<QualityFilter>('all')
  const tableRef = useRef<HTMLTableElement | null>(null)
  const table = useTableColumns('calidad', QUALITY_COLUMNS)
  const data = quality.data

  /* `null` while the registry loads: filter once it is known, never hide all. */
  const covered = useMemo(() => (cityList ? aemetCoveredNames(cityList) : null), [cityList])
  const cities = useMemo(
    () =>
      (data?.cities ?? [])
        .filter((city) => !covered || covered.has(city.city))
        .sort(
          (a, b) =>
            SEVERITY[a.status] - SEVERITY[b.status] ||
            a.completeness - b.completeness ||
            a.city.localeCompare(b.city),
        ),
    [data, covered],
  )
  const worst = cities[0] ?? null
  const totalExpected = cities.reduce((sum, city) => sum + city.expected_hours, 0)
  const totalObserved = cities.reduce((sum, city) => sum + city.observed_hours, 0)
  const nationalCoverage = totalExpected > 0 ? totalObserved / totalExpected : null
  const flagged = cities.filter((city) => city.status !== 'ok').length
  const statusFiltered = useMemo(
    () => (filter === 'flagged' ? cities.filter((city) => city.status !== 'ok') : cities),
    [cities, filter],
  )
  const visibleCities = useMemo(
    () => filterRows(statusFiltered, table.columns, table.filters),
    [statusFiltered, table.columns, table.filters],
  )
  const WorstIcon = worst ? STATUS[worst.status].icon : null

  const filterOptions = useMemo(
    () => [
      { value: 'all' as const, label: `Todas (${cities.length})` },
      { value: 'flagged' as const, label: `Con aviso (${flagged})` },
    ],
    [cities.length, flagged],
  )

  return (
    <Panel flush className={className}>
      <PanelHeader
        compact
        title="Calidad de datos"
        subtitle="Últimos 7 días por estación"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            {data?.generated_at ? (
              <span className="nums text-caption text-fg-3">
                Actualización {formatRelative(data.generated_at, 'es-ES', 'short')}
              </span>
            ) : null}
            {table.filtersActive ? (
              <Button size="sm" variant="ghost" onClick={table.clearFilters}>
                Limpiar filtros
              </Button>
            ) : null}
            {cities.length > 0 ? (
              <TableColumnsMenu
                columns={table.columns}
                onToggle={table.toggle}
                onMove={table.move}
                onResize={table.resize}
                onReset={table.reset}
              />
            ) : null}
            {worst && WorstIcon ? (
              <Badge dense tone={STATUS[worst.status].tone}>
                <WorstIcon aria-hidden="true" className="h-3 w-3" />
                {STATUS[worst.status].label}
              </Badge>
            ) : null}
          </div>
        }
      />

      {quality.isLoading ? (
        <div className="space-y-2 p-3.5">
          {[0, 1, 2, 3].map((row) => (
            <Skeleton key={row} className="h-6 w-full" />
          ))}
        </div>
      ) : quality.isError ? (
        <ErrorState
          title="No se pudo consultar la calidad"
          description={quality.error.message}
          action={<Button onClick={() => quality.refetch()}>Reintentar</Button>}
        />
      ) : cities.length === 0 ? (
        <EmptyState
          icon={Activity}
          title="Sin datos de calidad"
          description="El servicio no devolvió estaciones en la ventana solicitada."
        />
      ) : (
        <>
          <div className="grid grid-cols-1 divide-y divide-line border-b border-line sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Datos completos (red)"
                value={formatPercent(
                  isNum(nationalCoverage) ? nationalCoverage * 100 : null,
                  PRECISION.probability,
                )}
                hint={`${formatInteger(totalObserved)} de ${formatInteger(totalExpected)} h observadas`}
              />
            </div>
            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Estaciones"
                value={formatInteger(cities.length)}
                hint="estaciones con cobertura AEMET"
              />
            </div>
            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Con aviso"
                value={formatInteger(flagged)}
                hint={flagged > 0 ? 'datos faltantes o sin actualización' : 'todas al día'}
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel-2/40 px-3.5 py-2">
            <Segmented
              value={filter}
              onChange={setFilter}
              options={filterOptions}
              label="Filtrar estaciones por estado"
            />
            <span className="nums text-caption text-fg-3">
              {visibleCities.length === cities.length
                ? `${cities.length} estaciones`
                : `${visibleCities.length} de ${cities.length} estaciones`}
            </span>
          </div>

          {statusFiltered.length === 0 ? (
            <div className="flex items-center gap-2 px-4 py-4 text-label text-fg-2">
              <CheckCircle2 aria-hidden="true" className="h-4 w-4 shrink-0 text-ok" />
              <span>Ninguna estación tiene aviso activo.</span>
            </div>
          ) : (
            <div
              role="region"
              aria-label="Calidad por estación"
              tabIndex={0}
              className="max-sm:overflow-x-auto overscroll-contain"
            >
              <table
                ref={tableRef}
                className="w-full table-fixed border-collapse text-label"
              >
                <DraggableColGroup columns={table.visible} mode="percent" />
                <thead>
                  <DraggableTableHeader table={table} tableRef={tableRef} />
                  <TableFilterRow
                    columns={table.visible}
                    filters={table.filters}
                    onChange={table.setFilter}
                  />
                </thead>
                <tbody>
                  {visibleCities.map((city) => {
                    const status = STATUS[city.status]
                    const Icon = status.icon
                    const pct = clamp(city.completeness * 100, 0, 100)
                    return (
                      <tr
                        key={city.city}
                        className="row-hover border-b border-line/60 last:border-0"
                      >
                        {table.visible.map((column) => {
                          switch (column.id) {
                            case 'status':
                              return (
                                <td key={column.id} className="px-2 py-1.5">
                                  <Badge dense tone={status.tone}>
                                    <Icon aria-hidden="true" className="h-2.5 w-2.5" />
                                    {status.label}
                                  </Badge>
                                </td>
                              )
                            case 'city':
                              return (
                                <td
                                  key={column.id}
                                  title={city.city}
                                  className="truncate px-2 py-1.5 font-medium text-fg"
                                >
                                  {inRouter ? (
                                    <Link
                                      to={`/estaciones?city=${encodeURIComponent(city.city)}`}
                                      className="hover:text-accent hover:underline focus-visible:outline-2 focus-visible:outline-accent"
                                    >
                                      {city.city}
                                    </Link>
                                  ) : (
                                    city.city
                                  )}
                                </td>
                              )
                            case 'completeness':
                              return (
                                <td key={column.id} className="nums px-2 py-1.5 text-right text-fg-2">
                                  <div className="inline-flex max-w-full items-center justify-end gap-1.5">
                                    <span
                                      aria-hidden="true"
                                      className="hidden h-1.5 w-10 shrink-0 overflow-hidden rounded-chip bg-panel-2 md:inline-block"
                                    >
                                      <span
                                        className={cn('block h-full rounded-chip', status.bar)}
                                        style={{ width: `${pct}%` }}
                                      />
                                    </span>
                                    <span className="min-w-[2.75rem] truncate text-right">
                                      {formatPercent(city.completeness * 100, PRECISION.probability)}
                                    </span>
                                  </div>
                                </td>
                              )
                            case 'null_rate':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-2"
                                >
                                  {isNum(city.null_rate)
                                    ? formatPercent(city.null_rate * 100, PRECISION.probability)
                                    : EMPTY}
                                </td>
                              )
                            case 'max_gap':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-2"
                                >
                                  {isNum(city.max_gap_hours)
                                    ? `${formatNumber(city.max_gap_hours, PRECISION.temperature)} h`
                                    : EMPTY}
                                </td>
                              )
                            case 'freshness':
                              return (
                                <td
                                  key={column.id}
                                  className="nums truncate px-2 py-1.5 text-right text-fg-3"
                                  title={
                                    city.last_observed_at
                                      ? formatDateTime(city.last_observed_at)
                                      : undefined
                                  }
                                >
                                  {formatAgeHours(city.last_observed_at)}
                                </td>
                              )
                            default:
                              return <td key={column.id} />
                          }
                        })}
                      </tr>
                    )
                  })}
                  {visibleCities.length === 0 ? (
                    <tr>
                      <td colSpan={table.visible.length} className="px-4 py-5 text-center">
                        <p className="text-label text-fg-3">
                          Ninguna estación coincide con el filtro escrito.
                        </p>
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </Panel>
  )
}
