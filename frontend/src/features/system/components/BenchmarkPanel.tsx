import { Info } from 'lucide-react'
import { useMemo } from 'react'

import { useBenchmarkSummary, useCities } from '@/api/queries'
import type { BenchmarkSummary } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Button } from '@/components/ui/Button'
import { BenchmarkChart } from '@/components/charts/BenchmarkChart'
import { ResidualChart } from '@/components/charts/ResidualChart'
import { EmptyState, ErrorState, LoadingBlock, ChartSkeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { Segmented } from '@/components/ui/Segmented'
import { AemetNotice } from '@/components/benchmark/AemetNotice'
import { MetricsCompare } from '@/components/benchmark/MetricsCompare'
import { useBenchmark } from '@/features/system/queries'
import { useChartWindow } from '@/hooks/useChartSync'
import { useTableColumns } from '@/hooks/useTableColumns'
import { resolveCity, useStationSelection } from '@/hooks/useStationSelection'
import { urlOption, useUrlState, type UrlCodec } from '@/hooks/useUrlState'
import { aemetCoveredCities, aemetCoveredNames } from '@/lib/aemet-coverage'
import { cn } from '@/lib/cn'
import { formatInteger, formatNumber, isNum, PRECISION } from '@/lib/format'
import { filterRows, type ColumnSpec } from '@/lib/table-columns'

const RANGE_HOURS = [24, 48, 72] as const
type BenchmarkRange = (typeof RANGE_HOURS)[number]

const RANGES: ReadonlyArray<{ value: BenchmarkRange; label: string }> = [
  { value: 24, label: '24 h' },
  { value: 48, label: '48 h' },
  { value: 72, label: '72 h' },
]

type SummaryRow = BenchmarkSummary['cities'][number]

/**
 * The national table's fields (UI-06: hide, reorder and resize them). `n` is the
 * model's sample count, as it was before the layout became configurable.
 */
const SUMMARY_COLUMNS: readonly ColumnSpec<SummaryRow>[] = [
  { id: 'city', label: 'Estación', width: 94, min: 72, value: (row) => row.city },
  {
    id: 'gbt',
    label: 'GBT MAE',
    width: 80,
    align: 'right',
    hint: 'Error absoluto medio del modelo GBT, en °C, en la ventana seleccionada',
    value: (row) => formatNumber(row.model.mae, PRECISION.error),
  },
  {
    id: 'aemet',
    label: 'AEMET MAE',
    width: 80,
    align: 'right',
    hint: 'Error absoluto medio de AEMET, en °C, en la ventana seleccionada',
    value: (row) => formatNumber(row.aemet.mae, PRECISION.error),
  },
  {
    id: 'n',
    label: 'Muestras',
    width: 72,
    align: 'right',
    value: (row) => formatInteger(row.model.n),
  },
]

/* Series colours belong to the column, not the cell, so they survive reorder. */
const SUMMARY_HEADER_TONE: Record<string, string> = { gbt: 'text-model', aemet: 'text-aemet' }

/* URL state: `range` is the benchmark window; the city is shared app-wide. */
const BENCHMARK_SCHEMA: { range: UrlCodec<BenchmarkRange> } = {
  range: urlOption(RANGE_HOURS, 24),
}

/**
 * Benchmark tab: observed vs model vs AEMET for one station and window, plus
 * the national MAE table. AEMET only covers Spain, so Sistema offers the
 * covered stations only — a `?city=Pasadena` link falls back to a Spanish one.
 * The AEMET notice stays with the data it explains, for any uncovered station.
 */
export function BenchmarkPanel() {
  const [state, setState] = useUrlState(BENCHMARK_SCHEMA)
  const { selectedCity, selectCity } = useStationSelection()
  const { palette } = usePreferences()
  const { data: cityList } = useCities()
  /* The selector and `resolveCity` share the covered list, so the URL can never
     pin the tab to a station the benchmark cannot compare. */
  const registry = useMemo(() => aemetCoveredCities(cityList ?? []), [cityList])
  const cities = useMemo(() => registry.map((entry) => entry.name), [registry])
  const coveredNames = useMemo(() => aemetCoveredNames(cityList ?? []), [cityList])

  const city = resolveCity(selectedCity, cities, cityList !== undefined)
  const cityEntry = useMemo(
    () => registry.find((entry) => entry.name === city),
    [registry, city],
  )
  const hours = state.range
  const benchmark = useBenchmark(city, hours)
  const summary = useBenchmarkSummary()

  /* Align the benchmark and residual charts on the observed series' time window. */
  const { resetWindow } = useChartWindow(hours, benchmark.data?.series.at(-1)?.timestamp)
  const summaryTable = useTableColumns('benchmark', SUMMARY_COLUMNS)

  const verdict = useMemo(() => {
    const modelMae = benchmark.data?.metrics.model.mae
    const aemetMae = benchmark.data?.metrics.aemet.mae
    if (!isNum(modelMae) || !isNum(aemetMae)) return null
    const difference = Math.abs(modelMae - aemetMae)
    if (difference < 0.05) return 'Ambos modelos tienen un error equivalente en este periodo.'
    return modelMae < aemetMae
      ? `El modelo GBT reduce el MAE en ${formatNumber(
          difference,
          PRECISION.error,
        )} °C frente a AEMET.`
      : `AEMET reduce el MAE en ${formatNumber(
          difference,
          PRECISION.error,
        )} °C frente al modelo GBT.`
  }, [benchmark.data])

  const hasSeries = Boolean(benchmark.data?.series.length)
  /* The summary endpoint still lists every station; Sistema shows Spain only. */
  const summaryRows = useMemo(
    () =>
      (summary.data?.cities ?? []).filter(
        (row) => cityList === undefined || coveredNames.has(row.city),
      ),
    [summary.data, cityList, coveredNames],
  )
  const summaryShown = filterRows(summaryRows, summaryTable.columns, summaryTable.filters)

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2 px-4 sm:px-6">
        <label className="sr-only" htmlFor="benchmark-city">
          Estación
        </label>
        <select
          id="benchmark-city"
          value={city}
          onChange={(event) => selectCity(event.target.value)}
          className="h-11 min-w-28 rounded-control border border-line bg-panel px-3 text-body text-fg focus:border-accent focus:outline-none md:h-9 pointer-coarse:h-11"
        >
          {city && !cities.includes(city) ? <option value={city}>{city}</option> : null}
          {(cities ?? []).map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
        <Segmented
          value={hours}
          onChange={(value) => setState({ range: value })}
          options={RANGES}
          label="Ventana"
        />
      </div>

      {/* The whole view depends on the benchmark call, so a failure is reported once. */}
      {benchmark.isError ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <ErrorState
              title="No se pudo calcular el benchmark"
              description={
                <>
                  {benchmark.error.message}
                  <br />
                  Se necesitan observaciones y predicciones solapadas en las últimas {hours} horas
                  para esta estación.
                </>
              }
            />
          </Panel>
        </div>
      ) : null}

      {benchmark.data && !benchmark.data.aemet.available ? (
        <div className="px-4 sm:px-6">
          <AemetNotice
            available={benchmark.data.aemet.available}
            error={benchmark.data.aemet.error}
            city={cityEntry}
          />
        </div>
      ) : null}

      {!benchmark.isError ? (
        <>
          <div className="grid items-start gap-5 px-4 sm:px-6 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
            <Panel flush>
              <PanelHeader
                title="Temperatura: observado vs modelos"
                subtitle={city ? `Estación ${city} · ventana ${hours} h` : undefined}
              />
              <div className="p-3">
                {benchmark.isLoading ? (
                  <ChartSkeleton height={280} />
                ) : hasSeries ? (
                  <BenchmarkChart
                    points={benchmark.data!.series}
                    palette={palette}
                    onReset={resetWindow}
                  />
                ) : (
                  <EmptyState
                    title="Sin datos comparables"
                    description="No hay observaciones y predicciones solapadas en esta ventana temporal."
                  />
                )}
              </div>
            </Panel>

            <Panel flush>
              <PanelHeader
                title="Métricas de error"
                subtitle={verdict ? undefined : 'Sin muestras suficientes en esta ventana'}
              />
              {benchmark.isLoading ? (
                <LoadingBlock />
              ) : benchmark.data ? (
                <>
                  <MetricsCompare
                    model={benchmark.data.metrics.model}
                    aemet={benchmark.data.metrics.aemet}
                  />
                  <AemetNotice
                    variant="inline"
                    available={benchmark.data.aemet.available}
                    error={benchmark.data.aemet.error}
                    city={cityEntry}
                  />
                  {verdict ? (
                    <p className="flex items-start gap-2 border-t border-line px-4 py-3 text-caption leading-relaxed text-fg-2">
                      <Info className="mt-0.5 h-3 w-3 shrink-0 text-accent" />
                      {verdict}
                    </p>
                  ) : null}
                </>
              ) : (
                <EmptyState title="Sin métricas" />
              )}
            </Panel>
          </div>

          <div className="px-4 sm:px-6">
            <Panel flush>
              <PanelHeader
                title="Residuo del modelo"
                subtitle="Predicción − observado, por hora. Rojo: el modelo se pasa; azul: se queda corto."
              />
              <div className="p-3">
                {benchmark.isLoading ? (
                  <ChartSkeleton height={160} />
                ) : hasSeries ? (
                  <ResidualChart points={benchmark.data!.series} palette={palette} />
                ) : (
                  <EmptyState title="Sin residuos que mostrar" />
                )}
              </div>
            </Panel>
          </div>
        </>
      ) : null}

      <div className="px-4 sm:px-6">
        <Panel flush>
          <PanelHeader
            title="Comparativa nacional"
            subtitle="MAE por estación en la ventana seleccionada"
            actions={
              summary.data ? (
                <div className="flex flex-wrap items-center gap-2">
                  {summaryTable.filtersActive ? (
                    <Button size="sm" variant="ghost" onClick={summaryTable.clearFilters}>
                      Limpiar filtros
                    </Button>
                  ) : null}
                  <TableColumnsMenu
                    columns={summaryTable.columns}
                    onToggle={summaryTable.toggle}
                    onMove={summaryTable.move}
                    onResize={summaryTable.resize}
                    onReset={summaryTable.reset}
                  />
                </div>
              ) : null
            }
          />
          {summary.isLoading ? (
            <LoadingBlock />
          ) : summary.isError ? (
            <ErrorState title="Resumen no disponible" description={summary.error.message} />
          ) : !summaryRows.length ? (
            <EmptyState
              title="Sin datos de benchmark"
              description="Ninguna estación tiene todavía observaciones y predicciones solapadas."
            />
          ) : (
            <div role="region" aria-label="Comparativa nacional MAE" tabIndex={0} className="max-w-3xl overflow-x-auto">
              {/* `aria-selected` is only announced on a row inside a grid (on a
                  bare table row screen readers drop it). The rows stay exactly
                  what they were: tabbable, Enter/Space selects the station. */}
              <table
                role="grid"
                aria-label="MAE por estación"
                className="w-full table-fixed border-collapse text-body"
              >
                <colgroup>
                  {summaryTable.visible.map((column) => (
                    <col key={column.id} style={{ width: column.width }} />
                  ))}
                </colgroup>
                <thead>
                  <tr className="border-b border-line">
                    {summaryTable.visible.map((column) => (
                      <th
                        key={column.id}
                        title={column.hint}
                        className={cn(
                          'label px-3 py-2 font-normal sm:px-4',
                          column.align === 'right' ? 'text-right' : 'text-left',
                          SUMMARY_HEADER_TONE[column.id],
                        )}
                      >
                        {column.label}
                      </th>
                    ))}
                  </tr>
                  <TableFilterRow
                    columns={summaryTable.visible}
                    filters={summaryTable.filters}
                    onChange={summaryTable.setFilter}
                  />
                </thead>
                <tbody>
                  {summaryShown.map((row) => {
                    const modelBetter =
                      isNum(row.model.mae) && isNum(row.aemet.mae) && row.model.mae < row.aemet.mae
                    const selected = row.city === city
                    return (
                      <tr
                        key={row.city}
                        role="row"
                        tabIndex={0}
                        aria-selected={selected}
                        data-selected={selected}
                        onClick={() => selectCity(row.city)}
                        onKeyDown={(event) => {
                          if (event.key !== 'Enter' && event.key !== ' ') return
                          event.preventDefault()
                          selectCity(row.city)
                        }}
                        className={cn(
                          'relative cursor-pointer border-b border-line/60 transition-colors last:border-0 hover:bg-panel-2',
                          selected && 'bg-panel-2',
                        )}
                      >
                        {summaryTable.visible.map((column) => {
                          switch (column.id) {
                            case 'city':
                              return (
                                <td
                                  key={column.id}
                                  className="truncate px-3 py-2 font-medium text-fg sm:px-4"
                                >
                                  {selected ? (
                                    <span
                                      aria-hidden
                                      className="absolute inset-y-0 left-0 w-0.5 bg-accent"
                                    />
                                  ) : null}
                                  {row.city}
                                </td>
                              )
                            case 'gbt':
                              return (
                                <td
                                  key={column.id}
                                  className={cn(
                                    'nums px-3 py-2 text-right sm:px-4',
                                    modelBetter ? 'font-semibold text-fg' : 'text-fg-2',
                                  )}
                                >
                                  {formatNumber(row.model.mae, PRECISION.error)}
                                </td>
                              )
                            case 'aemet':
                              return (
                                <td
                                  key={column.id}
                                  className={cn(
                                    'nums px-3 py-2 text-right sm:px-4',
                                    !modelBetter && isNum(row.aemet.mae)
                                      ? 'font-semibold text-fg'
                                      : 'text-fg-2',
                                  )}
                                >
                                  {formatNumber(row.aemet.mae, PRECISION.error)}
                                </td>
                              )
                            case 'n':
                              return (
                                <td
                                  key={column.id}
                                  className="nums px-3 py-2 text-right text-fg-3 sm:px-4"
                                >
                                  {formatInteger(row.model.n)}
                                </td>
                              )
                            default:
                              return <td key={column.id} />
                          }
                        })}
                      </tr>
                    )
                  })}
                  {!summaryShown.length ? (
                    <tr>
                      <td colSpan={summaryTable.visible.length} className="px-4 py-6 text-center">
                        <p className="text-body text-fg-3">
                          Ninguna estación coincide con los filtros.
                        </p>
                        <Button size="sm" className="mt-2" onClick={summaryTable.clearFilters}>
                          Limpiar filtros
                        </Button>
                      </td>
                    </tr>
                  ) : null}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  )
}
