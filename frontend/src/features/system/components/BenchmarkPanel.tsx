import { Info } from 'lucide-react'
import { useMemo, useRef } from 'react'

import { useCities } from '@/api/queries'
import { usePreferences } from '@/app/preferences'
import { AemetNotice } from '@/components/benchmark/AemetNotice'
import { MetricsCompare } from '@/components/benchmark/MetricsCompare'
import { BenchmarkChart } from '@/components/charts/BenchmarkChart'
import { ResidualChart } from '@/components/charts/ResidualChart'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { ChartSkeleton, EmptyState, ErrorState, LoadingBlock } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { Segmented } from '@/components/ui/Segmented'
import { TableColumnsMenu, TableFilterRow } from '@/components/ui/TableControls'
import { shortAlgorithm } from '@/features/system/components/ChampionMatrix'
import { RainBenchmarkSection } from '@/features/system/components/RainBenchmarkSection'
import { SectionCustomizer } from '@/features/system/components/SectionCustomizer'
import { ML_GLOSSARY, targetOf } from '@/features/system/lib/model-utils'
import { useSectionPrefs, type SectionDefinition } from '@/features/system/lib/view-prefs'
import {
  BENCHMARK_HORIZONS,
  useBenchmark,
  useBenchmarkSummaryByHorizon,
  useModels,
  useModelsVerification,
  type BenchmarkHorizon,
  type HorizonBenchmarkCity,
} from '@/features/system/queries'
import { useChartWindow } from '@/hooks/useChartSync'
import { resolveCity, useStationSelection } from '@/hooks/useStationSelection'
import { useTableColumns } from '@/hooks/useTableColumns'
import { urlOption, useUrlState, type UrlCodec } from '@/hooks/useUrlState'
import { aemetCoveredCities, aemetCoveredNames } from '@/lib/aemet-coverage'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatInteger,
  formatNumber,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'
import { filterRows, type ColumnSpec } from '@/lib/table-columns'

const RANGE_HOURS = [24, 48, 72] as const
type BenchmarkRange = (typeof RANGE_HOURS)[number]

const BENCHMARK_MODES = ['temperature', 'rain', 'both'] as const
type BenchmarkMode = (typeof BENCHMARK_MODES)[number]

const MODE_OPTIONS: ReadonlyArray<{ value: BenchmarkMode; label: string }> = [
  { value: 'temperature', label: 'Temperatura (vs AEMET)' },
  { value: 'rain', label: 'Lluvia (probabilidad)' },
  { value: 'both', label: 'Ambos' },
]

const RANGES: ReadonlyArray<{ value: BenchmarkRange; label: string }> = [
  { value: 24, label: '24 h' },
  { value: 48, label: '48 h' },
  { value: 72, label: '72 h' },
]

const HORIZON_OPTIONS: ReadonlyArray<{ value: BenchmarkHorizon; label: string }> =
  BENCHMARK_HORIZONS.map((hours) => ({ value: hours, label: `+${hours} h` }))

type BenchmarkSectionId = 'graficas' | 'residuos' | 'nacional'

const BENCHMARK_SECTIONS: readonly SectionDefinition<BenchmarkSectionId>[] = [
  { id: 'graficas', label: 'Gráficas y métricas', defaultVisible: true },
  { id: 'residuos', label: 'Residuos / línea temporal', defaultVisible: true },
  { id: 'nacional', label: 'Tabla por estación', defaultVisible: true },
]

type SummaryRow = HorizonBenchmarkCity

/**
 * National table fields. The `gbt` column id is kept strictly for backward
 * compatibility with saved `meteoml.table.benchmark.v1` column layouts.
 */
const SUMMARY_COLUMNS: readonly ColumnSpec<SummaryRow>[] = [
  { id: 'city', label: 'Estación', width: 132, min: 92, value: (row) => row.city },
  {
    id: 'gbt',
    label: 'Modelo MAE',
    width: 108,
    min: 84,
    align: 'right',
    hint: `MAE del modelo (${ML_GLOSSARY.mae}), en °C`,
    value: (row) => formatNumber(row.model.mae, PRECISION.error),
  },
  {
    id: 'aemet',
    label: 'AEMET MAE',
    width: 108,
    min: 84,
    align: 'right',
    hint: `MAE de AEMET (${ML_GLOSSARY.mae}), en °C`,
    value: (row) => formatNumber(row.aemet.mae, PRECISION.error),
  },
  {
    id: 'delta',
    label: 'Diferencia',
    width: 142,
    min: 108,
    align: 'right',
    hint: 'Modelo MAE menos AEMET MAE: negativo significa que el modelo supera a AEMET',
    value: (row) =>
      isNum(row.model.mae) && isNum(row.aemet.mae)
        ? formatSigned(row.model.mae - row.aemet.mae, PRECISION.error)
        : EMPTY,
  },
  {
    id: 'n',
    label: 'Muestras',
    width: 84,
    min: 68,
    align: 'right',
    value: (row) => formatInteger(row.model.n),
  },
]

const SUMMARY_HEADER_TONE: Record<string, string> = { gbt: 'text-model', aemet: 'text-aemet' }

const BENCHMARK_SCHEMA: {
  range: UrlCodec<BenchmarkRange>
  horizon: UrlCodec<BenchmarkHorizon>
  mode: UrlCodec<BenchmarkMode>
} = {
  range: urlOption(RANGE_HOURS, 24),
  horizon: urlOption(BENCHMARK_HORIZONS, 1),
  mode: urlOption(BENCHMARK_MODES, 'temperature'),
}

export function BenchmarkPanel() {
  const [state, setState] = useUrlState(BENCHMARK_SCHEMA)
  const { selectedCity, selectCity } = useStationSelection()
  const { palette } = usePreferences()
  const { data: cityList } = useCities()
  const modelsQuery = useModels()
  const sections = useSectionPrefs('benchmark', BENCHMARK_SECTIONS)
  const summaryTableRef = useRef<HTMLTableElement | null>(null)

  const registry = useMemo(() => aemetCoveredCities(cityList ?? []), [cityList])
  const cities = useMemo(() => registry.map((entry) => entry.name), [registry])
  const coveredNames = useMemo(() => aemetCoveredNames(cityList ?? []), [cityList])

  const city = resolveCity(selectedCity, cities, cityList !== undefined)
  const cityEntry = useMemo(
    () => registry.find((entry) => entry.name === city),
    [registry, city],
  )
  const hours = state.range
  const horizon = state.horizon
  const mode = state.mode
  const showTemp = mode === 'temperature' || mode === 'both'
  const showRain = mode === 'rain' || mode === 'both'

  const benchmark = useBenchmark(city, hours, horizon)
  const summary = useBenchmarkSummaryByHorizon(horizon)
  const verification = useModelsVerification(30, { enabled: showRain })

  /* Resolve the real active temperature champion algorithm for this horizon. */
  const championAlgorithm = useMemo(() => {
    const models = modelsQuery?.data?.models ?? []
    const match = models.find(
      (model) =>
        model.stage === 'production' &&
        targetOf(model) === 'temperature' &&
        model.horizon_hours === horizon,
    )
    return match ? shortAlgorithm(match.name, match.model_type) : null
  }, [modelsQuery?.data?.models, horizon])

  const modelLabel = championAlgorithm ? `Modelo (${championAlgorithm})` : 'Modelo ML'

  const { resetWindow } = useChartWindow(hours, benchmark.data?.series.at(-1)?.timestamp)
  const summaryTable = useTableColumns('benchmark', SUMMARY_COLUMNS)

  const verdict = useMemo(() => {
    const modelMae = benchmark.data?.metrics.model.mae
    const aemetMae = benchmark.data?.metrics.aemet.mae
    if (!isNum(modelMae) || !isNum(aemetMae)) return null
    const difference = Math.abs(modelMae - aemetMae)
    if (difference < 0.05) return 'Ambos modelos tienen un error equivalente en este periodo.'
    const subject = championAlgorithm ? `El modelo ${championAlgorithm}` : 'El modelo ML'
    return modelMae < aemetMae
      ? `${subject} reduce el MAE en ${formatNumber(
          difference,
          PRECISION.error,
        )} °C frente a AEMET.`
      : `AEMET reduce el MAE en ${formatNumber(
          difference,
          PRECISION.error,
        )} °C frente a ${championAlgorithm ? championAlgorithm : 'el modelo ML'}.`
  }, [benchmark.data, championAlgorithm])

  const hasSeries = Boolean(benchmark.data?.series.length)
  const summaryRows = useMemo(
    () =>
      (summary.data?.cities ?? []).filter(
        (row) => cityList === undefined || coveredNames.has(row.city),
      ),
    [summary.data, cityList, coveredNames],
  )
  const summaryShown = filterRows(summaryRows, summaryTable.columns, summaryTable.filters)

  const maxAbsDelta = useMemo(() => {
    let max = 0.25
    for (const row of summaryRows) {
      if (isNum(row.model.mae) && isNum(row.aemet.mae)) {
        max = Math.max(max, Math.abs(row.model.mae - row.aemet.mae))
      }
    }
    return max
  }, [summaryRows])

  const nationalStats = useMemo(() => {
    const comparable = summaryRows.filter(
      (row) => isNum(row.model.mae) && isNum(row.aemet.mae),
    )
    if (comparable.length === 0) return null
    const wins = comparable.filter(
      (row) => (row.model.mae as number) < (row.aemet.mae as number),
    ).length
    const meanModel =
      comparable.reduce((sum, row) => sum + (row.model.mae as number), 0) / comparable.length
    const meanAemet =
      comparable.reduce((sum, row) => sum + (row.aemet.mae as number), 0) / comparable.length
    return {
      wins,
      comparable: comparable.length,
      meanModel,
      meanAemet,
      meanDiff: meanModel - meanAemet,
    }
  }, [summaryRows])

  return (
    <div className="space-y-4">
      <div className="space-y-3 px-4 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Segmented
            value={mode}
            onChange={(value) => setState({ mode: value })}
            options={MODE_OPTIONS}
            label="Modo de benchmark"
          />

          <SectionCustomizer
            sections={BENCHMARK_SECTIONS}
            visibility={sections.visibility}
            onToggle={sections.toggle}
            onReset={sections.reset}
            isCustomized={sections.isCustomized}
          />
        </div>

        <div className="flex flex-wrap items-end gap-x-4 gap-y-2.5">
          <div className="min-w-0">
            <label className="label mb-1 block" htmlFor="benchmark-city">
              Estación
            </label>
            <select
              id="benchmark-city"
              value={city}
              onChange={(event) => selectCity(event.target.value)}
              className="h-11 min-w-32 max-w-full rounded-control border border-line bg-panel px-2.5 text-label text-fg focus:border-accent focus:outline-none md:h-9 pointer-coarse:h-11"
            >
              {city && !cities.includes(city) ? <option value={city}>{city}</option> : null}
              {cities.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-0">
            <span className="label mb-1 block">Horizonte</span>
            <Segmented
              value={horizon}
              onChange={(value) => setState({ horizon: value })}
              options={HORIZON_OPTIONS}
              label="Horizonte"
              className="flex-wrap"
            />
          </div>

          <div className="min-w-0">
            <span className="label mb-1 block">Ventana</span>
            <Segmented
              value={hours}
              onChange={(value) => setState({ range: value })}
              options={RANGES}
              label="Ventana"
            />
          </div>

          {showTemp && championAlgorithm ? (
            <div className="mb-1 sm:ml-auto">
              <Badge dense tone="model">
                Campeón +{horizon} h: {championAlgorithm}
              </Badge>
            </div>
          ) : null}
        </div>
      </div>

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
                  para esta estación y el horizonte +{horizon} h.
                </>
              }
              action={<Button onClick={() => benchmark.refetch()}>Reintentar</Button>}
            />
          </Panel>
        </div>
      ) : null}

      {/* Temperature vs AEMET Benchmark */}
      {showTemp ? (
        <>
          {benchmark.data && !benchmark.data.aemet.available ? (
            <div className="px-4 sm:px-6">
              <AemetNotice
                available={benchmark.data.aemet.available}
                error={benchmark.data.aemet.error}
                city={cityEntry}
              />
            </div>
          ) : null}

          {!benchmark.isError && sections.isVisible('graficas') ? (
            <div className="grid items-start gap-4 px-4 sm:px-6 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
              <Panel flush>
                <PanelHeader
                  compact
                  title="Temperatura: observado frente a modelos"
                  subtitle={city ? `${city} · ${hours} h · +${horizon} h` : undefined}
                />
                <div className="p-3">
                  {benchmark.isLoading ? (
                    <ChartSkeleton height={260} />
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
                  compact
                  title="Métricas de error"
                  subtitle={!verdict ? 'Sin muestras suficientes' : undefined}
                />
                {benchmark.isLoading ? (
                  <LoadingBlock />
                ) : benchmark.data ? (
                  <>
                    <MetricsCompare
                      model={benchmark.data.metrics.model}
                      aemet={benchmark.data.metrics.aemet}
                      modelLabel={modelLabel}
                    />
                    <AemetNotice
                      variant="inline"
                      available={benchmark.data.aemet.available}
                      error={benchmark.data.aemet.error}
                      city={cityEntry}
                    />
                    {verdict ? (
                      <p className="flex items-start gap-2 border-t border-line px-3.5 py-2.5 text-caption leading-relaxed text-fg-2">
                        <Info aria-hidden="true" className="mt-0.5 h-3 w-3 shrink-0 text-accent" />
                        {verdict}
                      </p>
                    ) : null}
                  </>
                ) : (
                  <EmptyState title="Sin métricas" />
                )}
              </Panel>
            </div>
          ) : null}

          {!benchmark.isError && sections.isVisible('residuos') ? (
            <div className="px-4 sm:px-6">
              <Panel flush>
                <PanelHeader
                  compact
                  title="Residuo del modelo"
                  subtitle="Predicción − observado, por hora. Barras cálidas por encima de cero."
                />
                <div className="p-3">
                  {benchmark.isLoading ? (
                    <ChartSkeleton height={150} />
                  ) : hasSeries ? (
                    <ResidualChart points={benchmark.data!.series} palette={palette} />
                  ) : (
                    <EmptyState title="Sin residuos que mostrar" />
                  )}
                </div>
              </Panel>
            </div>
          ) : null}

          {sections.isVisible('nacional') ? (
            <div className="px-4 sm:px-6">
              <Panel flush>
                <PanelHeader
                  compact
                  title="Comparativa nacional"
                  subtitle={`MAE por estación (+${horizon} h)`}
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
                  <ErrorState
                    title="Resumen no disponible"
                    description={summary.error.message}
                    action={<Button onClick={() => summary.refetch()}>Reintentar</Button>}
                  />
                ) : !summaryRows.length ? (
                  <EmptyState
                    title="Sin datos de benchmark"
                    description="Ninguna estación tiene todavía observaciones y predicciones solapadas."
                  />
                ) : (
                  <>
                    {nationalStats ? (
                      <div className="grid grid-cols-1 divide-y divide-line border-b border-line sm:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-y-0">
                        <div className="px-3.5 py-2.5">
                          <Readout
                            compact
                            label="Modelo supera a AEMET"
                            value={`${formatInteger(nationalStats.wins)} / ${formatInteger(nationalStats.comparable)}`}
                          />
                        </div>
                        <div className="px-3.5 py-2.5">
                          <Readout
                            compact
                            label={`MAE medio ${championAlgorithm ?? 'modelo'}`}
                            value={formatNumber(nationalStats.meanModel, PRECISION.error)}
                            unit="°C"
                          />
                        </div>
                        <div className="px-3.5 py-2.5">
                          <Readout
                            compact
                            label="MAE medio AEMET"
                            value={formatNumber(nationalStats.meanAemet, PRECISION.error)}
                            unit="°C"
                          />
                        </div>
                        <div className="px-3.5 py-2.5">
                          <Readout
                            compact
                            label="Diferencia media"
                            value={
                              <span
                                className={cn(
                                  nationalStats.meanDiff < -0.01
                                    ? 'text-ok'
                                    : nationalStats.meanDiff > 0.01
                                      ? 'text-warn'
                                      : 'text-fg',
                                )}
                              >
                                {formatSigned(nationalStats.meanDiff, PRECISION.error)}
                              </span>
                            }
                            unit="°C"
                            hint="Modelo − AEMET"
                          />
                        </div>
                      </div>
                    ) : null}

                    <div
                      role="region"
                      aria-label="Comparativa nacional MAE"
                      tabIndex={0}
                      className="max-sm:overflow-x-auto overscroll-contain"
                    >
                      <table
                        ref={summaryTableRef}
                        role="grid"
                        aria-label="MAE por estación"
                        className="w-full table-fixed border-collapse text-label"
                      >
                        <DraggableColGroup columns={summaryTable.visible} mode="percent" />
                        <thead>
                          <DraggableTableHeader
                            table={summaryTable}
                            tableRef={summaryTableRef}
                            cellClassName={(column) => SUMMARY_HEADER_TONE[column.id] ?? ''}
                          />
                          <TableFilterRow
                            columns={summaryTable.visible}
                            filters={summaryTable.filters}
                            onChange={summaryTable.setFilter}
                          />
                        </thead>
                        <tbody>
                          {summaryShown.map((row) => {
                            const comparable = isNum(row.model.mae) && isNum(row.aemet.mae)
                            const modelBetter =
                              comparable && (row.model.mae as number) < (row.aemet.mae as number)
                            const delta = comparable
                              ? (row.model.mae as number) - (row.aemet.mae as number)
                              : null
                            const selected = row.city === city
                            const barWidth = isNum(delta)
                              ? clamp((Math.abs(delta) / maxAbsDelta) * 50, 3, 50)
                              : 0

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
                                  'row-hover cursor-pointer border-b border-line/60 last:border-0',
                                  selected && 'bg-panel-2',
                                )}
                              >
                                {summaryTable.visible.map((column) => {
                                  switch (column.id) {
                                    case 'city':
                                      return (
                                        <td
                                          key={column.id}
                                          title={row.city}
                                          className="relative truncate px-2 py-1.5 font-medium text-fg sm:px-3"
                                        >
                                          {selected ? (
                                            <span
                                              aria-hidden="true"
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
                                            'nums truncate px-2 py-1.5 text-right sm:px-3',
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
                                            'nums truncate px-2 py-1.5 text-right sm:px-3',
                                            !modelBetter && isNum(row.aemet.mae)
                                              ? 'font-semibold text-fg'
                                              : 'text-fg-2',
                                          )}
                                        >
                                          {formatNumber(row.aemet.mae, PRECISION.error)}
                                        </td>
                                      )
                                    case 'delta':
                                      return (
                                        <td
                                          key={column.id}
                                          className={cn(
                                            'nums px-2 py-1.5 text-right sm:px-3',
                                            isNum(delta) && delta < -0.01
                                              ? 'font-medium text-ok'
                                              : isNum(delta) && delta > 0.01
                                                ? 'text-warn'
                                                : 'text-fg-3',
                                          )}
                                        >
                                          <div className="inline-flex max-w-full items-center justify-end gap-1.5">
                                            {isNum(delta) ? (
                                              <span
                                                aria-hidden="true"
                                                className="relative hidden h-1.5 w-12 shrink-0 overflow-hidden rounded-chip bg-panel-2 md:inline-block"
                                              >
                                                <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />
                                                <span
                                                  className={cn(
                                                    'absolute inset-y-0 rounded-chip',
                                                    delta < 0 ? 'bg-ok' : 'bg-aemet',
                                                  )}
                                                  style={
                                                    delta < 0
                                                      ? { right: '50%', width: `${barWidth}%` }
                                                      : { left: '50%', width: `${barWidth}%` }
                                                  }
                                                />
                                              </span>
                                            ) : null}
                                            <span className="min-w-[3rem] truncate text-right">
                                              {formatSigned(delta, PRECISION.error)}
                                            </span>
                                          </div>
                                        </td>
                                      )
                                    case 'n':
                                      return (
                                        <td
                                          key={column.id}
                                          className="nums truncate px-2 py-1.5 text-right text-fg-3 sm:px-3"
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
                              <td
                                colSpan={summaryTable.visible.length}
                                className="px-4 py-6 text-center"
                              >
                                <p className="text-label text-fg-3">
                                  Ninguna estación coincide con los filtros.
                                </p>
                                <Button
                                  size="sm"
                                  className="mt-2"
                                  onClick={summaryTable.clearFilters}
                                >
                                  Limpiar filtros
                                </Button>
                              </td>
                            </tr>
                          ) : null}
                        </tbody>
                      </table>
                    </div>
                  </>
                )}
              </Panel>
            </div>
          ) : null}
        </>
      ) : null}

      {/* Probabilistic Rain Benchmark */}
      {showRain && !benchmark.isError ? (
        <div className="px-4 sm:px-6">
          <RainBenchmarkSection
            city={city}
            hours={hours}
            horizon={horizon}
            benchmark={benchmark.data}
            summary={summary.data}
            summaryCities={summaryRows}
            models={modelsQuery?.data?.models ?? []}
            verification={verification.data}
            onSelectCity={selectCity}
            showTimeline={sections.isVisible('residuos')}
            showLeaderboard={sections.isVisible('nacional')}
          />
        </div>
      ) : null}
    </div>
  )
}
