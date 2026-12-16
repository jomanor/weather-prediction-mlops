import { useMemo } from 'react'

import { useCities, useStationSeries } from '@/api/queries'
import type { WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { ClimateViewsDialog } from '@/components/charts/ClimateViewsDialog'
import { HistoryChart, type HistoryVariable } from '@/components/charts/HistoryChart'
import { Button } from '@/components/ui/Button'
import { ChartSkeleton, EmptyState, ErrorState, LoadingBlock } from '@/components/ui/Feedback'
import { PageHeader } from '@/components/ui/PageHeader'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { CurrentConditions } from '@/features/station/CurrentConditions'
import { LatestPrediction } from '@/features/station/LatestPrediction'
import {
  PREDICTION_HORIZONS,
  usePredictions,
  type PredictionHorizon,
} from '@/features/station/queries'
import { useChartWindow } from '@/hooks/useChartSync'
import { resolveCity, useStationSelection } from '@/hooks/useStationSelection'
import { urlOption, useUrlState, type UrlCodec } from '@/hooks/useUrlState'
import { isNum } from '@/lib/format'
import { latestRun, pickHorizon } from '@/lib/predictions'

const HOURS = [24, 48, 72, 168] as const
type StationHours = (typeof HOURS)[number]

/** The widest window the page offers; the empty state widens straight to it. */
const WIDEST_HOURS: StationHours = HOURS[HOURS.length - 1]

const RANGES: ReadonlyArray<{ value: StationHours; label: string }> = [
  { value: 24, label: '24 h' },
  { value: 48, label: '48 h' },
  { value: 72, label: '72 h' },
  { value: 168, label: '7 d' },
]

const VARIABLES: ReadonlyArray<{ value: HistoryVariable; label: string }> = [
  { value: 'temperature', label: 'Temp' },
  { value: 'precipitation', label: 'Lluvia' },
  { value: 'wind', label: 'Viento' },
]

/* Stable identity for the "no points" case: a fresh `[]` on every render would
   re-run the chart's row merge (and its memo) for nothing. */
const NO_POINTS: WeatherPoint[] = []

/* Contract 2: horizon selector over the M2 config; default +1 h. */
const HORIZON_OPTIONS: ReadonlyArray<{ value: PredictionHorizon; label: string }> =
  PREDICTION_HORIZONS.map((value) => ({ value, label: `+${value} h` }))

/* URL state: the station is shared app-wide; range, variable and horizon are
   local views. The fallbacks are the stored chart defaults, so an explicit URL
   param always wins but a bare `/estaciones` follows Ajustes. */
const VARIABLE_VALUES = ['temperature', 'precipitation', 'wind'] as const

export function StationPage() {
  const { selectedCity, selectCity } = useStationSelection()
  const { palette, chartDefaults } = usePreferences()
  const schema: {
    hours: UrlCodec<StationHours>
    var: UrlCodec<HistoryVariable>
    horizon: UrlCodec<PredictionHorizon>
  } = useMemo(
    () => ({
      hours: urlOption(HOURS, chartDefaults.hours),
      var: urlOption(VARIABLE_VALUES, chartDefaults.variable),
      horizon: urlOption(PREDICTION_HORIZONS, chartDefaults.horizon),
    }),
    [chartDefaults.hours, chartDefaults.variable, chartDefaults.horizon],
  )
  const [state, setState] = useUrlState(schema)
  const { data: cityList } = useCities()
  const cities = useMemo(() => cityList?.map((c) => c.name) ?? [], [cityList])

  const city = resolveCity(selectedCity, cities, cityList !== undefined)
  const hours = state.hours
  const variable = state.var
  const horizon = state.horizon

  /* ONE bulk request per station: the hero observation and the chart series are
     two views of the same payload, so they cannot disagree. */
  const series = useStationSeries(city, hours)
  const station = useMemo(
    () => series.data?.cities.find((entry) => entry.city === city),
    [series.data, city],
  )
  /* The API serves each city oldest -> newest; the chart reads left to right. */
  const points = station?.points ?? NO_POINTS
  /* The hero is the newest observation, never `points[0]`. */
  const observation = points.at(-1) ?? null
  /* One unfiltered predictions query per station; card and chart both derive
     from it so they can never disagree about which run is the latest. */
  const predictions = usePredictions(city)
  const run = useMemo(() => latestRun(predictions.data ?? []), [predictions.data])
  const selectedPrediction = useMemo(() => pickHorizon(run, horizon), [run, horizon])
  const intervalLevel =
    chartDefaults.interval &&
    selectedPrediction !== undefined &&
    isNum(selectedPrediction.interval_level)
      ? selectedPrediction.interval_level
      : null

  /* Share the observed window with the benchmark charts on the same time axis. */
  const { resetWindow } = useChartWindow(hours, observation?.observed_at)

  return (
    <div className="space-y-4 pb-8">
      <PageHeader
        title={city || 'Selecciona una estación'}
        className="py-3"
        actions={
          <>
            <label className="sr-only" htmlFor="station-select">
              Estación
            </label>
            <select
              id="station-select"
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
              onChange={(value) => setState({ hours: value })}
              options={RANGES}
              label="Rango"
            />
          </>
        }
      />

      {!city ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <LoadingBlock label="Cargando estaciones…" />
          </Panel>
        </div>
      ) : (
        <>
          <div className="px-4 sm:px-6">
            {series.isError ? (
              <Panel>
                <ErrorState
                  title="No se pudo cargar la observación"
                  description={series.error.message}
                  action={<Button onClick={() => series.refetch()}>Reintentar</Button>}
                />
              </Panel>
            ) : series.isLoading ? (
              <Panel>
                <LoadingBlock label="Cargando observaciones…" />
              </Panel>
            ) : observation ? (
              <CurrentConditions station={observation} />
            ) : (
              /* `/series` answers 200 with an empty city instead of the old
                 `/current` 404, so "no observation in this window" is an empty
                 state, not an error — and the action widens the window instead
                 of refetching the same empty one (audit S3). */
              <Panel>
                <EmptyState
                  title="Todavía no hay observaciones en esta ventana"
                  description={
                    hours === WIDEST_HOURS
                      ? `No hay observaciones de ${city} en las últimas ${hours} h. Revisa la ingesta: la ventana ya es la más amplia.`
                      : `No hay observaciones de ${city} en las últimas ${hours} h. Amplía la ventana a 7 días.`
                  }
                  action={
                    hours === WIDEST_HOURS ? undefined : (
                      <Button onClick={() => setState({ hours: WIDEST_HOURS })}>
                        Ampliar a 7 días
                      </Button>
                    )
                  }
                />
              </Panel>
            )}
          </div>

          <div className="grid items-start gap-4 px-4 sm:gap-5 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(18rem,22rem)]">
            {/* Chart first at every width: below the strip it is the page's
                centre, and on a phone its top edge is above the fold. */}
            <Panel flush>
              <PanelHeader
                title="Evolución observada"
                actions={
                  <>
                    <Segmented
                      value={variable}
                      onChange={(value) => setState({ var: value }, { replace: false })}
                      options={VARIABLES}
                      label="Variable"
                    />
                    {city ? <ClimateViewsDialog city={city} /> : null}
                  </>
                }
              />
              <div className="p-3">
                {series.isLoading ? (
                  <ChartSkeleton />
                ) : series.isError ? (
                  <ErrorState title="Sin histórico" description={series.error.message} />
                ) : (
                  <HistoryChart
                    points={points}
                    predictions={run}
                    palette={palette}
                    variable={variable}
                    /* A phone keeps the compact plot; a desktop viewport has
                       ~270 px of unused space below this card at 1440x900. */
                    height="clamp(240px, 38vh, 440px)"
                    intervalLevel={intervalLevel}
                    onReset={resetWindow}
                  />
                )}
              </div>
            </Panel>

            <div className="min-w-0">
              {predictions.isLoading ? (
                <Panel>
                  <LoadingBlock />
                </Panel>
              ) : (
                <LatestPrediction
                  predictions={predictions.data ?? []}
                  horizon={horizon}
                  horizonControl={
                    <Segmented
                      value={horizon}
                      onChange={(value) => setState({ horizon: value })}
                      options={HORIZON_OPTIONS}
                      label="Horizonte de predicción"
                    />
                  }
                />
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
