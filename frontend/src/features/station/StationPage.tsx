import { ArrowLeftRight, ArrowUpRight, ChevronLeft, ChevronRight, X } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'

import { useCities, useStationSeries } from '@/api/queries'
import type { CurrentWeather, WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { ClimateViewsDialog } from '@/components/charts/ClimateViewsDialog'
import { HistoryChart } from '@/components/charts/HistoryChart'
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
import { cn } from '@/lib/cn'
import {
  convertWind,
  EMPTY,
  formatPercent,
  formatPressure,
  formatSigned,
  formatTemperature,
  formatWind,
  isNum,
  PRECISION,
  temperatureUnit,
  windUnit,
} from '@/lib/format'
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

/* Stable identity for the "no points" case: a fresh `[]` on every render would
   re-run the chart's row merge (and its memo) for nothing. */
const NO_POINTS: WeatherPoint[] = []

/* Contract 2: horizon selector over the M2 config; default +1 h. */
const HORIZON_OPTIONS: ReadonlyArray<{ value: PredictionHorizon; label: string }> =
  PREDICTION_HORIZONS.map((value) => ({ value, label: `+${value} h` }))

interface CompareSeriesSnapshot {
  city: string
  points: WeatherPoint[]
  isLoading: boolean
  isError: boolean
}

export function StationPage() {
  const { selectedCity, selectCity } = useStationSelection()
  const { palette, chartDefaults } = usePreferences()
  const schema: {
    hours: UrlCodec<StationHours>
    horizon: UrlCodec<PredictionHorizon>
  } = useMemo(
    () => ({
      hours: urlOption(HOURS, chartDefaults.hours),
      horizon: urlOption(PREDICTION_HORIZONS, chartDefaults.horizon),
    }),
    [chartDefaults.hours, chartDefaults.horizon],
  )
  const [state, setState] = useUrlState(schema)
  const { data: cityList } = useCities()
  const cities = useMemo(() => cityList?.map((c) => c.name) ?? [], [cityList])

  const city = resolveCity(selectedCity, cities, cityList !== undefined)
  const hours = state.hours
  const horizon = state.horizon

  /* Opt-in station comparison: `CompareSeriesBridge` stays unmounted until the
     user picks a peer, so initial mount fires strictly ONE `/weather/series`. */
  const [compareOpen, setCompareOpen] = useState(false)
  const [compareCity, setCompareCity] = useState<string>('')
  const [compareSnapshot, setCompareSnapshot] = useState<CompareSeriesSnapshot | null>(null)
  const peerCities = useMemo(() => cities.filter((entry) => entry !== city), [cities, city])

  useEffect(() => {
    if (compareCity && compareCity === city) {
      setCompareCity('')
      setCompareSnapshot(null)
    }
  }, [city, compareCity])

  const activeCompareSnapshot =
    compareCity && compareSnapshot?.city === compareCity ? compareSnapshot : null
  const comparePoints = activeCompareSnapshot?.points ?? NO_POINTS

  const cityIndex = useMemo(() => cities.indexOf(city), [cities, city])
  const stepCity = useCallback(
    (delta: -1 | 1) => {
      if (cities.length < 2) return
      const current = cityIndex >= 0 ? cityIndex : 0
      const next = (current + delta + cities.length) % cities.length
      selectCity(cities[next])
    },
    [cities, cityIndex, selectCity],
  )

  const handleSwapComparison = useCallback(() => {
    if (!compareCity || !city) return
    const previous = city
    selectCity(compareCity)
    setCompareCity(previous)
    setCompareSnapshot(null)
  }, [city, compareCity, selectCity])

  const handleCloseComparison = useCallback(() => {
    setCompareOpen(false)
    setCompareCity('')
    setCompareSnapshot(null)
  }, [])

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
    <div className="space-y-3 pb-6">
      {compareCity ? (
        <CompareSeriesBridge
          compareCity={compareCity}
          hours={hours}
          onSnapshot={setCompareSnapshot}
        />
      ) : null}

      <PageHeader
        title={city || 'Selecciona una estación'}
        className="py-2.5"
        actions={
          <div className="flex w-full min-w-0 max-w-full flex-wrap items-center gap-2 sm:w-auto">
            <div
              data-station-picker=""
              className="flex w-full min-w-0 max-w-full basis-full items-center gap-1 sm:w-auto sm:basis-auto"
            >
              {cities.length > 1 ? (
                <Button
                  size="icon"
                  variant="outline"
                  aria-label="Estación anterior"
                  title="Estación anterior"
                  onClick={() => stepCity(-1)}
                  className="shrink-0"
                >
                  <ChevronLeft aria-hidden="true" className="h-4 w-4" />
                </Button>
              ) : null}
              <label className="sr-only" htmlFor="station-select">
                Estación
              </label>
              <select
                id="station-select"
                value={city}
                onChange={(event) => selectCity(event.target.value)}
                className="h-11 w-full min-w-0 max-w-full flex-1 truncate rounded-control border border-line bg-panel px-2.5 text-label text-fg focus:border-accent focus:outline-none sm:w-auto sm:min-w-[10rem] sm:max-w-[15rem] sm:flex-none md:h-8 pointer-coarse:h-11"
              >
                {city && !cities.includes(city) ? <option value={city}>{city}</option> : null}
                {(cities ?? []).map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
              {cities.length > 1 ? (
                <Button
                  size="icon"
                  variant="outline"
                  aria-label="Siguiente estación"
                  title="Siguiente estación"
                  onClick={() => stepCity(1)}
                  className="shrink-0"
                >
                  <ChevronRight aria-hidden="true" className="h-4 w-4" />
                </Button>
              ) : null}
            </div>

            <Segmented
              value={hours}
              onChange={(value) => setState({ hours: value })}
              options={RANGES}
              label="Rango"
            />

            {observation && peerCities.length > 0 ? (
              <Button
                size="sm"
                variant={compareOpen || compareCity ? 'primary' : 'outline'}
                aria-expanded={compareOpen || Boolean(compareCity)}
                onClick={() => {
                  if (compareOpen || compareCity) {
                    handleCloseComparison()
                  } else {
                    setCompareOpen(true)
                  }
                }}
              >
                <ArrowLeftRight aria-hidden="true" className="h-3.5 w-3.5" />
                Comparar
              </Button>
            ) : null}
          </div>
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
          <div className="space-y-2.5 px-4 sm:px-6">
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
              <>
                <CurrentConditions station={observation} />

                {compareOpen || compareCity ? (
                  <Panel flush className="overflow-hidden">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel-2/40 px-3.5 py-2">
                      <span className="label text-fg-2">
                        Comparar {city} frente a otra estación
                      </span>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {compareCity ? (
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={handleSwapComparison}
                            aria-label={`Intercambiar ${city} y ${compareCity}`}
                          >
                            <ArrowLeftRight aria-hidden="true" className="h-3.5 w-3.5" />
                            Intercambiar
                          </Button>
                        ) : null}
                        <Button
                          size="icon"
                          variant="ghost"
                          aria-label="Cerrar comparativa"
                          onClick={handleCloseComparison}
                        >
                          <X aria-hidden="true" className="h-4 w-4" />
                        </Button>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 px-3.5 py-2">
                      {peerCities.map((peer) => {
                        const active = compareCity === peer
                        return (
                          <button
                            key={peer}
                            type="button"
                            aria-pressed={active}
                            onClick={() => {
                              setCompareCity(active ? '' : peer)
                              if (active) setCompareSnapshot(null)
                            }}
                            className={cn(
                              'motion-ui inline-flex min-h-11 items-center rounded-control border px-2.5 text-caption font-medium active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent md:min-h-7 pointer-coarse:min-h-11',
                              active
                                ? 'border-accent bg-accent-soft font-semibold text-fg'
                                : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                            )}
                          >
                            {peer}
                          </button>
                        )
                      })}
                    </div>

                    {compareCity ? (
                      <StationComparisonStrip
                        primary={observation}
                        compareCity={compareCity}
                        points={comparePoints}
                        isLoading={activeCompareSnapshot?.isLoading ?? true}
                        isError={activeCompareSnapshot?.isError ?? false}
                      />
                    ) : null}
                  </Panel>
                ) : null}
              </>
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

          <div className="grid items-start gap-3.5 px-4 sm:gap-4 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(19rem,23rem)]">
            {/* Unified chart first at every width: centralizes observed weather,
                ML temperature + 80% CI, ML rain probability (%) and wind. */}
            <Panel flush className="min-w-0">
              <PanelHeader
                title="Evolución y predicción"
                className="px-3.5 py-2.5"
                actions={
                  <div className="flex flex-wrap items-center gap-2">
                    {city ? <ClimateViewsDialog city={city} /> : null}
                    {city ? (
                      <Link
                        to={`/sistema?tab=benchmark&city=${encodeURIComponent(city)}`}
                        className="motion-ui inline-flex min-h-11 items-center gap-1 rounded-control px-2 text-caption font-medium text-accent underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent active:scale-[0.97] md:min-h-7 pointer-coarse:min-h-11"
                      >
                        Benchmark
                        <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
                      </Link>
                    ) : null}
                  </div>
                }
              />
              <div className="min-w-0 p-3">
                {series.isLoading ? (
                  <ChartSkeleton />
                ) : series.isError ? (
                  <ErrorState title="Sin histórico" description={series.error.message} />
                ) : (
                  <HistoryChart
                    points={points}
                    predictions={run}
                    comparePoints={comparePoints}
                    compareCity={compareCity}
                    palette={palette}
                    height="clamp(260px, 42dvh, 460px)"
                    intervalLevel={intervalLevel}
                    persistSeries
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
                  currentTemperature={observation?.temperature ?? null}
                  currentPrecipitation={observation?.precipitation ?? null}
                  horizonControl={
                    <Segmented
                      value={horizon}
                      onChange={(value) => setState({ horizon: value })}
                      options={HORIZON_OPTIONS}
                      label="Horizonte de predicción"
                      className="w-full"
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

/**
 * Mounted ONLY when the user selects a second station to compare, keeping the
 * station page's initial mount strictly at one `/weather/series` request while
 * feeding both the comparison delta strip and the unified chart overlay.
 */
function CompareSeriesBridge({
  compareCity,
  hours,
  onSnapshot,
}: {
  compareCity: string
  hours: StationHours
  onSnapshot: (snapshot: CompareSeriesSnapshot) => void
}) {
  const peerSeries = useStationSeries(compareCity, hours)
  const points = useMemo(
    () =>
      peerSeries.data?.cities.find((candidate) => candidate.city === compareCity)?.points ??
      NO_POINTS,
    [peerSeries.data, compareCity],
  )

  useEffect(() => {
    onSnapshot({
      city: compareCity,
      points,
      isLoading: peerSeries.isLoading,
      isError: peerSeries.isError,
    })
  }, [compareCity, points, peerSeries.isLoading, peerSeries.isError, onSnapshot])

  return null
}

interface StationComparisonStripProps {
  primary: CurrentWeather
  compareCity: string
  points: WeatherPoint[]
  isLoading: boolean
  isError: boolean
}

function StationComparisonStrip({
  primary,
  compareCity,
  points,
  isLoading,
  isError,
}: StationComparisonStripProps) {
  const { units } = usePreferences()
  const peer = points.at(-1) ?? null

  if (isLoading) {
    return (
      <div className="border-t border-line px-3.5 py-2.5 text-caption text-fg-3" role="status">
        Cargando {compareCity}…
      </div>
    )
  }

  if (isError || !peer) {
    return (
      <div className="border-t border-line px-3.5 py-2.5 text-caption text-fg-3">
        Sin datos recientes de {compareCity}.
      </div>
    )
  }

  const tempDelta =
    isNum(primary.temperature) && isNum(peer.temperature)
      ? units === 'imperial'
        ? (primary.temperature - peer.temperature) * 1.8
        : primary.temperature - peer.temperature
      : null
  const windDelta =
    isNum(primary.wind_speed) && isNum(peer.wind_speed)
      ? convertWind(primary.wind_speed - peer.wind_speed, units)
      : null
  const humidityDelta =
    isNum(primary.humidity) && isNum(peer.humidity) ? primary.humidity - peer.humidity : null
  const pressureDelta =
    isNum(primary.pressure) && isNum(peer.pressure) ? primary.pressure - peer.pressure : null

  return (
    <dl className="grid grid-cols-2 gap-px border-t border-line bg-line sm:grid-cols-4">
      <div className="min-w-0 bg-panel px-3.5 py-2">
        <dt className="label truncate">Temperatura ({compareCity})</dt>
        <dd className="nums mt-0.5 flex items-baseline gap-2 text-body font-medium text-fg">
          <span>{formatTemperature(peer.temperature, units)}</span>
          <span className="text-caption text-fg-3">
            {tempDelta !== null
              ? `${formatSigned(tempDelta, PRECISION.temperature)} ${temperatureUnit(units)}`
              : EMPTY}
          </span>
        </dd>
      </div>
      <div className="min-w-0 bg-panel px-3.5 py-2">
        <dt className="label truncate">Viento ({compareCity})</dt>
        <dd className="nums mt-0.5 flex items-baseline gap-2 text-body font-medium text-fg">
          <span>{formatWind(peer.wind_speed, units)}</span>
          <span className="text-caption text-fg-3">
            {windDelta !== null
              ? `${formatSigned(windDelta, PRECISION.wind)} ${windUnit(units)}`
              : EMPTY}
          </span>
        </dd>
      </div>
      <div className="min-w-0 bg-panel px-3.5 py-2">
        <dt className="label truncate">Humedad ({compareCity})</dt>
        <dd className="nums mt-0.5 flex items-baseline gap-2 text-body font-medium text-fg">
          <span>{formatPercent(peer.humidity)}</span>
          <span className="text-caption text-fg-3">
            {humidityDelta !== null ? `${formatSigned(humidityDelta, PRECISION.percent)}%` : EMPTY}
          </span>
        </dd>
      </div>
      <div className="min-w-0 bg-panel px-3.5 py-2">
        <dt className="label truncate">Presión ({compareCity})</dt>
        <dd className="nums mt-0.5 flex items-baseline gap-2 text-body font-medium text-fg">
          <span>{formatPressure(peer.pressure, units)}</span>
          <span className="text-caption text-fg-3">
            {pressureDelta !== null
              ? units === 'imperial'
                ? `${formatSigned(pressureDelta * 0.02953, PRECISION.error)} inHg`
                : `${formatSigned(pressureDelta, PRECISION.pressure)} hPa`
              : EMPTY}
          </span>
        </dd>
      </div>
    </dl>
  )
}
