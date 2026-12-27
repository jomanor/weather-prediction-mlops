import { ChartLine } from 'lucide-react'
import { useMemo, type ComponentType, type ReactNode } from 'react'

import { useCities, useStationSeries } from '@/api/queries'
import type { WeatherPoint } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { BarometerGauge } from '@/components/charts/BarometerGauge'
import {
  useBenchmarkAccuracySummary,
  useDiurnalView,
  useMapStationsLive,
  useModelsVerificationSummary,
  useMultiStationSeries,
  useStationPredictions,
  useWindRoseView,
} from '@/components/charts/climate-queries'
import { ComfortChart } from '@/components/charts/ComfortChart'
import { DiurnalHeatmap } from '@/components/charts/DiurnalHeatmap'
import { HistoryChart } from '@/components/charts/HistoryChart'
import { MeteogramChart } from '@/components/charts/MeteogramChart'
import { ModelAccuracyWidget } from '@/components/charts/ModelAccuracyWidget'
import {
  RangeCompareChart,
  buildRangeCompareRows,
} from '@/components/charts/RangeCompareChart'
import { SolarClock } from '@/components/charts/SolarClock'
import { WindRose } from '@/components/charts/WindRose'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, LoadingBlock } from '@/components/ui/Feedback'
import {
  DAY_OPTIONS,
  HOUR_OPTIONS,
  type WidgetConfig,
  type WidgetControl,
  type WidgetDays,
  type WidgetHours,
  type WidgetSpan,
  type WidgetType,
} from '@/features/dashboard/types'
import {
  DEFAULT_COMPARE_CITIES,
  DEFAULT_DIURNAL_CITIES,
  resolveDefaultCities,
} from '@/lib/regions'

export type WidgetCategory = 'current' | 'compare' | 'wind' | 'ml'

export const WIDGET_CATEGORIES: ReadonlyArray<{ id: WidgetCategory; label: string }> = [
  { id: 'current', label: 'Tiempo actual' },
  { id: 'compare', label: 'Comparativa' },
  { id: 'wind', label: 'Viento' },
  { id: 'ml', label: 'Modelos ML' },
]

export interface WidgetDefinition {
  type: WidgetType
  title: string
  description: string
  category: WidgetCategory
  defaultSpan: WidgetSpan
  defaultConfig: WidgetConfig
  controls: readonly WidgetControl[]
}

export const WIDGET_REGISTRY: readonly WidgetDefinition[] = [
  {
    type: 'meteogram',
    title: 'Meteograma',
    description: 'Nubes, temperatura, predicción ML, lluvia y viento.',
    category: 'current',
    defaultSpan: 2,
    defaultConfig: { hours: 48 },
    controls: ['city', 'hours'],
  },
  {
    type: 'range-bars',
    title: 'Rangos comparativos',
    description: 'De 2 a 6 ciudades en una escala térmica común.',
    category: 'compare',
    defaultSpan: 2,
    defaultConfig: {},
    controls: [],
  },
  {
    type: 'diurnal',
    title: 'Ciclo diurno',
    description: 'Temperatura media por hora local y estación.',
    category: 'compare',
    defaultSpan: 2,
    defaultConfig: { days: 14 },
    controls: ['days'],
  },
  {
    type: 'wind-rose',
    title: 'Rosa de los vientos',
    description: 'Dirección y velocidad Beaufort en 16 sectores.',
    category: 'wind',
    defaultSpan: 1,
    defaultConfig: { days: 7 },
    controls: ['city', 'wind-days'],
  },
  {
    type: 'comfort',
    title: 'Confort térmico',
    description: 'Temperatura, sensación térmica y punto de rocío.',
    category: 'current',
    defaultSpan: 1,
    defaultConfig: { hours: 48 },
    controls: ['city', 'hours'],
  },
  {
    type: 'barometer',
    title: 'Barómetro y tendencia',
    description: 'Presión atmosférica, tendencia a 3 h y barógrafo.',
    category: 'current',
    defaultSpan: 1,
    defaultConfig: { hours: 48 },
    controls: ['city', 'hours'],
  },
  {
    type: 'solar',
    title: 'Reloj solar',
    description: 'Amanecer, mediodía, hora dorada y atardecer.',
    category: 'current',
    defaultSpan: 1,
    defaultConfig: {},
    controls: ['city'],
  },
  {
    type: 'ml-accuracy',
    title: 'Acierto de modelos ML',
    description: 'MAE de temperatura, cobertura 80 % y Brier de lluvia.',
    category: 'ml',
    defaultSpan: 2,
    defaultConfig: { days: 30 },
    controls: ['ml-days'],
  },
  {
    type: 'series',
    title: 'Serie de la estación',
    description: 'Histórico horario de observaciones de una estación.',
    category: 'compare',
    defaultSpan: 1,
    defaultConfig: { hours: 48 },
    controls: ['city', 'hours'],
  },
]

const BY_TYPE = new Map(WIDGET_REGISTRY.map((definition) => [definition.type, definition]))

/** Never undefined for a `WidgetType`: the type union and `WIDGET_BODIES` keep them in step. */
export function widgetDefinition(type: WidgetType): WidgetDefinition {
  const definition = BY_TYPE.get(type)
  if (!definition) throw new Error(`unknown widget type: ${type}`)
  return definition
}

/**
 * The station a card shows: the stored one while the registry still has it,
 * otherwise the first station. While the list is still loading the stored value
 * is trusted, so a reload does not flash the wrong city.
 */
export function resolveWidgetCity(config: WidgetConfig, names: readonly string[]): string {
  if (config.city && (names.length === 0 || names.includes(config.city))) return config.city
  return names[0] ?? ''
}

const NO_POINTS: WeatherPoint[] = []

export interface WidgetBodyProps {
  /** Station resolved by the card; `''` until the registry has loaded. */
  city: string
  /** Optional persisted multi-station list (for `diurnal` and `range-bars`). */
  cities?: readonly string[]
  days: WidgetDays
  hours: WidgetHours
  onCitiesChange: (cities: string[]) => void
}

interface QueryState {
  isLoading: boolean
  isError: boolean
  error: Error | null
  refetch: () => unknown
}

function WidgetQuery({
  query,
  errorTitle,
  isEmpty,
  emptyTitle,
  emptyDescription,
  children,
}: {
  query: QueryState
  errorTitle: string
  isEmpty: boolean
  emptyTitle: string
  emptyDescription: string
  children: ReactNode
}) {
  if (query.isLoading) return <LoadingBlock />
  if (query.isError) {
    return (
      <ErrorState
        title={errorTitle}
        description={query.error?.message}
        action={
          <Button size="sm" onClick={() => query.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  if (isEmpty) {
    return <EmptyState icon={ChartLine} title={emptyTitle} description={emptyDescription} />
  }
  return <>{children}</>
}

function DiurnalBody({ cities, days, onCitiesChange }: WidgetBodyProps) {
  const { data: cityList } = useCities()
  const availableNames = useMemo(() => (cityList ?? []).map((c) => c.name), [cityList])

  const effectiveSelected = useMemo(() => {
    if (cities && cities.length > 0) return cities
    return resolveDefaultCities(availableNames, DEFAULT_DIURNAL_CITIES, 5)
  }, [cities, availableNames])

  const query = useDiurnalView(days, effectiveSelected, cityList)

  return (
    <WidgetQuery
      query={query}
      errorTitle="No se pudo cargar el ciclo diurno"
      isEmpty={query.cells.length === 0}
      emptyTitle="Sin observaciones en la ventana"
      emptyDescription={`No hay datos horarios en los últimos ${days === 1 ? '24 h' : days === 3 ? '72 h' : `${days} días`}. Prueba una ventana más amplia.`}
    >
      <DiurnalHeatmap
        cells={query.cells}
        selectedCities={effectiveSelected}
        onSelectedCitiesChange={onCitiesChange}
        cityRegistry={cityList}
      />
    </WidgetQuery>
  )
}

function WindRoseBody({ city, days }: WidgetBodyProps) {
  const query = useWindRoseView(city, days)

  if (!city) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={query}
      errorTitle="No se pudo cargar la rosa de los vientos"
      isEmpty={!query.model || query.model.total === 0}
      emptyTitle="Sin datos de viento"
      emptyDescription="No hay observaciones de dirección y velocidad en la ventana seleccionada."
    >
      <WindRose model={query.model} />
    </WidgetQuery>
  )
}

function SeriesBody({ city, hours }: WidgetBodyProps) {
  const { palette } = usePreferences()
  const query = useStationSeries(city, hours)
  const points = useMemo(
    () => query.data?.cities.find((entry) => entry.city === city)?.points ?? NO_POINTS,
    [query.data, city],
  )

  if (!city) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={query}
      errorTitle="No se pudo cargar la serie"
      isEmpty={points.length === 0}
      emptyTitle="Sin observaciones recientes"
      emptyDescription={`No hay observaciones de ${city} en las últimas ${hours} h.`}
    >
      <div className="min-w-0">
        <HistoryChart points={points} palette={palette} variable="temperature" />
      </div>
    </WidgetQuery>
  )
}

function MeteogramBody({ city, hours }: WidgetBodyProps) {
  const clampedHours = hours === 168 ? 72 : hours
  const series = useStationSeries(city, clampedHours)
  const predictions = useStationPredictions(city)
  const points = useMemo(
    () => series.data?.cities.find((entry) => entry.city === city)?.points ?? NO_POINTS,
    [series.data, city],
  )

  if (!city) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={series}
      errorTitle="No se pudo cargar el meteograma"
      isEmpty={points.length === 0}
      emptyTitle="Sin observaciones recientes"
      emptyDescription={`No hay lecturas de ${city} en las últimas ${clampedHours} h.`}
    >
      <MeteogramChart points={points} predictions={predictions.data ?? []} city={city} />
    </WidgetQuery>
  )
}

function ComfortBody({ city, hours }: WidgetBodyProps) {
  const query = useStationSeries(city, hours)
  const points = useMemo(
    () => query.data?.cities.find((entry) => entry.city === city)?.points ?? NO_POINTS,
    [query.data, city],
  )

  if (!city) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={query}
      errorTitle="No se pudo cargar el confort térmico"
      isEmpty={points.length === 0}
      emptyTitle="Sin observaciones recientes"
      emptyDescription={`No hay datos de temperatura y humedad de ${city}.`}
    >
      <ComfortChart points={points} city={city} />
    </WidgetQuery>
  )
}

function BarometerBody({ city, hours }: WidgetBodyProps) {
  const clampedHours = hours === 168 ? 72 : hours
  const query = useStationSeries(city, clampedHours)
  const points = useMemo(
    () => query.data?.cities.find((entry) => entry.city === city)?.points ?? NO_POINTS,
    [query.data, city],
  )

  if (!city) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={query}
      errorTitle="No se pudo cargar el barómetro"
      isEmpty={points.length === 0}
      emptyTitle="Sin lecturas de presión"
      emptyDescription={`No hay observaciones barométricas de ${city} en las últimas ${clampedHours} h.`}
    >
      <BarometerGauge points={points} city={city} />
    </WidgetQuery>
  )
}

function SolarBody({ city }: WidgetBodyProps) {
  const { data: cityList, isLoading } = useCities()
  const entry = useMemo(() => (cityList ?? []).find((c) => c.name === city), [cityList, city])

  if (!city || (isLoading && !entry)) return <LoadingBlock label="Cargando coordenadas…" />
  if (!entry) {
    return (
      <EmptyState
        title="Coordenadas no disponibles"
        description={`Sin coordenadas para ${city}.`}
      />
    )
  }
  return <SolarClock latitude={entry.latitude} longitude={entry.longitude} city={city} />
}

function RangeCompareBody({ cities, onCitiesChange }: WidgetBodyProps) {
  const { data: cityList } = useCities()
  const availableNames = useMemo(() => (cityList ?? []).map((c) => c.name), [cityList])

  const effectiveCities = useMemo(() => {
    if (cities && cities.length >= 2) return cities.slice(0, 6)
    return resolveDefaultCities(availableNames, DEFAULT_COMPARE_CITIES, 5)
  }, [cities, availableNames])

  const series = useMultiStationSeries(effectiveCities, 24, [
    'temperature',
    'wind_speed',
    'precipitation',
    'weather_code',
    'is_day',
  ])
  const mapStations = useMapStationsLive(effectiveCities.length > 0)

  const rows = useMemo(
    () => buildRangeCompareRows(series.data?.cities ?? [], mapStations.data),
    [series.data, mapStations.data],
  )

  if (effectiveCities.length === 0) return <LoadingBlock label="Cargando estaciones…" />

  return (
    <WidgetQuery
      query={series}
      errorTitle="No se pudo cargar la comparativa"
      isEmpty={rows.length === 0}
      emptyTitle="Sin datos comparativos"
      emptyDescription="No hay observaciones recientes para las estaciones seleccionadas."
    >
      <RangeCompareChart
        rows={rows}
        availableCities={availableNames}
        selectedCities={effectiveCities}
        onSelectedCitiesChange={onCitiesChange}
      />
    </WidgetQuery>
  )
}

function ModelAccuracyBody({ days }: WidgetBodyProps) {
  const verification = useModelsVerificationSummary(days)
  const needsFallback =
    !verification.isLoading &&
    (!verification.data ||
      (verification.data.horizons.length === 0 && (verification.data.overall?.n ?? 0) === 0))
  const benchmark = useBenchmarkAccuracySummary(needsFallback)

  const hasData =
    Boolean(
      verification.data &&
        (verification.data.horizons.length > 0 || (verification.data.overall?.n ?? 0) > 0),
    ) || Boolean(benchmark.data && benchmark.data.cities.length > 0)

  return (
    <WidgetQuery
      query={verification.isError && benchmark.data ? benchmark : verification}
      errorTitle="No se pudo cargar el acierto de modelos"
      isEmpty={!hasData}
      emptyTitle="Sin verificación disponible"
      emptyDescription="Aún no hay suficientes predicciones comprobadas en esta ventana."
    >
      <ModelAccuracyWidget
        verification={verification.data}
        benchmark={benchmark.data}
        days={days}
      />
    </WidgetQuery>
  )
}

/** Body per type. `Record<WidgetType, …>` makes a new type a compile error here. */
export const WIDGET_BODIES: Record<WidgetType, ComponentType<WidgetBodyProps>> = {
  meteogram: MeteogramBody,
  'range-bars': RangeCompareBody,
  diurnal: DiurnalBody,
  'wind-rose': WindRoseBody,
  comfort: ComfortBody,
  barometer: BarometerBody,
  solar: SolarBody,
  'ml-accuracy': ModelAccuracyBody,
  series: SeriesBody,
}

export function widgetDays(config: WidgetConfig, definition: WidgetDefinition): WidgetDays {
  return config.days ?? definition.defaultConfig.days ?? DAY_OPTIONS[3]
}

export function widgetHours(config: WidgetConfig, definition: WidgetDefinition): WidgetHours {
  return config.hours ?? definition.defaultConfig.hours ?? HOUR_OPTIONS[1]
}

export function widgetSpan(config: WidgetConfig, definition: WidgetDefinition): WidgetSpan {
  return config.span ?? definition.defaultSpan
}
