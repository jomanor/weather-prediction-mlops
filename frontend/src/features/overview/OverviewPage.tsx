import { ArrowUpRight, CloudOff, Cpu, RefreshCw, Wind } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import { useCities } from '@/api/queries'
import type { CurrentWeather, StationCollection } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Button } from '@/components/ui/Button'
import {
  EmptyState,
  ErrorState,
  MapSkeleton,
  SLOW_START_MS,
  TableSkeleton,
} from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { useMapStations, useStations } from '@/features/overview/queries'
import { StationTable } from '@/features/overview/StationTable'
import { FRESH_WINDOW_SECONDS, useFreshness, type ServerAge } from '@/hooks/useFreshness'
import { useStationSelection } from '@/hooks/useStationSelection'
import { cn } from '@/lib/cn'
import {
  EMPTY,
  formatInteger,
  formatTemperature,
  formatTime,
  formatWind,
  isNum,
} from '@/lib/format'
import { rampColor } from '@/lib/ramps'

const StationMap = lazy(() =>
  import('@/components/map/StationMap').then((module) => ({ default: module.StationMap })),
)

const MODEL_FAMILY_LABELS: Record<string, string> = {
  elasticnet: 'ElasticNet',
  histgradientboostingregressor: 'HistGBT',
  histgradientboostingclassifier: 'HistGBT',
  histgradientboosting: 'HistGBT',
  randomforestregressor: 'RandomForest',
  randomforestclassifier: 'RandomForest',
  randomforest: 'RandomForest',
  gradientboostedtrees: 'Gradient Boosting',
  gradientboostingregressor: 'Gradient Boosting',
  gradientboostingclassifier: 'Gradient Boosting',
  lgbmregressor: 'LightGBM',
  lgbmclassifier: 'LightGBM',
  lightgbm: 'LightGBM',
  ridge: 'Ridge',
  logisticregression: 'LogisticRegression',
  gbt: 'Gradient Boosting',
}

function humanizeModelFamily(raw: string): string {
  const stripped = raw.trim().replace(/^(?:temp|rain)(?:_prediction)?_\d+h_/i, '')
  if (!stripped) return raw.trim()
  const mapped = MODEL_FAMILY_LABELS[stripped.toLowerCase()]
  if (mapped) return mapped
  return stripped.replace(/(?:Regressor|Classifier)$/i, '') || stripped
}

/**
 * Reads an optional enriched `model_name` property from `/map/stations`
 * features when the backend supplies it, with zero extra requests.
 */
function activeModelFamily(collection: StationCollection | undefined): string | null {
  const features = collection?.features
  if (!features?.length) return null
  for (const feature of features) {
    const props = feature.properties as Record<string, unknown>
    const raw = props.model_name
    if (typeof raw === 'string' && raw.trim().length > 0) {
      return humanizeModelFamily(raw)
    }
  }
  return null
}

function formatStationCount(count: number): string {
  return count === 1 ? '1 estación' : `${formatInteger(count)} estaciones`
}

function formatUpdatedAgo(ageSeconds: number | null): string {
  if (ageSeconds === null) return `Actualizado ${EMPTY}`
  if (ageSeconds < 3600) {
    const minutes = Math.max(1, Math.round(ageSeconds / 60))
    return `Actualizado hace ${formatInteger(minutes)} min`
  }
  const hours = Math.round(ageSeconds / 3600)
  return `Actualizado hace ${formatInteger(hours)} h`
}

interface NationalExtremes {
  warmest: CurrentWeather | null
  coolest: CurrentWeather | null
  peakWind: CurrentWeather | null
}

function computeNationalExtremes(stations: readonly CurrentWeather[]): NationalExtremes {
  let warmest: CurrentWeather | null = null
  let coolest: CurrentWeather | null = null
  let peakWind: CurrentWeather | null = null

  for (const station of stations) {
    if (isNum(station.temperature)) {
      if (!warmest || station.temperature > (warmest.temperature ?? -Infinity)) {
        warmest = station
      }
      if (!coolest || station.temperature < (coolest.temperature ?? Infinity)) {
        coolest = station
      }
    }
    if (isNum(station.wind_speed)) {
      if (!peakWind || station.wind_speed > (peakWind.wind_speed ?? -Infinity)) {
        peakWind = station
      }
    }
  }

  /* Avoid repeating the exact same station when all temperatures are equal or only one exists. */
  if (warmest && coolest && warmest.city === coolest.city) {
    coolest = null
  }

  return { warmest, coolest, peakWind }
}

/**
 * Resumen: map-first view for the station network.
 * Reads three endpoints (`/cities`, `/weather/current`, `/map/stations`);
 * quality, models, benchmark and per-city predictions live in Sistema and
 * Estación.
 *
 * Queries poll every 300 s and refetch on focus (`main.tsx`). Only error
 * states keep `Reintentar`.
 */
export function OverviewPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const { units } = usePreferences()
  const { selectedCity, selectCity } = useStationSelection()

  const citiesQuery = useCities()
  const stationsQuery = useStations()
  const mapStationsQuery = useMapStations()

  /* Warm the lazy map module while the browser is idle in production so it does
     not wait for `/map/stations` to resolve before starting its download. */
  useEffect(() => {
    if (!import.meta.env.PROD) return
    const warm = () => void import('@/components/map/StationMap')
    const idle = window.requestIdleCallback?.(warm, { timeout: 2500 })
    if (idle === undefined) {
      const timer = window.setTimeout(warm, 1200)
      return () => window.clearTimeout(timer)
    }
    return () => window.cancelIdleCallback(idle)
  }, [])

  const cities = citiesQuery.data
  const stations = useMemo(() => stationsQuery.data?.stations ?? [], [stationsQuery.data])
  const stationIndex = useMemo(
    () => new Map(stations.map((station) => [station.city, station])),
    [stations],
  )

  const predictedRainIndex = useMemo(() => {
    const map = new Map<string, number | null>()
    for (const feature of mapStationsQuery.data?.features ?? []) {
      const rain = feature.properties.predicted_rain
      if (isNum(rain)) map.set(feature.properties.city, rain)
    }
    return map
  }, [mapStationsQuery.data])

  /* The table is memoised and this is its primary prop: keep a stable array
     across once-a-minute update ticks. */
  const rows = useMemo(
    () =>
      (cities ?? []).map((city) => ({
        name: city.name,
        station: stationIndex.get(city.name),
        predictedRain: predictedRainIndex.get(city.name) ?? null,
      })),
    [cities, stationIndex, predictedRainIndex],
  )

  const extremes = useMemo(() => computeNationalExtremes(stations), [stations])
  const championFamily = useMemo(
    () => activeModelFamily(mapStationsQuery.data),
    [mapStationsQuery.data],
  )

  /* Open Estación for one station, keeping the params this surface carries. */
  const openStation = useCallback(
    (name: string) => {
      const params = new URLSearchParams(location.search)
      params.set('city', name)
      navigate({ pathname: '/estaciones', search: params.toString() })
    },
    [location.search, navigate],
  )

  /* The freshest observation on the network is what the freshness line reports;
     the age window matches the real ingest cadence (`useFreshness`). */
  const newest = useMemo(
    () =>
      stations.reduce<string | null>(
        (latest, station) =>
          !latest || new Date(station.observed_at) > new Date(latest) ? station.observed_at : latest,
        null,
      ),
    [stations],
  )
  /* The API's `X-Data-Age-Seconds` can only raise the freshness estimate, never
     lower it: `/weather/current` is cacheable, so a stalled pipeline keeps
     answering 304 with the stored header replayed. `useFreshness` keeps the
     larger of it and the `observed_at` math. */
  const dataAge = stationsQuery.dataAgeSeconds
  const ageCapturedAt = stationsQuery.ageCapturedAt
  const serverAge = useMemo<ServerAge | null>(
    () =>
      dataAge === null || ageCapturedAt === null
        ? null
        : { ageSeconds: dataAge, receivedAt: ageCapturedAt },
    [dataAge, ageCapturedAt],
  )
  const { ageSeconds, isFresh } = useFreshness(newest, FRESH_WINDOW_SECONDS, serverAge)
  const stale = ageSeconds !== null && !isFresh

  /* One pulse per successful refetch (S10): keyed on `dataUpdatedAt`, never a
     loop. The first payload is the initial load, not a refetch. */
  const [pulseKey, setPulseKey] = useState(0)
  const seenUpdate = useRef<number | null>(null)
  useEffect(() => {
    const updatedAt = stationsQuery.dataUpdatedAt
    if (!updatedAt) return
    if (seenUpdate.current === null) {
      seenUpdate.current = updatedAt
      return
    }
    if (updatedAt !== seenUpdate.current) {
      seenUpdate.current = updatedAt
      setPulseKey((key) => key + 1)
    }
  }, [stationsQuery.dataUpdatedAt])

  const retryNetwork = useCallback(() => {
    void stationsQuery.refetch()
    void citiesQuery.refetch()
    void mapStationsQuery.refetch()
  }, [stationsQuery, citiesQuery, mapStationsQuery])

  const hasWarmOverview = Boolean(stationsQuery.data && citiesQuery.data)
  const isColdConnecting =
    !stationsQuery.data &&
    (stationsQuery.isLoading || citiesQuery.isLoading || mapStationsQuery.isLoading)
  const isMapConnecting = !mapStationsQuery.data && mapStationsQuery.isFetching
  const isBackgroundRefreshing =
    hasWarmOverview &&
    (stationsQuery.isFetching || citiesQuery.isFetching || mapStationsQuery.isFetching)
  const backgroundError =
    hasWarmOverview && (stationsQuery.isError || citiesQuery.isError || mapStationsQuery.isError)
      ? (stationsQuery.error ?? citiesQuery.error ?? mapStationsQuery.error)
      : null

  const [slowStart, setSlowStart] = useState(false)
  const awaitingInitial = isColdConnecting || isMapConnecting
  useEffect(() => {
    if (!awaitingInitial) {
      setSlowStart(false)
      return
    }
    const timer = window.setTimeout(() => setSlowStart(true), SLOW_START_MS)
    return () => window.clearTimeout(timer)
  }, [awaitingInitial])

  if ((stationsQuery.isError || citiesQuery.isError) && !hasWarmOverview) {
    return (
      <div className="space-y-2.5 pb-6">
        <header className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 px-4 pt-2.5 sm:px-6">
          <h1
            tabIndex={-1}
            className="text-h1 font-display font-[650] text-fg focus:outline-none"
          >
            Resumen
          </h1>
        </header>
        <div className="px-4 sm:px-6">
          <Panel>
            <ErrorState
              title="No se pudo cargar la red de estaciones"
              description={(stationsQuery.error ?? citiesQuery.error)?.message}
              action={
                <Button onClick={retryNetwork}>
                  <RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />
                  Reintentar
                </Button>
              }
            />
          </Panel>
        </div>
      </div>
    )
  }

  const hasExtremes = Boolean(extremes.warmest || extremes.coolest || extremes.peakWind)

  return (
    <div className="space-y-2.5 pb-6">
      {/* Compact header bar: title, update age, national extremes, and links. */}
      <header className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 px-4 pt-2.5 sm:px-6">
        <div className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <h1
            tabIndex={-1}
            className="text-h1 font-display font-[650] text-fg focus:outline-none"
          >
            Resumen
          </h1>
          {/* The single update line for the whole network (S10): text is the
              signal; the single pulse only appears on subsequent refetches. */}
          <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-caption text-fg-3">
            {pulseKey > 0 ? (
              <span
                key={pulseKey}
                aria-hidden="true"
                className="freshness-pulse relative inline-block h-1.5 w-1.5 rounded-full bg-accent"
              />
            ) : null}
            <span
              className="nums"
              title={newest ? `Último dato recibido a las ${formatTime(newest)}` : undefined}
            >
              {isColdConnecting
                ? 'Cargando red de estaciones…'
                : `${formatStationCount(stations.length)} · ${formatUpdatedAgo(ageSeconds)}`}
            </span>
            {stale ? <span className="text-warn">datos con más de 12 h</span> : null}
          </p>
        </div>

        {hasExtremes ? (
          <div
            role="group"
            aria-label="Extremos nacionales"
            className="order-3 flex w-full min-w-0 flex-wrap items-center gap-1.5 xl:order-2 xl:w-auto"
          >
            {extremes.warmest ? (
              <ExtremeChip
                label="Máx"
                value={formatTemperature(extremes.warmest.temperature, units)}
                city={extremes.warmest.city}
                swatchColor={rampColor('temp', extremes.warmest.temperature)}
                selected={selectedCity === extremes.warmest.city}
                onSelect={selectCity}
              />
            ) : null}
            {extremes.coolest ? (
              <ExtremeChip
                label="Mín"
                value={formatTemperature(extremes.coolest.temperature, units)}
                city={extremes.coolest.city}
                swatchColor={rampColor('temp', extremes.coolest.temperature)}
                selected={selectedCity === extremes.coolest.city}
                onSelect={selectCity}
              />
            ) : null}
            {extremes.peakWind ? (
              <ExtremeChip
                label="Viento"
                value={formatWind(extremes.peakWind.wind_speed, units)}
                city={extremes.peakWind.city}
                windIcon
                selected={selectedCity === extremes.peakWind.city}
                onSelect={selectCity}
              />
            ) : null}
          </div>
        ) : null}

        <div className="order-2 flex shrink-0 flex-wrap items-center gap-1.5 xl:order-3">
          <Link
            to="/sistema?tab=modelos"
            className="motion-ui inline-flex min-h-11 items-center gap-1.5 rounded-control border border-model/35 bg-panel px-2.5 text-label text-fg hover:border-model/60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent active:scale-[0.97] md:min-h-7 pointer-coarse:min-h-11"
          >
            <Cpu aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-model" />
            <span className="font-medium">
              {championFamily ? `Modelos · ${championFamily}` : 'Modelos'}
            </span>
            <span className="nums hidden text-caption text-fg-3 sm:inline">+1 h a +24 h</span>
            <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
          </Link>
          <Link
            to="/panel"
            className="motion-ui inline-flex min-h-11 items-center gap-1 rounded-control px-2 text-label text-accent underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent active:scale-[0.97] md:min-h-7 pointer-coarse:min-h-11"
          >
            Mi panel
            <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
          </Link>
        </div>
      </header>

      {backgroundError ? (
        <div
          role="status"
          aria-live="polite"
          className="mx-4 flex flex-wrap items-center justify-between gap-2 rounded-control border border-warn/40 bg-panel px-3 py-1.5 text-caption text-fg-2 sm:mx-6"
        >
          <span>Mostrando datos guardados · {backgroundError.message}</span>
          <Button size="sm" variant="ghost" onClick={retryNetwork}>
            <RefreshCw aria-hidden="true" className="h-3 w-3" />
            Reintentar
          </Button>
        </div>
      ) : null}

      {/* Map-first layout: maximized full-bleed atmospheric canvas for the 3D
          weather map studio, followed by the draggable station table below. */}
      <div className="grid grid-cols-1 items-start gap-3.5 px-4 sm:px-6">
        <Panel flush className="overflow-hidden">
          <h2 className="sr-only">Mapa de estaciones</h2>
          <div className="relative h-[clamp(440px,68dvh,620px)] sm:h-[clamp(560px,74dvh,700px)] xl:h-[clamp(660px,calc(100dvh_-_112px),880px)]">
            {mapStationsQuery.isError && !mapStationsQuery.data && !hasWarmOverview ? (
              <ErrorState
                title="No se pudo cargar el mapa"
                description={mapStationsQuery.error.message}
                action={<Button onClick={() => mapStationsQuery.refetch()}>Reintentar</Button>}
              />
            ) : (
              <Suspense fallback={<MapLoading />}>
                <StationMap
                  collection={mapStationsQuery.data ?? null}
                  selectedCity={selectedCity}
                  onSelect={openStation}
                />
              </Suspense>
            )}
            {isMapConnecting || isColdConnecting ? (
              <div
                role="status"
                aria-live="polite"
                className="pointer-events-none absolute top-3 left-1/2 z-20 -translate-x-1/2 rounded-control border border-line bg-panel/95 px-3 py-1 text-caption font-medium text-fg-2 shadow-ui"
              >
                {slowStart
                  ? 'El servidor está arrancando (puede tardar ~30 s)…'
                  : 'Conectando con el servidor…'}
              </div>
            ) : isBackgroundRefreshing ? (
              <div
                role="status"
                aria-live="polite"
                className="pointer-events-none absolute top-3 left-1/2 z-20 -translate-x-1/2 rounded-control border border-line bg-panel/95 px-2.5 py-1 text-caption text-fg-3 shadow-ui"
              >
                Actualizando datos…
              </div>
            ) : null}
          </div>
        </Panel>

        <Panel flush className="min-w-0 overflow-hidden">
          <PanelHeader compact title="Estaciones" />
          {stationsQuery.isLoading ? (
            <div className="sm:max-h-[420px] xl:max-h-[480px]">
              <TableSkeleton />
            </div>
          ) : stations.length === 0 ? (
            <EmptyState
              icon={CloudOff}
              title="Sin observaciones recientes"
              description="La red no devolvió datos en esta ventana."
              action={<Button onClick={retryNetwork}>Volver a consultar</Button>}
              className="sm:max-h-[420px] xl:max-h-[480px]"
            />
          ) : (
            <StationTable rows={rows} selectedCity={selectedCity} />
          )}
        </Panel>
      </div>
    </div>
  )
}

interface ExtremeChipProps {
  label: string
  value: string
  city: string
  swatchColor?: string
  windIcon?: boolean
  selected: boolean
  onSelect: (city: string) => void
}

function ExtremeChip({
  label,
  value,
  city,
  swatchColor,
  windIcon = false,
  selected,
  onSelect,
}: ExtremeChipProps) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      aria-label={`${label} ${value} en ${city}, centrar en el mapa`}
      title={`Centrar ${city} en el mapa`}
      onClick={() => onSelect(city)}
      className={cn(
        'motion-ui inline-flex min-h-11 max-w-full items-center gap-1.5 rounded-control border px-2 text-caption active:scale-[0.97] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent md:min-h-7 pointer-coarse:min-h-11',
        selected
          ? 'border-accent bg-accent-soft text-fg'
          : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
      )}
    >
      {swatchColor ? (
        <span
          aria-hidden="true"
          className="h-3 w-1 shrink-0 rounded-chip"
          style={{ backgroundColor: swatchColor }}
        />
      ) : windIcon ? (
        <Wind aria-hidden="true" className="h-3 w-3 shrink-0 text-fg-3" />
      ) : null}
      <span className="text-fg-3">{label}</span>
      <span className="nums font-semibold text-fg">{value}</span>
      <span className="max-w-[10ch] truncate text-fg-2">{city}</span>
    </button>
  )
}

function MapLoading() {
  return (
    <div role="status" className="relative h-full">
      <MapSkeleton />
      <span className="absolute inset-x-0 top-1/2 -translate-y-1/2 text-center text-label text-fg-3">
        Cargando mapa…
      </span>
    </div>
  )
}
