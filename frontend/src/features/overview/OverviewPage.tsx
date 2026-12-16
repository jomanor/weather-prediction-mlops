import { ArrowUpRight, CloudOff, RefreshCw } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'

import { useCities } from '@/api/queries'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, MapSkeleton, TableSkeleton } from '@/components/ui/Feedback'
import { PageHeader } from '@/components/ui/PageHeader'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { useMapStations, useStations } from '@/features/overview/queries'
import { StationTable } from '@/features/overview/StationTable'
import { FRESH_WINDOW_SECONDS, useFreshness, type ServerAge } from '@/hooks/useFreshness'
import { useStationSelection } from '@/hooks/useStationSelection'
import { formatTime } from '@/lib/format'

const StationMap = lazy(() =>
  import('@/components/map/StationMap').then((module) => ({ default: module.StationMap })),
)

/**
 * Resumen: the whole network at a glance — map, one freshness line and the
 * compact station list. Reading it costs three endpoints (`/cities`,
 * `/weather/current`, `/map/stations`); quality, models, benchmark and the
 * per-city predictions live in Sistema and Estación.
 *
 * A pin opens that station's popover; its "Abrir estación" button and a row
 * both open Estación. There is no sheet and no in-page selection.
 *
 * There is no refresh button: every request here polls every 300 s and the
 * browser refetches on focus (`main.tsx`), so a manual button only moved the
 * clock (finding 15). The error states keep their own `Reintentar`, which is the
 * one case where a human knows something the poll does not.
 */
export function OverviewPage() {
  const navigate = useNavigate()
  const location = useLocation()
  const { selectedCity } = useStationSelection()

  const citiesQuery = useCities()
  const stationsQuery = useStations()
  const mapStationsQuery = useMapStations()

  /* The map module is ~277 kB gzip and only renders once `/map/stations`
     resolves, so the dynamic import used to start no earlier than that and its
     download sat on the map panel's critical path. Warm it while the browser is
     idle; production only, so tests and the dev server fetch nothing extra. */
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
  const stations = stationsQuery.data?.stations ?? []
  const stationIndex = useMemo(
    () => new Map(stations.map((station) => [station.city, station])),
    [stations],
  )

  /* The table is memoised and this is its only prop: a fresh array on every
     render (the freshness tick repaints this page once a minute) re-rendered
     all 28 rows, their sort and their formatters for nothing. */
  const rows = useMemo(
    () => (cities ?? []).map((city) => ({ name: city.name, station: stationIndex.get(city.name) })),
    [cities, stationIndex],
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

  /* The freshest observation on the network is what the one-liner reports; the
     age window matches the real ingest cadence (see `useFreshness`). */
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
     answering 304 with the stored header replayed and `ageCapturedAt` reset,
     which would otherwise freeze this value while the data ages. `useFreshness`
     keeps the larger of it and the `observed_at` math below. */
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
  /* Keyed on the derived age, not on `newest`: the age can exist (from the
     server) while there is no payload timestamp to compare it against, and the
     '>12 h' line must still appear in that case. */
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

  if (stationsQuery.isError || citiesQuery.isError) {
    return (
      <div className="space-y-4 pb-8">
        <PageHeader
          title="Resumen"
          description="Observación en vivo de las estaciones monitorizadas."
        />
        <div className="px-4 sm:px-6">
          <Panel>
            <ErrorState
              title="No se pudo cargar la red de estaciones"
              description={(stationsQuery.error ?? citiesQuery.error)?.message}
              action={
                <Button onClick={() => stationsQuery.refetch()}>
                  <RefreshCw aria-hidden className="h-3.5 w-3.5" />
                  Reintentar
                </Button>
              }
            />
          </Panel>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-4 pb-8">
      <PageHeader
        title="Resumen"
        description="Observación en vivo de las estaciones monitorizadas."
        actions={
          <Link
            to="/panel"
            className="flex min-h-11 items-center gap-1.5 rounded-control px-2 text-label text-accent underline-offset-2 hover:underline"
          >
            Mi panel
            <ArrowUpRight aria-hidden className="h-3.5 w-3.5" />
          </Link>
        }
      />

      <div className="px-4 sm:px-6">
        {/* The one freshness sentence for the whole network (S10): a state dot
            here restated it in colour, and colour is never the only signal. */}
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-label text-fg-3">
          {pulseKey > 0 ? (
            <span
              key={pulseKey}
              aria-hidden="true"
              className="freshness-pulse relative inline-block h-1.5 w-1.5 rounded-full bg-accent"
            />
          ) : null}
          <span className="nums">
            {stations.length} estaciones · actualizado a las{' '}
            {newest ? formatTime(newest) : '—'}
          </span>
          {stale ? <span className="text-warn">· datos con más de 12 h</span> : null}
        </p>
      </div>

      {/* Map-first (§2.1): one column, the map keeps the full useful width and
          the station list sits below with its own scroll region. */}
      <div className="grid grid-cols-1 items-start gap-4 px-4 sm:px-6">
        <Panel flush className="overflow-hidden">
          <PanelHeader
            title="Mapa de estaciones"
            subtitle="Observaciones y capas meteorológicas"
          />
          <div className="h-[clamp(400px,58svh,520px)] sm:h-[520px] xl:h-[clamp(560px,calc(100svh_-_260px),680px)]">
            {mapStationsQuery.isLoading ? (
              <MapLoading />
            ) : mapStationsQuery.isError ? (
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
          </div>
        </Panel>

        <Panel flush className="min-w-0 overflow-hidden">
          <PanelHeader
            title="Estaciones"
            subtitle="Abre una estación para ver su evolución y su predicción"
          />
          {stationsQuery.isLoading ? (
            <div className="sm:max-h-[360px] xl:h-72">
              <TableSkeleton />
            </div>
          ) : stations.length === 0 ? (
            <EmptyState
              icon={CloudOff}
              title="Todavía no hay observaciones en esta ventana"
              description="La red no ha devuelto observaciones. Vuelve a consultar para comprobar si la ingesta se ha recuperado."
              action={<Button onClick={() => stationsQuery.refetch()}>Volver a consultar</Button>}
              className="sm:max-h-[360px] xl:h-72"
            />
          ) : (
            <StationTable rows={rows} />
          )}
        </Panel>
      </div>
    </div>
  )
}

function MapLoading() {
  return (
    <div role="status" className="relative h-full">
      <MapSkeleton />
      <span className="absolute inset-x-0 top-1/2 -translate-y-1/2 text-center text-body text-fg-3">
        Cargando capas…
      </span>
    </div>
  )
}
