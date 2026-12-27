import { ChartLine, Check, Plus } from 'lucide-react'
import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from 'react'

import { useCities, useStationSeries } from '@/api/queries'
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
import { MeteogramChart } from '@/components/charts/MeteogramChart'
import { ModelAccuracyWidget } from '@/components/charts/ModelAccuracyWidget'
import {
  RangeCompareChart,
  buildRangeCompareRows,
} from '@/components/charts/RangeCompareChart'
import { SolarClock } from '@/components/charts/SolarClock'
import { WindRose } from '@/components/charts/WindRose'
import { DraggableDialog } from '@/components/spatial'
import { Button } from '@/components/ui/Button'
import { EmptyState, ErrorState, LoadingBlock } from '@/components/ui/Feedback'
import { Segmented, type SegmentedOption } from '@/components/ui/Segmented'
import { aemetCoveredNames } from '@/lib/aemet-coverage'
import { cn } from '@/lib/cn'
import {
  DIURNAL_DAY_OPTIONS,
  HOUR_OPTIONS,
  VERIFICATION_DAY_OPTIONS,
  WIND_DAY_OPTIONS,
  appendWidgetToDashboard,
  type DashboardWidget,
  type WidgetDays,
  type WidgetHours,
} from '@/lib/dashboard-layout'
import { formatInteger } from '@/lib/format'
import {
  DEFAULT_COMPARE_CITIES,
  DEFAULT_DIURNAL_CITIES,
  resolveDefaultCities,
} from '@/lib/regions'

export type ClimateViewTab =
  | 'meteogram'
  | 'wind-rose'
  | 'diurnal'
  | 'comfort'
  | 'barometer'
  | 'solar'
  | 'range-bars'
  | 'ml-accuracy'

interface TabSpec {
  id: ClimateViewTab
  label: string
}

const VIEW_TABS: readonly TabSpec[] = [
  { id: 'meteogram', label: 'Meteograma' },
  { id: 'wind-rose', label: 'Rosa de vientos' },
  { id: 'diurnal', label: 'Ciclo diurno' },
  { id: 'comfort', label: 'Confort' },
  { id: 'barometer', label: 'Barómetro' },
  { id: 'solar', label: 'Reloj solar' },
  { id: 'range-bars', label: 'Comparativa' },
  { id: 'ml-accuracy', label: 'Acierto ML' },
]

function dayLabel(days: number): string {
  if (days === 1) return '24 h'
  if (days === 3) return '72 h'
  return `${days} d`
}

const DIURNAL_SEGMENTS: readonly SegmentedOption<WidgetDays>[] = DIURNAL_DAY_OPTIONS.map((value) => ({
  value,
  label: dayLabel(value),
}))

const WIND_SEGMENTS: readonly SegmentedOption<WidgetDays>[] = WIND_DAY_OPTIONS.map((value) => ({
  value,
  label: dayLabel(value),
}))

const ML_SEGMENTS: readonly SegmentedOption<WidgetDays>[] = VERIFICATION_DAY_OPTIONS.map((value) => ({
  value,
  label: `${value} d`,
}))

const HOUR_SEGMENTS: readonly SegmentedOption<WidgetHours>[] = HOUR_OPTIONS.map((value) => ({
  value,
  label: value === 168 ? '7 d' : `${value} h`,
}))

const METEOGRAM_HOUR_SEGMENTS: readonly SegmentedOption<WidgetHours>[] = (
  [24, 48, 72] as const
).map((value) => ({ value, label: `${value} h` }))

/**
 * Draggable 8-view meteorological modal hub on `/estaciones`.
 *
 * Uses `DraggableDialog` (CSS `translate` pointer-capture header drag, viewport
 * clamp, double-click recenter, corner resize, full keyboard/focus modal contract).
 * Each view tab mounts lazily so opening the dialog fires only the active tab's query.
 */
export function ClimateViewsDialog({
  city,
  defaultTab = 'meteogram',
}: {
  city: string
  defaultTab?: ClimateViewTab
}) {
  const [open, setOpen] = useState(false)
  const [activeTab, setActiveTab] = useState<ClimateViewTab>(defaultTab)
  const [hours, setHours] = useState<WidgetHours>(48)
  const [windDays, setWindDays] = useState<WidgetDays>(7)
  const [diurnalDays, setDiurnalDays] = useState<WidgetDays>(14)
  const [mlDays, setMlDays] = useState<WidgetDays>(30)
  const [diurnalCities, setDiurnalCities] = useState<string[] | undefined>(undefined)
  const [compareCities, setCompareCities] = useState<string[] | undefined>(undefined)
  const [pinFeedback, setPinFeedback] = useState<'idle' | 'added' | 'full'>('idle')

  const triggerRef = useRef<HTMLButtonElement>(null)
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([])
  const panelId = useId()

  useEffect(() => {
    if (pinFeedback === 'idle') return
    const timer = window.setTimeout(() => setPinFeedback('idle'), 2200)
    return () => window.clearTimeout(timer)
  }, [pinFeedback])

  const close = useCallback(() => setOpen(false), [])

  const onTabListKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      const targetIdx = tabRefs.current.findIndex((node) => node === event.target)
      const currentIdx =
        targetIdx >= 0 ? targetIdx : VIEW_TABS.findIndex((tab) => tab.id === activeTab)
      if (currentIdx < 0) return

      let nextIdx: number | null = null
      if (event.key === 'ArrowRight') nextIdx = (currentIdx + 1) % VIEW_TABS.length
      else if (event.key === 'ArrowLeft')
        nextIdx = (currentIdx - 1 + VIEW_TABS.length) % VIEW_TABS.length
      else if (event.key === 'Home') nextIdx = 0
      else if (event.key === 'End') nextIdx = VIEW_TABS.length - 1
      if (nextIdx === null) return

      event.preventDefault()
      setActiveTab(VIEW_TABS[nextIdx].id)
      tabRefs.current[nextIdx]?.focus()
    },
    [activeTab],
  )

  const activeTabMeta = VIEW_TABS.find((t) => t.id === activeTab) ?? VIEW_TABS[0]

  const subtitle = useMemo(() => {
    if (activeTab === 'meteogram' || activeTab === 'barometer') {
      return `${city} · ${activeTabMeta.label} · últimas ${hours} h`
    }
    if (activeTab === 'comfort') {
      return `${city} · ${activeTabMeta.label} · ${hours === 168 ? 'últimos 7 días' : `últimas ${hours} h`}`
    }
    if (activeTab === 'wind-rose') {
      return `${city} · ${activeTabMeta.label} · ${windDays === 1 ? 'últimas 24 h' : windDays === 3 ? 'últimas 72 h' : `últimos ${windDays} días`}`
    }
    if (activeTab === 'diurnal') {
      return `${city} · ${activeTabMeta.label} · ${diurnalDays === 1 ? 'últimas 24 h' : diurnalDays === 3 ? 'últimas 72 h' : `últimos ${diurnalDays} días`}`
    }
    if (activeTab === 'ml-accuracy') {
      return `Red nacional · ${activeTabMeta.label} · últimos ${mlDays} días`
    }
    if (activeTab === 'range-bars') {
      return `Comparativa nacional · últimas 24 h`
    }
    return `${city} · ${activeTabMeta.label}`
  }, [activeTab, activeTabMeta.label, city, hours, windDays, diurnalDays, mlDays])

  const handlePinToPanel = () => {
    let spec: Omit<DashboardWidget, 'id'>
    if (activeTab === 'meteogram') {
      spec = { type: 'meteogram', city, hours: hours === 168 ? 72 : hours, span: 2 }
    } else if (activeTab === 'wind-rose') {
      spec = { type: 'wind-rose', city, days: windDays, span: 1 }
    } else if (activeTab === 'diurnal') {
      spec = { type: 'diurnal', days: diurnalDays, cities: diurnalCities, span: 2 }
    } else if (activeTab === 'comfort') {
      spec = { type: 'comfort', city, hours, span: 1 }
    } else if (activeTab === 'barometer') {
      spec = { type: 'barometer', city, hours: hours === 168 ? 72 : hours, span: 1 }
    } else if (activeTab === 'solar') {
      spec = { type: 'solar', city, span: 1 }
    } else if (activeTab === 'range-bars') {
      spec = { type: 'range-bars', cities: compareCities, span: 2 }
    } else {
      spec = { type: 'ml-accuracy', days: mlDays, span: 2 }
    }

    const result = appendWidgetToDashboard(spec)
    setPinFeedback(result.added ? 'added' : 'full')
  }

  const windowControl = useMemo(() => {
    if (activeTab === 'meteogram' || activeTab === 'barometer') {
      const clamped: WidgetHours = hours === 168 ? 72 : hours
      return (
        <Segmented
          value={clamped}
          onChange={setHours}
          options={METEOGRAM_HOUR_SEGMENTS}
          label="Ventana horaria"
        />
      )
    }
    if (activeTab === 'comfort') {
      return (
        <Segmented
          value={hours}
          onChange={setHours}
          options={HOUR_SEGMENTS}
          label="Ventana de confort"
        />
      )
    }
    if (activeTab === 'wind-rose') {
      return (
        <Segmented
          value={windDays}
          onChange={setWindDays}
          options={WIND_SEGMENTS}
          label="Ventana de la rosa de los vientos"
        />
      )
    }
    if (activeTab === 'diurnal') {
      return (
        <Segmented
          value={diurnalDays}
          onChange={setDiurnalDays}
          options={DIURNAL_SEGMENTS}
          label="Ventana del ciclo diurno"
        />
      )
    }
    if (activeTab === 'ml-accuracy') {
      return (
        <Segmented
          value={mlDays}
          onChange={setMlDays}
          options={ML_SEGMENTS}
          label="Ventana de verificación"
        />
      )
    }
    return null
  }, [activeTab, hours, windDays, diurnalDays, mlDays])

  return (
    <>
      <Button
        ref={triggerRef}
        onClick={() => setOpen(true)}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
      >
        Clima
      </Button>

      <DraggableDialog
        id="station-views-dialog"
        open={open}
        onClose={close}
        title="Clima de la estación"
        subtitle={subtitle}
        closeLabel="Cerrar clima"
        panelId={panelId}
        backdropTestId="climate-dialog-backdrop"
        returnFocusRef={triggerRef}
        maxWidthClassName="max-w-5xl"
        resizable
        minSize={{ width: 520, height: 420 }}
        headerActions={
          <Button
            size="sm"
            variant="outline"
            onClick={handlePinToPanel}
            aria-live="polite"
            className="mr-1"
          >
            {pinFeedback === 'added' ? (
              <>
                <Check aria-hidden="true" className="h-3.5 w-3.5 text-ok" />
                Añadida al panel
              </>
            ) : pinFeedback === 'full' ? (
              'Panel lleno (12)'
            ) : (
              <>
                <Plus aria-hidden="true" className="h-3.5 w-3.5" />
                Añadir a Mi panel
              </>
            )}
          </Button>
        }
        toolbar={
          <div className="flex w-full flex-wrap items-center justify-between gap-2">
            <div
              role="tablist"
              aria-label="Vistas meteorológicas"
              onKeyDown={onTabListKeyDown}
              className="flex min-w-0 flex-wrap items-center gap-1"
            >
              {VIEW_TABS.map((tab, index) => {
                const selected = tab.id === activeTab
                return (
                  <button
                    key={tab.id}
                    ref={(node) => {
                      tabRefs.current[index] = node
                    }}
                    type="button"
                    role="tab"
                    tabIndex={selected ? 0 : -1}
                    aria-selected={selected}
                    onClick={() => setActiveTab(tab.id)}
                    className={cn(
                      'motion-ui min-h-8 shrink-0 cursor-pointer rounded-control border px-2 py-1 text-caption font-semibold whitespace-nowrap pointer-coarse:min-h-9',
                      'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                      selected
                        ? 'border-accent bg-accent-soft text-fg'
                        : 'border-transparent text-fg-2 hover:border-line hover:bg-panel-2 hover:text-fg',
                    )}
                  >
                    {tab.label}
                  </button>
                )
              })}
            </div>
            {windowControl ? <div className="ml-auto shrink-0">{windowControl}</div> : null}
          </div>
        }
      >
        {open ? (
          <ActiveClimateTabBody
            tab={activeTab}
            city={city}
            hours={hours}
            windDays={windDays}
            diurnalDays={diurnalDays}
            mlDays={mlDays}
            diurnalCities={diurnalCities}
            onDiurnalCitiesChange={setDiurnalCities}
            compareCities={compareCities}
            onCompareCitiesChange={setCompareCities}
          />
        ) : null}
      </DraggableDialog>
    </>
  )
}

interface ActiveTabProps {
  tab: ClimateViewTab
  city: string
  hours: WidgetHours
  windDays: WidgetDays
  diurnalDays: WidgetDays
  mlDays: WidgetDays
  diurnalCities: string[] | undefined
  onDiurnalCitiesChange: (cities: string[]) => void
  compareCities: string[] | undefined
  onCompareCitiesChange: (cities: string[]) => void
}

function ActiveClimateTabBody(props: ActiveTabProps) {
  switch (props.tab) {
    case 'meteogram':
      return <MeteogramTab city={props.city} hours={props.hours === 168 ? 72 : props.hours} />
    case 'wind-rose':
      return <WindRoseTab city={props.city} days={props.windDays} />
    case 'diurnal':
      return (
        <DiurnalTab
          city={props.city}
          days={props.diurnalDays}
          selectedCities={props.diurnalCities}
          onSelectedCitiesChange={props.onDiurnalCitiesChange}
        />
      )
    case 'comfort':
      return <ComfortTab city={props.city} hours={props.hours} />
    case 'barometer':
      return <BarometerTab city={props.city} hours={props.hours === 168 ? 72 : props.hours} />
    case 'solar':
      return <SolarTab city={props.city} />
    case 'range-bars':
      return (
        <RangeCompareTab
          anchorCity={props.city}
          selectedCities={props.compareCities}
          onSelectedCitiesChange={props.onCompareCitiesChange}
        />
      )
    case 'ml-accuracy':
      return <MlAccuracyTab days={props.mlDays} />
  }
}

function MeteogramTab({ city, hours }: { city: string; hours: number }) {
  const series = useStationSeries(city, hours)
  const predictions = useStationPredictions(city)
  const points = useMemo(
    () => series.data?.cities.find((entry) => entry.city === city)?.points ?? [],
    [series.data, city],
  )

  if (series.isLoading) return <LoadingBlock />
  if (series.isError) {
    return (
      <ErrorState
        title="No se pudo cargar el meteograma"
        description={series.error.message}
        action={
          <Button size="sm" onClick={() => series.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  if (!points.length) {
    return (
      <EmptyState
        icon={ChartLine}
        title="Sin observaciones recientes"
        description={`No hay lecturas de ${city} en las últimas ${hours} h.`}
      />
    )
  }
  return <MeteogramChart points={points} predictions={predictions.data ?? []} city={city} />
}

function WindRoseTab({ city, days }: { city: string; days: WidgetDays }) {
  const wind = useWindRoseView(city, days)

  if (wind.isLoading) return <LoadingBlock />
  if (wind.isError) {
    return (
      <ErrorState
        title="No se pudo cargar la rosa de los vientos"
        description={wind.error?.message}
        action={
          <Button size="sm" onClick={() => wind.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  if (!wind.model || wind.model.total === 0) {
    return (
      <EmptyState
        title="Sin datos de viento"
        description="Sin lecturas de dirección y velocidad en esta ventana."
      />
    )
  }
  return <WindRose model={wind.model} />
}

function DiurnalTab({
  city,
  days,
  selectedCities,
  onSelectedCitiesChange,
}: {
  city: string
  days: WidgetDays
  selectedCities: string[] | undefined
  onSelectedCitiesChange: (cities: string[]) => void
}) {
  const { data: cityList } = useCities()
  const coveredNames = useMemo(() => aemetCoveredNames(cityList ?? []), [cityList])
  const availableNames = useMemo(() => (cityList ?? []).map((c) => c.name), [cityList])

  const effectiveSelected = useMemo(() => {
    if (selectedCities && selectedCities.length > 0) return selectedCities
    const preferred = [city, ...DEFAULT_DIURNAL_CITIES]
    return resolveDefaultCities(availableNames, preferred, 5)
  }, [selectedCities, city, availableNames])

  const diurnal = useDiurnalView(days, effectiveSelected, cityList)

  const cells = useMemo(
    () =>
      diurnal.cells.filter((cell) => cityList === undefined || coveredNames.has(cell.city)),
    [diurnal.cells, cityList, coveredNames],
  )

  if (diurnal.isLoading) return <LoadingBlock />
  if (diurnal.isError) {
    return (
      <ErrorState
        title="No se pudo cargar el ciclo diurno"
        description={diurnal.error?.message}
        action={
          <Button size="sm" onClick={() => diurnal.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  if (!cells.length) {
    return (
      <EmptyState
        icon={ChartLine}
        title="Sin observaciones en la ventana"
        description={`Sin datos horarios en los últimos ${dayLabel(days)}.`}
      />
    )
  }

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="label">Ciclo diurno por estación</h3>
        <span className="nums text-caption text-fg-3">{formatInteger(cells.length)} celdas</span>
      </div>
      <DiurnalHeatmap
        cells={cells}
        selectedCities={effectiveSelected}
        onSelectedCitiesChange={onSelectedCitiesChange}
        cityRegistry={cityList}
      />
    </div>
  )
}

function ComfortTab({ city, hours }: { city: string; hours: number }) {
  const series = useStationSeries(city, hours)
  const points = useMemo(
    () => series.data?.cities.find((entry) => entry.city === city)?.points ?? [],
    [series.data, city],
  )

  if (series.isLoading) return <LoadingBlock />
  if (series.isError) {
    return (
      <ErrorState
        title="No se pudo cargar el confort térmico"
        description={series.error.message}
        action={
          <Button size="sm" onClick={() => series.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  return <ComfortChart points={points} city={city} />
}

function BarometerTab({ city, hours }: { city: string; hours: number }) {
  const series = useStationSeries(city, hours)
  const points = useMemo(
    () => series.data?.cities.find((entry) => entry.city === city)?.points ?? [],
    [series.data, city],
  )

  if (series.isLoading) return <LoadingBlock />
  if (series.isError) {
    return (
      <ErrorState
        title="No se pudo cargar el barómetro"
        description={series.error.message}
        action={
          <Button size="sm" onClick={() => series.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }
  return <BarometerGauge points={points} city={city} />
}

function SolarTab({ city }: { city: string }) {
  const { data: cityList, isLoading } = useCities()
  const entry = useMemo(() => (cityList ?? []).find((c) => c.name === city), [cityList, city])

  if (isLoading && !entry) return <LoadingBlock />
  if (!entry) {
    return (
      <EmptyState
        title="Coordenadas no disponibles"
        description={`No se encontraron coordenadas para ${city}.`}
      />
    )
  }
  return <SolarClock latitude={entry.latitude} longitude={entry.longitude} city={city} />
}

function RangeCompareTab({
  anchorCity,
  selectedCities,
  onSelectedCitiesChange,
}: {
  anchorCity: string
  selectedCities: string[] | undefined
  onSelectedCitiesChange: (cities: string[]) => void
}) {
  const { data: cityList } = useCities()
  const availableNames = useMemo(() => (cityList ?? []).map((c) => c.name), [cityList])
  const activeCities = useMemo(() => {
    if (selectedCities && selectedCities.length >= 2) return selectedCities.slice(0, 6)
    return resolveDefaultCities(availableNames, [anchorCity, ...DEFAULT_COMPARE_CITIES], 5)
  }, [selectedCities, availableNames, anchorCity])

  const series = useMultiStationSeries(activeCities, 24, [
    'temperature',
    'wind_speed',
    'precipitation',
    'weather_code',
    'is_day',
  ])
  const mapStations = useMapStationsLive(activeCities.length > 0)

  const rows = useMemo(
    () => buildRangeCompareRows(series.data?.cities ?? [], mapStations.data),
    [series.data, mapStations.data],
  )

  if (series.isLoading) return <LoadingBlock />
  if (series.isError) {
    return (
      <ErrorState
        title="No se pudo cargar la comparativa"
        description={series.error.message}
        action={
          <Button size="sm" onClick={() => series.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }

  return (
    <RangeCompareChart
      rows={rows}
      availableCities={availableNames}
      selectedCities={activeCities}
      onSelectedCitiesChange={onSelectedCitiesChange}
    />
  )
}

function MlAccuracyTab({ days }: { days: WidgetDays }) {
  const verification = useModelsVerificationSummary(days)
  const needsFallback =
    !verification.isLoading &&
    (!verification.data ||
      (verification.data.horizons.length === 0 && (verification.data.overall?.n ?? 0) === 0))
  const benchmark = useBenchmarkAccuracySummary(needsFallback)

  if (verification.isLoading) return <LoadingBlock />
  if (verification.isError && !benchmark.data) {
    return (
      <ErrorState
        title="No se pudo cargar el acierto de modelos"
        description={verification.error.message}
        action={
          <Button size="sm" onClick={() => verification.refetch()}>
            Reintentar
          </Button>
        }
      />
    )
  }

  return (
    <ModelAccuracyWidget
      verification={verification.data}
      benchmark={benchmark.data}
      days={days}
    />
  )
}
