import { ChevronDown, ChevronUp, Droplets, Wind } from 'lucide-react'
import { useId, useMemo, useState } from 'react'

import type { CitySeries, StationCollection } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatInteger,
  formatNumber,
  formatPercent,
  formatTemperature,
  formatWind,
  isNum,
  temperatureUnit,
} from '@/lib/format'
import { RAMP_STEPS, rampDomain, rampToken } from '@/lib/ramps'
import { convertTemperatureDelta } from '@/lib/regions'
import { describeWeather, toneClass } from '@/lib/weather'

export interface RangeCompareRowInput {
  city: string
  minTemp: number | null
  currentTemp: number | null
  maxTemp: number | null
  windSpeed: number | null
  precipitation: number | null
  /** Calibrated ML rain probability in [0, 1], or null if unavailable. */
  rainProbability: number | null
  weatherCode: number | null
  isDay: 0 | 1 | null
}

export type RangeCompareSort = 'current' | 'max' | 'min' | 'swing'

export interface RangeCompareChartProps {
  rows: readonly RangeCompareRowInput[]
  availableCities?: readonly string[]
  selectedCities?: readonly string[]
  onSelectedCitiesChange?: (cities: string[]) => void
  className?: string
}

const MIN_COMPARE_CITIES = 2
const MAX_COMPARE_CITIES = 6

/** Build aligned 24h comparison rows from bulk `/weather/series` + cached `/map/stations`. */
export function buildRangeCompareRows(
  seriesList: readonly CitySeries[],
  mapStations?: StationCollection | null,
): RangeCompareRowInput[] {
  const mapByCity = new Map<string, StationCollection['features'][number]['properties']>()
  for (const feature of mapStations?.features ?? []) {
    mapByCity.set(feature.properties.city, feature.properties)
  }

  return seriesList.map((entry) => {
    let minTemp: number | null = null
    let maxTemp: number | null = null
    let latest = entry.points[entry.points.length - 1]
    let latestTs = -Infinity

    for (const pt of entry.points) {
      const ts = new Date(pt.observed_at).getTime()
      if (Number.isFinite(ts) && ts >= latestTs) {
        latestTs = ts
        latest = pt
      }
      if (isNum(pt.temperature)) {
        minTemp = minTemp === null ? pt.temperature : Math.min(minTemp, pt.temperature)
        maxTemp = maxTemp === null ? pt.temperature : Math.max(maxTemp, pt.temperature)
      }
    }

    const liveProps = mapByCity.get(entry.city)
    const currentTemp = latest?.temperature ?? liveProps?.temperature ?? null
    if (isNum(currentTemp)) {
      minTemp = minTemp === null ? currentTemp : Math.min(minTemp, currentTemp)
      maxTemp = maxTemp === null ? currentTemp : Math.max(maxTemp, currentTemp)
    }

    const rawRainProb = liveProps?.predicted_rain
    const rainProbability = isNum(rawRainProb) ? clamp(rawRainProb, 0, 1) : null

    return {
      city: entry.city,
      minTemp,
      currentTemp,
      maxTemp,
      windSpeed: latest?.wind_speed ?? liveProps?.wind_speed ?? null,
      precipitation: latest?.precipitation ?? liveProps?.precipitation ?? null,
      rainProbability,
      weatherCode: latest?.weather_code ?? liveProps?.weather_code ?? null,
      isDay: latest?.is_day ?? liveProps?.is_day ?? null,
    }
  })
}

/**
 * Comparative Temperature Range Bars (Apple Weather inspired):
 * Aligns 2–6 Spanish stations on one shared national thermal scale using discrete
 * stepped `--temp-1..7` segments (zero gradients) plus current pip, rain % & wind.
 */
export function RangeCompareChart({
  rows,
  availableCities,
  selectedCities,
  onSelectedCitiesChange,
  className,
}: RangeCompareChartProps) {
  const { units } = usePreferences()
  const clipBaseId = useId()
  const [sortBy, setSortBy] = useState<RangeCompareSort>('current')
  const [pickerOpen, setPickerOpen] = useState(false)
  const [limitHint, setLimitHint] = useState<string | null>(null)
  const [activeCity, setActiveCity] = useState<string | null>(null)

  const unit = temperatureUnit(units)
  const rampDom = rampDomain('temp')

  const sortedRows = useMemo(() => {
    const list = [...rows]
    list.sort((a, b) => {
      if (sortBy === 'max') return (b.maxTemp ?? -Infinity) - (a.maxTemp ?? -Infinity)
      if (sortBy === 'min') return (a.minTemp ?? Infinity) - (b.minTemp ?? Infinity)
      if (sortBy === 'swing') {
        const swingA = isNum(a.maxTemp) && isNum(a.minTemp) ? a.maxTemp - a.minTemp : -1
        const swingB = isNum(b.maxTemp) && isNum(b.minTemp) ? b.maxTemp - b.minTemp : -1
        return swingB - swingA
      }
      return (b.currentTemp ?? -Infinity) - (a.currentTemp ?? -Infinity)
    })
    return list
  }, [rows, sortBy])

  const domain = useMemo<[number, number]>(() => {
    let min = Infinity
    let max = -Infinity
    for (const row of rows) {
      if (isNum(row.minTemp) && row.minTemp < min) min = row.minTemp
      if (isNum(row.maxTemp) && row.maxTemp > max) max = row.maxTemp
      if (isNum(row.currentTemp)) {
        if (row.currentTemp < min) min = row.currentTemp
        if (row.currentTemp > max) max = row.currentTemp
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 30]
    const low = Math.floor(min - 1)
    const high = Math.ceil(max + 1)
    return [low, high <= low ? low + 4 : high]
  }, [rows])

  const activeRow =
    (activeCity ? sortedRows.find((r) => r.city === activeCity) : null) ?? sortedRows[0] ?? null

  const currentSelected = selectedCities?.length
    ? [...selectedCities]
    : rows.map((r) => r.city)

  const handleToggleStation = (name: string) => {
    if (!onSelectedCitiesChange) return
    const exists = currentSelected.includes(name)
    if (exists) {
      if (currentSelected.length <= MIN_COMPARE_CITIES) {
        setLimitHint(`Elige al menos ${MIN_COMPARE_CITIES} estaciones para comparar.`)
        return
      }
      setLimitHint(null)
      onSelectedCitiesChange(currentSelected.filter((item) => item !== name))
    } else {
      if (currentSelected.length >= MAX_COMPARE_CITIES) {
        setLimitHint(`Máximo ${MAX_COMPARE_CITIES} estaciones en paralelo. Quita una para añadir otra.`)
        return
      }
      setLimitHint(null)
      onSelectedCitiesChange([...currentSelected, name])
    }
  }

  const showPicker = Boolean(onSelectedCitiesChange) && (availableCities?.length ?? 0) > 2
  const span = Math.max(1, domain[1] - domain[0])

  if (sortedRows.length === 0) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin estaciones seleccionadas para comparar rangos térmicos.
      </p>
    )
  }

  const pct = (c: number) => clamp(((c - domain[0]) / span) * 100, 0, 100)

  return (
    <div className={cn('@container min-w-0 space-y-3', className)}>
      {/* Controls bar: sort + station picker */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="group"
          aria-label="Ordenar comparativa"
          className="inline-flex items-center gap-0.5 rounded-control border border-line bg-panel p-0.5"
        >
          {(
            [
              ['current', 'Actual'],
              ['max', 'Máxima'],
              ['min', 'Mínima'],
              ['swing', 'Oscilación'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-pressed={sortBy === key}
              onClick={() => setSortBy(key)}
              className={cn(
                'min-h-7 cursor-pointer rounded-chip px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11',
                sortBy === key ? 'bg-panel-2 text-fg' : 'text-fg-3 hover:text-fg',
              )}
            >
              {label}
            </button>
          ))}
        </div>

        {showPicker && availableCities ? (
          <button
            type="button"
            aria-expanded={pickerOpen}
            onClick={() => setPickerOpen((open) => !open)}
            className="motion-ui inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-control border border-line bg-panel px-2.5 py-0.5 text-caption font-medium text-fg-2 hover:border-line-strong hover:text-fg pointer-coarse:min-h-11"
          >
            <span className="nums">{formatInteger(currentSelected.length)}/6</span>
            <span>Elegir estaciones</span>
            {pickerOpen ? (
              <ChevronUp aria-hidden="true" className="h-3.5 w-3.5" />
            ) : (
              <ChevronDown aria-hidden="true" className="h-3.5 w-3.5" />
            )}
          </button>
        ) : null}
      </div>

      {pickerOpen && availableCities ? (
        <div className="space-y-1.5 rounded-control border border-line bg-panel-2/40 p-2.5">
          <div role="group" aria-label="Estaciones a comparar" className="flex flex-wrap gap-1">
            {availableCities.map((cityName) => {
              const selected = currentSelected.includes(cityName)
              return (
                <button
                  key={cityName}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => handleToggleStation(cityName)}
                  className={cn(
                    'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11 pointer-coarse:px-2.5',
                    selected
                      ? 'border-accent bg-accent-soft text-fg'
                      : 'border-line bg-panel text-fg-3 hover:border-line-strong hover:text-fg',
                  )}
                >
                  {cityName}
                </button>
              )
            })}
          </div>
          {limitHint ? (
            <p role="status" className="text-caption text-warn">
              {limitHint}
            </p>
          ) : null}
        </div>
      ) : null}

      {/* Shared national scale header */}
      <div className="flex min-w-0 items-center gap-2 px-2 text-caption text-fg-3 @[30rem]:gap-2.5">
        <span className="w-24 shrink-0 @[30rem]:w-28">Estación</span>
        <span className="nums w-10 shrink-0 text-right">Mín</span>
        <div className="nums flex min-w-0 flex-1 items-center justify-between gap-1">
          <span>{formatTemperature(domain[0], units, 0)}</span>
          <span className="truncate text-fg-3">Escala compartida ({unit})</span>
          <span>{formatTemperature(domain[1], units, 0)}</span>
        </div>
        <span className="nums w-10 shrink-0">Máx</span>
        <span className="w-14 shrink-0 text-right">Lluvia</span>
        <span className="hidden w-20 shrink-0 whitespace-nowrap text-right @[30rem]:inline">
          Viento
        </span>
      </div>

      {/* Comparative rows */}
      <ul aria-label="Rangos térmicos comparativos" className="space-y-1.5">
        {sortedRows.map((row, idx) => {
          const weather = describeWeather(row.weatherCode, row.isDay)
          const Icon = weather.icon
          const leftPct = isNum(row.minTemp) ? pct(row.minTemp) : 0
          const rightPct = isNum(row.maxTemp) ? pct(row.maxTemp) : leftPct
          const barWidthPct = Math.max(3, rightPct - leftPct)
          const currentPct = isNum(row.currentTemp) ? pct(row.currentTemp) : null
          const isSelected = activeRow?.city === row.city
          const clipId = `${clipBaseId}-clip-${idx}`
          const rainPct = isNum(row.rainProbability) ? row.rainProbability * 100 : null

          return (
            <li key={row.city}>
              <button
                type="button"
                aria-pressed={isSelected}
                onMouseEnter={() => setActiveCity(row.city)}
                onFocus={() => setActiveCity(row.city)}
                onClick={() => setActiveCity(row.city)}
                className={cn(
                  'motion-ui flex min-h-10 w-full min-w-0 cursor-pointer items-center gap-2 rounded-control border px-2 py-1.5 text-left @[30rem]:gap-2.5 pointer-coarse:min-h-11',
                  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                  isSelected
                    ? 'border-accent bg-panel-2/70'
                    : 'border-line bg-panel hover:border-line-strong hover:bg-panel-2/40',
                )}
              >
                <span className="flex w-24 shrink-0 items-center gap-1.5 truncate @[30rem]:w-28">
                  <Icon
                    aria-hidden="true"
                    className={cn('h-4 w-4 shrink-0', toneClass[weather.tone])}
                  />
                  <span className="truncate text-label font-medium text-fg">{row.city}</span>
                </span>

                <span className="nums w-10 shrink-0 text-right text-caption text-fg-3">
                  {formatTemperature(row.minTemp, units, 1)}
                </span>

                {/* Discrete stepped thermal range track + current temperature pip */}
                <span className="relative block h-2.5 min-w-8 flex-1 rounded-chip bg-panel-2">
                  <svg
                    aria-hidden="true"
                    viewBox="0 0 200 10"
                    preserveAspectRatio="none"
                    className="block h-full w-full overflow-hidden rounded-chip"
                  >
                    <defs>
                      <clipPath id={clipId}>
                        <rect
                          x={(leftPct / 100) * 200}
                          y={0}
                          width={(barWidthPct / 100) * 200}
                          height={10}
                          rx={2}
                        />
                      </clipPath>
                    </defs>
                    <g clipPath={`url(#${clipId})`}>
                      {Array.from({ length: RAMP_STEPS.temp }, (_, step) => {
                        const stepMinC =
                          rampDom[0] + ((rampDom[1] - rampDom[0]) * step) / RAMP_STEPS.temp
                        const stepMaxC =
                          rampDom[0] + ((rampDom[1] - rampDom[0]) * (step + 1)) / RAMP_STEPS.temp
                        const x1 = ((stepMinC - domain[0]) / span) * 200
                        const x2 = ((stepMaxC - domain[0]) / span) * 200
                        if (x2 <= 0 || x1 >= 200) return null
                        const cx1 = Math.max(0, x1)
                        const cx2 = Math.min(200, x2)
                        return (
                          <rect
                            key={step}
                            x={cx1}
                            y={0}
                            width={Math.max(1, cx2 - cx1 + 0.5)}
                            height={10}
                            fill={rampToken('temp', step)}
                          />
                        )
                      })}
                    </g>
                  </svg>

                  {currentPct !== null ? (
                    <span
                      aria-hidden="true"
                      style={{ left: `${currentPct}%` }}
                      className="pointer-events-none absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-fg ring-2 ring-panel"
                    />
                  ) : null}
                </span>

                <span className="nums w-10 shrink-0 text-caption font-semibold text-fg">
                  {formatTemperature(row.maxTemp, units, 1)}
                </span>

                <span className="nums flex w-14 shrink-0 justify-end">
                  {rainPct !== null && rainPct >= 10 ? (
                    <Badge tone="neutral" dense className="border-rain-4/35 text-rain-4">
                      <Droplets aria-hidden="true" className="h-3 w-3" />
                      {formatPercent(rainPct, 0)}
                    </Badge>
                  ) : rainPct !== null ? (
                    <span className="text-caption text-fg-3">{formatPercent(rainPct, 0)}</span>
                  ) : (
                    <span className="text-caption text-fg-3">Seco</span>
                  )}
                </span>

                <span className="nums hidden w-20 shrink-0 items-center justify-end gap-1 whitespace-nowrap text-caption text-fg-2 @[30rem]:inline-flex">
                  <Wind aria-hidden="true" className="h-3 w-3 shrink-0 text-fg-3" />
                  {isNum(row.windSpeed) ? formatWind(row.windSpeed, units) : EMPTY}
                </span>
              </button>
            </li>
          )
        })}
      </ul>

      {/* Interactive comparison readout */}
      {activeRow ? (
        <div
          data-testid="range-bars-readout"
          aria-live="polite"
          className="nums flex flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
        >
          <span className="font-semibold text-fg">{activeRow.city}</span>
          <span className="flex flex-wrap items-center gap-x-3 gap-y-0.5 text-fg-2">
            <span>Mín {formatTemperature(activeRow.minTemp, units)}</span>
            <span className="font-semibold text-fg">
              Ahora {formatTemperature(activeRow.currentTemp, units)}
            </span>
            <span>Máx {formatTemperature(activeRow.maxTemp, units)}</span>
            {isNum(activeRow.maxTemp) && isNum(activeRow.minTemp) ? (
              <span>
                Δ{' '}
                {formatNumber(
                  convertTemperatureDelta(activeRow.maxTemp - activeRow.minTemp, units),
                  1,
                )}
                °
              </span>
            ) : null}
            {isNum(activeRow.rainProbability) ? (
              <span className="text-rain-4">
                Prob. lluvia {formatPercent(activeRow.rainProbability * 100, 0)}
              </span>
            ) : null}
            <span>Viento {formatWind(activeRow.windSpeed, units)}</span>
          </span>
        </div>
      ) : null}
    </div>
  )
}
