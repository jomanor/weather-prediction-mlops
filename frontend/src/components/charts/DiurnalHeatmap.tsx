import { ChevronDown, ChevronUp } from 'lucide-react'
import { useMemo, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'

import type { City, DiurnalCell } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { HOURS, buildDiurnalMatrix } from '@/lib/analytics'
import { cn } from '@/lib/cn'
import {
  convertTemperature,
  formatInteger,
  formatNumber,
  isNum,
  temperatureUnit,
} from '@/lib/format'
import { RAMP_STEPS, rampColor, rampDomain, rampToken } from '@/lib/ramps'
import {
  REGION_PRESETS,
  citiesForRegion,
  convertTemperatureDelta,
  enrichDiurnalRows,
  type GeoCity,
  type RegionPresetId,
} from '@/lib/regions'

interface CellCoord {
  row: number
  hour: number
}

export type DiurnalSortMode = 'registry' | 'amplitude' | 'warmest'

export interface DiurnalHeatmapProps {
  cells: readonly DiurnalCell[]
  /** Optional controlled city subset; omit to render every city present in `cells`. */
  selectedCities?: readonly string[]
  onSelectedCitiesChange?: (cities: string[]) => void
  /** Optional station registry for dynamic coordinate-based region presets. */
  cityRegistry?: readonly City[]
  defaultSort?: DiurnalSortMode
  className?: string
}

function formatHour(hour: number): string {
  return `${String(hour).padStart(2, '0')}:00`
}

function formatHourShort(hour: number): string {
  return `${String(hour).padStart(2, '0')}h`
}

function setsEqual(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false
  const setA = new Set(a)
  for (const item of b) {
    if (!setA.has(item)) return false
  }
  return true
}

/**
 * Diurnal heatmap: one row per station, one column per local hour, plus
 * diurnal thermal swing (`Δ día/noche`), warmest/coolest hour callouts, and an
 * interactive city multi-selector with dynamic Spanish geographic presets.
 */
export function DiurnalHeatmap({
  cells,
  selectedCities,
  onSelectedCitiesChange,
  cityRegistry,
  defaultSort = 'registry',
  className,
}: DiurnalHeatmapProps) {
  const { units } = usePreferences()
  const unit = temperatureUnit(units)
  const domain = rampDomain('temp')
  const show = (celsius: number) => convertTemperature(celsius, units)
  const showDelta = (deltaC: number) => convertTemperatureDelta(deltaC, units)

  const [sortMode, setSortMode] = useState<DiurnalSortMode>(defaultSort)
  const [chipsOpen, setChipsOpen] = useState(false)
  const [minOneHint, setMinOneHint] = useState(false)
  const [hovered, setHovered] = useState<CellCoord | null>(null)
  const [focused, setFocused] = useState<CellCoord | null>(null)
  const [pinned, setPinned] = useState<CellCoord | null>(null)
  const [focusCoord, setFocusCoord] = useState<CellCoord>({ row: 0, hour: 0 })
  const buttonRefs = useRef<Map<string, HTMLButtonElement>>(new Map())

  const fullMatrix = useMemo(() => buildDiurnalMatrix(cells), [cells])

  const effectiveRegistry: GeoCity[] = useMemo(() => {
    if (cityRegistry && cityRegistry.length > 0) return [...cityRegistry]
    return fullMatrix.cities.map((name) => ({ name, latitude: 40.42, longitude: -3.7 }))
  }, [cityRegistry, fullMatrix.cities])

  const availableNames = useMemo(
    () =>
      effectiveRegistry
        .map((city) => city.name)
        .sort((a, b) => a.localeCompare(b, 'es', { sensitivity: 'base' })),
    [effectiveRegistry],
  )

  const activeSelection = useMemo(() => {
    if (!selectedCities || selectedCities.length === 0) return null
    return new Set(selectedCities)
  }, [selectedCities])

  const filteredCells = useMemo(() => {
    if (!activeSelection) return cells
    const matching = cells.filter((cell) => activeSelection.has(cell.city))
    return matching.length > 0 ? matching : cells
  }, [cells, activeSelection])

  const matrix = useMemo(() => buildDiurnalMatrix(filteredCells), [filteredCells])
  const enrichedRows = useMemo(() => {
    const base = enrichDiurnalRows(matrix.rows)
    if (sortMode === 'amplitude') {
      return [...base].sort((a, b) => (b.amplitude ?? -1) - (a.amplitude ?? -1))
    }
    if (sortMode === 'warmest') {
      return [...base].sort((a, b) => (b.maxTemp ?? -Infinity) - (a.maxTemp ?? -Infinity))
    }
    return base
  }, [matrix.rows, sortMode])

  const presetCounts = useMemo(() => {
    const counts = new Map<RegionPresetId, string[]>()
    for (const preset of REGION_PRESETS) {
      counts.set(preset.id, citiesForRegion(preset.id, effectiveRegistry))
    }
    return counts
  }, [effectiveRegistry])

  if (!enrichedRows.length) return null

  const rowCount = enrichedRows.length
  const safeFocus: CellCoord = {
    row: Math.min(focusCoord.row, rowCount - 1),
    hour: Math.min(focusCoord.hour, HOURS.length - 1),
  }

  const rawActive = hovered ?? focused ?? pinned
  const active =
    rawActive && rawActive.row < rowCount && rawActive.hour < HOURS.length ? rawActive : null
  const activeRow = active ? enrichedRows[active.row] : null
  const activeValue = active && activeRow ? activeRow.values[active.hour] : null
  const activeCount = active && activeRow ? activeRow.counts[active.hour] : 0

  const currentSelectedList = selectedCities?.length ? [...selectedCities] : matrix.cities

  const handlePreset = (presetId: RegionPresetId) => {
    if (!onSelectedCitiesChange) return
    const next = presetCounts.get(presetId) ?? []
    if (next.length === 0) return
    setMinOneHint(false)
    onSelectedCitiesChange(next)
  }

  const handleToggleCity = (cityName: string) => {
    if (!onSelectedCitiesChange) return
    const exists = currentSelectedList.includes(cityName)
    if (exists) {
      if (currentSelectedList.length <= 1) {
        setMinOneHint(true)
        return
      }
      setMinOneHint(false)
      onSelectedCitiesChange(currentSelectedList.filter((name) => name !== cityName))
    } else {
      setMinOneHint(false)
      onSelectedCitiesChange([...currentSelectedList, cityName])
    }
  }

  const focusCell = (next: CellCoord) => {
    setFocusCoord(next)
    setFocused(next)
    buttonRefs.current.get(`${next.row}:${next.hour}`)?.focus()
  }

  const onCellKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>, row: number, hour: number) => {
    let next: CellCoord | null = null
    if (event.key === 'ArrowRight') next = { row, hour: (hour + 1) % HOURS.length }
    else if (event.key === 'ArrowLeft')
      next = { row, hour: (hour - 1 + HOURS.length) % HOURS.length }
    else if (event.key === 'ArrowDown') next = { row: (row + 1) % rowCount, hour }
    else if (event.key === 'ArrowUp') next = { row: (row - 1 + rowCount) % rowCount, hour }
    else if (event.key === 'Home') next = { row, hour: 0 }
    else if (event.key === 'End') next = { row, hour: HOURS.length - 1 }
    if (!next) return
    event.preventDefault()
    focusCell(next)
  }

  const showSelector = Boolean(onSelectedCitiesChange) && availableNames.length > 1

  return (
    <div className={cn('min-w-0 max-w-full space-y-3', className)}>
      {showSelector ? (
        <div
          data-testid="diurnal-city-selector"
          className="space-y-2 rounded-control border border-line bg-panel-2/40 p-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label="Regiones de España"
              className="flex flex-wrap items-center gap-1"
            >
              {REGION_PRESETS.map((preset) => {
                const presetCities = presetCounts.get(preset.id) ?? []
                const isEmptyPreset = presetCities.length === 0
                const isActivePreset =
                  !isEmptyPreset && setsEqual(currentSelectedList, presetCities)
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isEmptyPreset}
                    aria-pressed={isActivePreset}
                    title={
                      isEmptyPreset
                        ? `Sin estaciones activas en ${preset.label}`
                        : `${preset.label} (${presetCities.length})`
                    }
                    onClick={() => handlePreset(preset.id)}
                    className={cn(
                      'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11 pointer-coarse:px-2.5',
                      'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                      'disabled:pointer-events-none disabled:opacity-45',
                      isActivePreset
                        ? 'border-accent bg-accent-soft text-fg'
                        : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                    )}
                  >
                    {preset.label}
                    {isEmptyPreset ? ' (0)' : null}
                  </button>
                )
              })}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div
                role="group"
                aria-label="Ordenar estaciones"
                className="inline-flex items-center gap-0.5 rounded-control border border-line bg-panel p-0.5"
              >
                {(
                  [
                    ['registry', 'Red'],
                    ['amplitude', 'Δ día/noche'],
                    ['warmest', 'Máx.'],
                  ] as const
                ).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={sortMode === mode}
                    onClick={() => setSortMode(mode)}
                    className={cn(
                      'min-h-6 cursor-pointer rounded-chip px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11',
                      sortMode === mode
                        ? 'bg-panel-2 text-fg'
                        : 'text-fg-3 hover:text-fg',
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                aria-expanded={chipsOpen}
                onClick={() => setChipsOpen((open) => !open)}
                className="motion-ui inline-flex min-h-7 cursor-pointer items-center gap-1 rounded-control border border-line bg-panel px-2 py-0.5 text-caption font-medium text-fg-2 hover:border-line-strong hover:text-fg pointer-coarse:min-h-11"
              >
                <span className="nums">
                  {formatInteger(enrichedRows.length)} de {formatInteger(availableNames.length)}
                </span>
                <span>Elegir ciudades</span>
                {chipsOpen ? (
                  <ChevronUp aria-hidden="true" className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown aria-hidden="true" className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>

          {chipsOpen ? (
            <div className="space-y-1.5 border-t border-line pt-2">
              <div
                role="group"
                aria-label="Selección de estaciones"
                className="flex flex-wrap gap-1"
              >
                {availableNames.map((cityName) => {
                  const selected = currentSelectedList.includes(cityName)
                  return (
                    <button
                      key={cityName}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleToggleCity(cityName)}
                      className={cn(
                        'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11 pointer-coarse:px-2.5',
                        'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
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
              {minOneHint ? (
                <p role="status" className="text-caption text-warn">
                  Mantén al menos una estación activa en el ciclo diurno.
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Fixed-height active cell readout bar: works identically on mouse hover,
          touch tap and keyboard arrow navigation with zero layout shift. */}
      <div
        data-testid="diurnal-readout"
        aria-live="polite"
        className="flex min-h-9 flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-control border border-line bg-panel-2 px-3 py-1.5 text-caption"
      >
        {active && activeRow ? (
          <>
            <span className="flex min-w-0 items-center gap-2">
              <span
                aria-hidden="true"
                className="inline-block h-2.5 w-2.5 shrink-0 rounded-chip border border-line-strong"
                style={{
                  background: isNum(activeValue)
                    ? rampColor('temp', activeValue, domain)
                    : 'var(--panel)',
                }}
              />
              <span className="truncate font-semibold text-fg">{activeRow.city}</span>
              <span className="nums text-fg-2">{formatHour(active.hour)}</span>
            </span>
            <span className="nums flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-fg">
              <span className="font-semibold">
                {isNum(activeValue)
                  ? `${formatNumber(show(activeValue), 1)} ${unit}`
                  : 'Sin datos'}
              </span>
              {isNum(activeValue) && activeCount > 0 ? (
                <span className="text-fg-3">n = {formatInteger(activeCount)}</span>
              ) : null}
              {isNum(activeRow.amplitude) ? (
                <span className="text-fg-2">
                  Δ {formatNumber(showDelta(activeRow.amplitude), 1)}°
                  {activeRow.coolestHour !== null && activeRow.warmestHour !== null
                    ? ` · Mín ${formatHourShort(activeRow.coolestHour)} · Máx ${formatHourShort(activeRow.warmestHour)}`
                    : ''}
                </span>
              ) : null}
            </span>
          </>
        ) : (
          <span className="text-fg-3">
            Selecciona una celda para ver su media y oscilación ({unit}).
          </span>
        )}
      </div>

      {/* Responsive 24-hour matrix: fits 100% of its card width with zero
          horizontal scrollbar via table-fixed + container-aware summary col. */}
      <div
        role="region"
        aria-label={`Tabla de ciclo diurno en ${unit}`}
        className="@container min-w-0 max-w-full overflow-x-auto overscroll-contain pb-1"
      >
        <table
          className="relative w-full table-fixed border-separate border-spacing-x-[1px] border-spacing-y-[2px] text-caption sm:border-spacing-[2px]"
          onMouseLeave={() => setHovered(null)}
        >
          <caption className="sr-only">
            {`Temperatura media por estación y hora local, en ${unit}`}
          </caption>
          <thead>
            <tr>
              <th
                scope="col"
                className="label w-20 bg-panel py-1 pr-2 text-left font-normal sm:w-24 sm:pr-3"
              >
                Estación
              </th>
              {HOURS.map((hour) => (
                <th
                  key={hour}
                  scope="col"
                  aria-label={formatHour(hour)}
                  className="label nums py-1 text-center leading-none font-normal"
                >
                  {hour % 3 === 0 ? hour : ''}
                </th>
              ))}
              <th
                scope="col"
                className="label hidden w-[7.75rem] whitespace-nowrap py-1 pl-2 text-right font-normal @[38rem]:table-cell"
              >
                Mín / Máx
              </th>
              <th
                scope="col"
                className="label w-[5rem] whitespace-nowrap py-1 pl-1.5 text-right font-normal"
              >
                Δ día/noche
              </th>
            </tr>
          </thead>
          <tbody>
            {enrichedRows.map((row, rowIndex) => (
              <tr key={row.city}>
                <th
                  scope="row"
                  title={row.city}
                  className="truncate bg-panel py-0.5 pr-2 text-left font-medium text-fg-2 sm:pr-3"
                >
                  {row.city}
                </th>
                {row.values.map((value, hour) => {
                  const isActive = active?.row === rowIndex && active?.hour === hour
                  const isTabStop = safeFocus.row === rowIndex && safeFocus.hour === hour
                  const isWarmest = row.warmestHour === hour && isNum(row.amplitude)
                  const isCoolest = row.coolestHour === hour && isNum(row.amplitude)
                  const cellLabel = isNum(value)
                    ? `${row.city} ${formatHour(hour)}, ${formatNumber(show(value), 1)} ${unit}`
                    : `${row.city} ${formatHour(hour)}, sin datos`

                  return (
                    <td key={hour} className="p-0 align-middle">
                      <button
                        ref={(node) => {
                          const key = `${rowIndex}:${hour}`
                          if (node) buttonRefs.current.set(key, node)
                          else buttonRefs.current.delete(key)
                        }}
                        type="button"
                        tabIndex={isTabStop ? 0 : -1}
                        aria-label={cellLabel}
                        aria-pressed={pinned?.row === rowIndex && pinned?.hour === hour}
                        title={cellLabel}
                        onMouseEnter={() => setHovered({ row: rowIndex, hour })}
                        onFocus={() => {
                          setFocusCoord({ row: rowIndex, hour })
                          setFocused({ row: rowIndex, hour })
                        }}
                        onBlur={() =>
                          setFocused((current) =>
                            current?.row === rowIndex && current?.hour === hour ? null : current,
                          )
                        }
                        onClick={() => {
                          setFocusCoord({ row: rowIndex, hour })
                          setPinned((current) =>
                            current?.row === rowIndex && current?.hour === hour
                              ? null
                              : { row: rowIndex, hour },
                          )
                        }}
                        onKeyDown={(event) => onCellKeyDown(event, rowIndex, hour)}
                        className={cn(
                          'relative block h-5 w-full min-w-0 cursor-pointer rounded-chip focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                          isActive && 'ring-1 ring-fg ring-offset-1 ring-offset-panel',
                        )}
                        style={{
                          background: isNum(value)
                            ? rampColor('temp', value, domain)
                            : 'var(--panel-2)',
                        }}
                      >
                        {isWarmest ? (
                          <span
                            aria-hidden="true"
                            className="pointer-events-none absolute top-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-fg"
                          />
                        ) : null}
                        {isCoolest ? (
                          <span
                            aria-hidden="true"
                            className="pointer-events-none absolute bottom-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-rain-5"
                          />
                        ) : null}
                      </button>
                    </td>
                  )
                })}
                <td className="nums hidden truncate whitespace-nowrap pl-2 text-right text-caption text-fg-3 @[38rem]:table-cell">
                  {row.coolestHour !== null &&
                  row.warmestHour !== null &&
                  isNum(row.minTemp) &&
                  isNum(row.maxTemp) ? (
                    <span>
                      {formatHourShort(row.coolestHour)} {formatNumber(show(row.minTemp), 1)}° ·{' '}
                      {formatHourShort(row.warmestHour)} {formatNumber(show(row.maxTemp), 1)}°
                    </span>
                  ) : (
                    <span>—</span>
                  )}
                </td>
                <td className="nums whitespace-nowrap pl-1.5 text-right">
                  {isNum(row.amplitude) ? (
                    <Badge tone={row.amplitude >= 12 ? 'warn' : 'neutral'} dense>
                      Δ {formatNumber(showDelta(row.amplitude), 1)}°
                    </Badge>
                  ) : (
                    <span className="text-fg-3">—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pl-1 text-caption text-fg-3">
        <div className="flex items-center gap-2">
          <span className="nums">{formatNumber(show(domain[0]), 0)}°</span>
          <span className="flex" aria-hidden="true">
            {Array.from({ length: RAMP_STEPS.temp }, (_, step) => (
              <span
                key={step}
                className="h-2.5 w-4"
                style={{ background: rampToken('temp', step) }}
              />
            ))}
          </span>
          <span className="nums">
            {formatNumber(show(domain[1]), 0)} {unit}
          </span>
        </div>
        <span className="nums">
          Temperatura media por hora local
          {isNum(matrix.min) && isNum(matrix.max)
            ? `, rango ${formatNumber(show(matrix.min), 1)} a ${formatNumber(show(matrix.max), 1)} ${unit}`
            : ''}
        </span>
      </div>
    </div>
  )
}
