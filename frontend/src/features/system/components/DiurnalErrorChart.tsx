import { useMemo, useState } from 'react'

import type { SliceMetric } from '@/api/schemas'
import { ML_GLOSSARY, type ModelTarget } from '@/features/system/lib/model-utils'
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

interface HourSlot {
  hour: number
  label: string
  n: number
  value: number | null
  rmse: number | null
  bias: number | null
}

function parseHourKey(raw: string): number | null {
  const num = Number(raw)
  if (!Number.isFinite(num)) return null
  const rounded = Math.round(num)
  if (Math.abs(num - rounded) > 1e-6 || rounded < 0 || rounded > 23) return null
  return rounded
}

interface DiurnalErrorChartProps {
  slices: readonly SliceMetric[]
  target: ModelTarget
}

/**
 * Pure semantic 24-hour diurnal error bar chart.
 * Supports mouse hover, touch tap, and keyboard focus without layout shift.
 */
export function DiurnalErrorChart({ slices, target }: DiurnalErrorChartProps) {
  const metricLabel = target === 'rain' ? 'Brier' : 'MAE'
  const metricCaption = target === 'rain' ? ML_GLOSSARY.brier : ML_GLOSSARY.mae
  const unitSuffix = target === 'rain' ? '' : ' °C'

  const { slots, populatedCount, maxVal, peakHour } = useMemo(() => {
    const byHour = new Map<number, SliceMetric>()
    for (const slice of slices) {
      const hour = parseHourKey(slice.label)
      if (hour !== null) byHour.set(hour, slice)
    }

    const allSlots: HourSlot[] = Array.from({ length: 24 }, (_, hour) => {
      const match = byHour.get(hour)
      const rawValue = match ? (target === 'rain' ? match.brier : match.mae) : null
      return {
        hour,
        label: `${String(hour).padStart(2, '0')}:00`,
        n: match?.n ?? 0,
        value: match && match.n > 0 && isNum(rawValue) ? rawValue : null,
        rmse: match && match.n > 0 && isNum(match.rmse) ? match.rmse : null,
        bias: match && match.n > 0 && isNum(match.bias) ? match.bias : null,
      }
    })

    let max = 0
    let peak: number | null = null
    let populated = 0
    for (const slot of allSlots) {
      if (slot.n > 0) populated += 1
      if (isNum(slot.value) && slot.value > max) {
        max = slot.value
        peak = slot.hour
      }
    }

    return {
      slots: allSlots,
      populatedCount: populated,
      maxVal: max,
      peakHour: peak,
    }
  }, [slices, target])

  const [activeHour, setActiveHour] = useState<number | null>(null)

  if (slices.length === 0) {
    return <p className="text-label text-fg-3">Sin diagnóstico por hora.</p>
  }

  if (populatedCount === 0) {
    return (
      <p className="rounded-control border border-line bg-panel-2/40 px-3 py-2 text-label text-fg-3">
        Sin muestras por hora local.
      </p>
    )
  }

  const inspected =
    (activeHour !== null ? slots[activeHour] : null) ??
    (peakHour !== null ? slots[peakHour] : null) ??
    slots.find((slot) => slot.n > 0) ??
    null

  const isShowingPeak = activeHour === null && inspected !== null && inspected.hour === peakHour

  return (
    <div className="space-y-2">
      <div
        aria-live="polite"
        className="flex min-h-8 flex-wrap items-center justify-between gap-x-4 gap-y-1 rounded-control border border-line bg-panel-2/40 px-2.5 py-1.5 text-caption"
      >
        {inspected ? (
          <>
            <span className="nums font-semibold text-fg">
              {isShowingPeak ? `Pico ${inspected.label}` : inspected.label}
            </span>
            <span className="nums flex flex-wrap items-center gap-x-3 gap-y-0.5 text-fg-2">
              <span title={metricCaption}>
                {metricLabel}{' '}
                <strong className="font-semibold text-fg">
                  {isNum(inspected.value)
                    ? `${formatNumber(inspected.value, PRECISION.error)}${unitSuffix}`
                    : EMPTY}
                </strong>
              </span>
              {target === 'temperature' && isNum(inspected.rmse) ? (
                <span title={ML_GLOSSARY.rmse}>
                  RMSE {formatNumber(inspected.rmse, PRECISION.error)} °C
                </span>
              ) : null}
              {target === 'temperature' && isNum(inspected.bias) ? (
                <span title={ML_GLOSSARY.bias}>
                  Sesgo {formatSigned(inspected.bias, PRECISION.error)} °C
                </span>
              ) : null}
              <span className="text-fg-3">n {formatInteger(inspected.n)}</span>
            </span>
          </>
        ) : null}
      </div>

      <div
        role="group"
        aria-label={`Error diurno por hora local (${metricLabel})`}
        onMouseLeave={() => setActiveHour(null)}
        className="rounded-control border border-line bg-panel px-2.5 pb-2 pt-2.5"
      >
        <div className="mb-1 flex items-center justify-between text-caption text-fg-3">
          <span>
            {metricLabel} por hora ({populatedCount}/24 h)
          </span>
          <span className="nums">
            máx. {formatNumber(maxVal, PRECISION.error)}
            {unitSuffix}
          </span>
        </div>

        <div className="relative h-28 border-b border-line pt-2">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-1/2 border-t border-dashed border-line/70"
          />
          <div
            className="relative grid h-full items-end gap-0.5 sm:gap-1"
            style={{ gridTemplateColumns: 'repeat(24, minmax(0, 1fr))' }}
          >
            {slots.map((slot) => {
              const hasValue = isNum(slot.value) && maxVal > 0
              const heightPct = hasValue
                ? clamp(((slot.value as number) / maxVal) * 100, 8, 100)
                : 0
              const isPeak = slot.hour === peakHour
              const isFocused = inspected?.hour === slot.hour

              return (
                <button
                  key={slot.hour}
                  type="button"
                  disabled={slot.n === 0}
                  onMouseEnter={() => setActiveHour(slot.hour)}
                  onFocus={() => setActiveHour(slot.hour)}
                  onClick={() => setActiveHour(slot.hour)}
                  aria-label={
                    slot.n > 0
                      ? `${slot.label}, ${metricLabel} ${formatNumber(slot.value, PRECISION.error)}${unitSuffix}, ${slot.n} muestras`
                      : `${slot.label}, sin muestras`
                  }
                  className="group flex h-full w-full items-end justify-center rounded-chip focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent disabled:cursor-default"
                >
                  {hasValue ? (
                    <span
                      aria-hidden="true"
                      style={{ height: `${heightPct}%` }}
                      className={cn(
                        'block w-full rounded-t-chip transition-[opacity,background-color] duration-150 ease-out',
                        isFocused
                          ? 'bg-accent'
                          : isPeak
                            ? 'bg-warn'
                            : 'bg-model/75 group-hover:bg-model',
                      )}
                    />
                  ) : (
                    <span
                      aria-hidden="true"
                      className="block h-0.5 w-full rounded-chip bg-line"
                    />
                  )}
                </button>
              )
            })}
          </div>
        </div>

        <div
          aria-hidden="true"
          className="nums mt-1.5 flex items-center justify-between text-caption text-fg-3"
        >
          <span>00:00</span>
          <span>06:00</span>
          <span>12:00</span>
          <span>18:00</span>
          <span>23:00</span>
        </div>
      </div>
    </div>
  )
}
