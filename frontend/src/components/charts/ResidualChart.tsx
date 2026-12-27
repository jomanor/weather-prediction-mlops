import { useMemo } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { SeriesPoint } from '@/api/schemas'
import { ChartTooltip, type TooltipContentProps } from '@/components/charts/ChartTooltip'
import { EdgeAwareTick } from '@/components/charts/EdgeAwareTick'
import { usePreferences } from '@/app/preferences'
import { useChartSync } from '@/hooks/useChartSync'
import { EmptyState } from '@/components/ui/Feedback'
import {
  CHART_MARGIN,
  chartAxisLabel,
  chartAxisProps,
  chartBarCursor,
  chartGridProps,
  type ChartPalette,
} from '@/lib/chart-theme'
import {
  formatDateTimeMs,
  formatError,
  formatSigned,
  formatTickDateTimeMs,
  isNum,
  metricUnit,
} from '@/lib/format'

interface ResidualChartProps {
  points: SeriesPoint[]
  height?: number
  palette: ChartPalette
}

interface ResidualRow {
  ts: number
  residual: number | null
}

/**
 * Signed hourly model residual (`predicted - observed`) in Celsius.
 *
 * Computed directly from `(model, observed)` when both are present so the sign
 * convention stays invariant even if a payload omits `residual_model`, falling
 * back to `point.residual_model` (which the API also computes as `model - obs`).
 */
function signedResidualCelsius(point: SeriesPoint): number | null {
  if (isNum(point.model) && isNum(point.observed)) {
    return point.model - point.observed
  }
  if (isNum(point.residual_model)) {
    return point.residual_model
  }
  return null
}

function barColorForResidual(
  value: number | null,
  positiveColor: string,
  negativeColor: string,
  neutralColor: string,
): string {
  if (!isNum(value) || value === 0) return neutralColor
  return value > 0 ? positiveColor : negativeColor
}

function ResidualTooltip({
  active,
  label,
  payload,
  unitLabel,
  positiveColor,
  negativeColor,
  neutralColor,
}: TooltipContentProps & {
  unitLabel: string
  positiveColor: string
  negativeColor: string
  neutralColor: string
}) {
  const entries = payload?.map((entry) => {
    const numeric = typeof entry.value === 'number' && Number.isFinite(entry.value) ? entry.value : null
    return {
      ...entry,
      name: 'Predicción − observado',
      color: barColorForResidual(numeric, positiveColor, negativeColor, neutralColor),
    }
  })

  return (
    <ChartTooltip
      active={active}
      label={label}
      payload={entries}
      title={(value) => formatDateTimeMs(Number(value))}
      format={(entry) =>
        entry.value === null || entry.value === undefined
          ? '—'
          : formatError(entry.value as number, unitLabel)
      }
    />
  )
}

/**
 * Model error per hour (`Predicción − observado`), diverging around zero on
 * the shared time axis.
 *
 * Positive bars (model overestimated observed temperature) use the warm
 * terracotta token (`--bad`); negative bars (model underestimated) use the
 * accent-independent ocean blue token (`--rain-4`), paired with explicit signed
 * values and legend text so direction never relies on colour alone.
 */
export function ResidualChart({ points, height = 160, palette }: ResidualChartProps) {
  const { units } = usePreferences()
  const { domain } = useChartSync()

  const positiveColor = palette.residualPositive || palette.bad
  const negativeColor = palette.residualNegative || palette.rain
  const neutralColor = palette.textMuted

  const { data, bound, hasValues } = useMemo(() => {
    const rows: ResidualRow[] = points
      .map((point) => {
        const celsius = signedResidualCelsius(point)
        return {
          ts: new Date(point.timestamp).getTime(),
          residual:
            celsius === null ? null : units === 'imperial' ? celsius * 1.8 : celsius,
        }
      })
      .filter((row) => Number.isFinite(row.ts))

    const magnitudes = rows
      .map((row) => row.residual)
      .filter((value): value is number => value !== null)
      .map(Math.abs)

    const maxMagnitude = magnitudes.length ? Math.max(...magnitudes) : 0
    return {
      data: rows,
      bound: maxMagnitude > 0 ? maxMagnitude * 1.15 : 1,
      hasValues: magnitudes.length > 0,
    }
  }, [points, units])

  const unitLabel = metricUnit('temperature', units)
  const xDomain: [number, number] | ['dataMin', 'dataMax'] = domain ?? ['dataMin', 'dataMax']
  const axisProps = chartAxisProps(palette)

  if (!hasValues) {
    return (
      <div style={{ minHeight: height }} className="flex items-center justify-center">
        <EmptyState
          title="Sin residuos que mostrar"
          description="No hay pares observado/modelo en esta ventana temporal para calcular el error."
        />
      </div>
    )
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 px-1">
        <ul
          aria-label="Leyenda del residuo"
          className="flex flex-wrap items-center gap-x-4 gap-y-1 text-caption text-fg-2"
        >
          <li className="flex items-center gap-1.5">
            <span
              aria-hidden
              className="inline-block h-2.5 w-2.5 shrink-0 rounded-chip"
              style={{ background: positiveColor }}
            />
            <span>Sobreestima (+)</span>
          </li>
          <li className="flex items-center gap-1.5">
            <span
              aria-hidden
              className="inline-block h-2.5 w-2.5 shrink-0 rounded-chip"
              style={{ background: negativeColor }}
            />
            <span>Subestima (−)</span>
          </li>
        </ul>
        <span className="nums text-caption text-fg-3">
          Predicción − observado ({unitLabel})
        </span>
      </div>

      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} margin={CHART_MARGIN}>
          <CartesianGrid {...chartGridProps(palette)} />
          <ReferenceLine y={0} stroke={palette.lineStrong} strokeWidth={1} />
          <XAxis
            dataKey="ts"
            type="number"
            scale="time"
            domain={xDomain}
            allowDataOverflow
            minTickGap={72}
            tickFormatter={(value: number) => formatTickDateTimeMs(value)}
            {...axisProps}
            tick={<EdgeAwareTick palette={palette} />}
          />
          <YAxis
            domain={[-bound, bound]}
            width={54}
            tickCount={5}
            tickFormatter={(value: number) => formatSigned(value, 1)}
            label={chartAxisLabel(palette, unitLabel, 'insideTopLeft')}
            {...axisProps}
          />
          <Tooltip
            cursor={chartBarCursor(palette)}
            content={
              <ResidualTooltip
                unitLabel={unitLabel}
                positiveColor={positiveColor}
                negativeColor={negativeColor}
                neutralColor={neutralColor}
              />
            }
          />
          <Bar
            dataKey="residual"
            name="Predicción − observado"
            fill={positiveColor}
            fillOpacity={0.85}
            isAnimationActive={false}
            maxBarSize={14}
          >
            {data.map((row) => (
              <Cell
                key={row.ts}
                fill={barColorForResidual(
                  row.residual,
                  positiveColor,
                  negativeColor,
                  neutralColor,
                )}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
