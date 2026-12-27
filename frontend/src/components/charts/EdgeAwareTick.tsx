import type { ChartPalette } from '@/lib/chart-theme'
import { CHART_FONT, CHART_TABULAR_STYLE, CHART_TICK_SIZE } from '@/lib/chart-theme'
import { formatTickDateTimeMs } from '@/lib/format'

export interface EdgeAwareTickProps {
  x?: number
  y?: number
  payload?: { value: number }
  index?: number
  visibleTicksCount?: number
  palette: ChartPalette
}

/**
 * X-axis tick that anchors the first and last label inside the plot.
 *
 * Recharts centres tick text on the tick, so the last label of a time window is
 * a ~66 px string centred on the right edge: half of it fell outside the SVG and
 * was clipped ("14 dic, 03:…" on a phone). Anchoring the extremes to
 * `start`/`end` keeps every label inside without shrinking the domain.
 */
export function EdgeAwareTick({ x, y, payload, index, visibleTicksCount, palette }: EdgeAwareTickProps) {
  if (x === undefined || y === undefined || !payload) return null
  const last = visibleTicksCount !== undefined && index === visibleTicksCount - 1
  const first = index === 0
  return (
    <text
      x={x}
      y={y}
      dy={12}
      textAnchor={last ? 'end' : first ? 'start' : 'middle'}
      fill={palette.textMuted}
      fontSize={CHART_TICK_SIZE}
      fontFamily={CHART_FONT}
      className="nums"
      style={CHART_TABULAR_STYLE}
    >
      {formatTickDateTimeMs(payload.value)}
    </text>
  )
}
