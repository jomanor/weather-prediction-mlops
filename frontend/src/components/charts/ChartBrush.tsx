import { Brush, type BrushProps } from 'recharts'

import { brushDomain, type BrushRange } from '@/components/charts/chart-brush'
import type { ChartPalette } from '@/lib/chart-theme'
import { formatDateTimeMs } from '@/lib/format'
import { useChartSync, type TimeDomain } from '@/hooks/useChartSync'

interface ChartBrushProps {
  rows: ReadonlyArray<{ ts: number }>
  palette: ChartPalette
  /** Injected by Recharts when it lays the brush out inside the chart. */
  data?: BrushProps['data']
  x?: number
  y?: number
  width?: number
  startIndex?: number
  endIndex?: number
  updateId?: string | number
  /** Injected: the chart's own brush handler. */
  onChange?: (range: BrushRange) => void
  /** Called with the selected time range, in addition to the shared domain. */
  onSelect?: (domain: TimeDomain | null) => void
}

/**
 * Range selection over the shared x axis. Recharts' travellers are real
 * sliders (`role="slider"`, arrow keys move one row), so the range is reachable
 * without a pointer.
 *
 * Recharts dispatches chart children by `displayName` (`renderByOrder`), so a
 * wrapper around `<Brush>` is skipped unless it claims that name; with the name
 * it is cloned with the brush geometry and its handler is chained into the
 * chart. The handles follow the chart's view, so zooming narrows the selection
 * instead of leaving a stale one behind.
 */
export function ChartBrush({
  rows,
  palette,
  data,
  x,
  y,
  width,
  startIndex,
  endIndex,
  updateId,
  onChange,
  onSelect,
}: ChartBrushProps) {
  const { resetToken, setDomain } = useChartSync()

  return (
    <Brush
      key={resetToken}
      data={data}
      x={x}
      y={y}
      width={width}
      updateId={updateId}
      startIndex={startIndex}
      endIndex={endIndex}
      dataKey="ts"
      height={24}
      travellerWidth={8}
      stroke={palette.axis}
      fill={palette.grid}
      ariaLabel="Seleccionar la ventana temporal"
      tickFormatter={(value) => formatDateTimeMs(Number(value))}
      onChange={(range: BrushRange) => {
        onChange?.(range)
        const domain = brushDomain(rows, range)
        setDomain(domain)
        onSelect?.(domain)
      }}
    />
  )
}

ChartBrush.displayName = 'Brush'
