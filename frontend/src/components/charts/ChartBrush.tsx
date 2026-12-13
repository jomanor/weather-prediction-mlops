import { useState } from 'react'
import { Brush, type BrushProps } from 'recharts'

import { brushDomain, type BrushRange } from '@/components/charts/chart-brush'
import type { ChartPalette } from '@/lib/chart-theme'
import { formatDateTimeMs } from '@/lib/format'
import { useChartSync, type TimeDomain } from '@/hooks/useChartSync'

/** Geometry Recharts hands to a custom traveller. */
interface BrushTravellerGeometry {
  x?: number
  y?: number
  width?: number
  height?: number
}

/**
 * A 3 px accent grip centred in the (wider) 8 px hit area Recharts gives each
 * traveller, with a soft halo on hover and while dragging. The invisible rect
 * keeps the grab target comfortable without painting a handle-sized block.
 */
function BrushTraveller({
  x = 0,
  y = 0,
  width = 8,
  height = 16,
  accent,
}: BrushTravellerGeometry & { accent: string }) {
  const [state, setState] = useState<'idle' | 'hover' | 'active'>('idle')
  const handleWidth = 3

  return (
    <g
      onMouseEnter={() => setState('hover')}
      onMouseLeave={() => setState('idle')}
      onMouseDown={() => setState('active')}
      onMouseUp={() => setState('hover')}
    >
      <rect x={x} y={y} width={width} height={height} fill="transparent" />
      <rect
        data-testid="brush-halo"
        className="motion-ui"
        x={x}
        y={y}
        width={width}
        height={height}
        rx={2}
        fill={accent}
        opacity={state === 'idle' ? 0 : state === 'active' ? 0.3 : 0.16}
      />
      <rect
        data-testid="brush-handle"
        className="motion-ui"
        x={x + (width - handleWidth) / 2}
        y={y + 2}
        width={handleWidth}
        height={Math.max(4, height - 4)}
        rx={1.5}
        fill={accent}
        opacity={state === 'idle' ? 0.85 : 1}
      />
    </g>
  )
}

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
  /* A full-width selection is just the track; tint it only once the window is
     actually narrower than the data, so the resting chart shows a hairline of
     --line rather than a coloured block under the plot. */
  const selectionIsFull = startIndex === 0 && endIndex === Math.max(0, rows.length - 1)
  const selectionColor = selectionIsFull ? palette.lineStrong : palette.accent
  const traveller = (geometry: BrushTravellerGeometry) => (
    <BrushTraveller {...geometry} accent={palette.accent} />
  )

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
      height={16}
      travellerWidth={8}
      traveller={traveller}
      /* A full-range selection paints nothing but the hairline track, so the
         resting chart has no slab under the plot; narrowing the window fills
         the selection with a translucent accent. Recharts applies `fill` to
         the selection rect, so the alpha has to live in the colour itself. */
      stroke={selectionColor}
      fill={selectionIsFull ? 'transparent' : `${palette.accent}40`}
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
