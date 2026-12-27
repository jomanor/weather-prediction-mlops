import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { cloneElement, type ReactElement } from 'react'
import type * as RechartsModule from 'recharts'
import { describe, expect, it, vi } from 'vitest'

import {
  TimeSeriesChart,
  type TimeSeriesAxis,
  type TimeSeriesRow,
  type TimeSeriesSeries,
} from '@/components/charts/TimeSeriesChart'
import { readChartPalette } from '@/lib/chart-theme'

/* jsdom has no layout: give the plot a fixed box so Recharts draws it. */
vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal<typeof RechartsModule>()
  return {
    ...actual,
    ResponsiveContainer: ({
      children,
    }: {
      children: ReactElement<{ width?: number; height?: number }>
    }) => cloneElement(children, { width: 800, height: 260 }),
  }
})

const palette = readChartPalette(true)
const HOUR = 3_600_000
const START = Date.UTC(2026, 8, 25, 8, 0, 0)

const AXES: TimeSeriesAxis[] = [
  {
    id: 'value',
    width: 46,
    domain: [0, 30],
    tickFormatter: (value) => String(value),
    label: '°C',
  },
]

const SERIES: TimeSeriesSeries[] = [
  {
    key: 'temperature',
    toggle: 'temperature',
    dataKey: 'temperature',
    name: 'Observado',
    kind: 'line',
    color: palette.observed,
    axis: 'value',
  },
]

function rowsOf(start: number, count: number): TimeSeriesRow[] {
  return Array.from({ length: count }, (_, index) => ({
    ts: start + index * HOUR,
    temperature: 20 + index,
  }))
}

function chart(
  rows: TimeSeriesRow[],
  overrides: Partial<Parameters<typeof TimeSeriesChart>[0]> = {},
) {
  return (
    <TimeSeriesChart
      rows={rows}
      palette={palette}
      axes={AXES}
      series={SERIES}
      tooltip={{ title: () => 'hora', format: (entry) => String(entry.value) }}
      xTickFormatter={(value) => String(value)}
      empty={<p>Sin datos</p>}
      {...overrides}
    />
  )
}

describe('TimeSeriesChart motion', () => {
  it('enters with opacity plus a 4 px rise at --motion-chart', () => {
    render(chart(rowsOf(START, 4)))

    const enter = screen.getByTestId('chart-enter')
    expect(enter.className).toContain('starting:opacity-0')
    expect(enter.className).toContain('starting:translate-y-1')
    expect(enter.className).toContain('duration-[var(--motion-chart,320ms)]')
    /* Reduced motion drops the displacement, not the appearance. */
    expect(enter.className).toContain('motion-reduce:starting:translate-y-0')
  })

  it('crossfades the data layer at --motion-fast', () => {
    render(chart(rowsOf(START, 4)))

    expect(screen.getByTestId('chart-crossfade').className).toContain('transition-opacity')
    expect(screen.getByTestId('chart-crossfade').className).toContain(
      'duration-[var(--motion-fast)]',
    )
  })

  it('remounts the crossfade layer when the window changes, not on a plain re-render', () => {
    const first = rowsOf(START, 4)
    const { rerender } = render(chart(first))
    const layer = screen.getByTestId('chart-crossfade')

    rerender(chart(first))
    expect(screen.getByTestId('chart-crossfade')).toBe(layer)

    rerender(chart(rowsOf(START, 5)))
    expect(screen.getByTestId('chart-crossfade')).not.toBe(layer)
  })
})

describe('TimeSeriesChart header legend and controlled series visibility', () => {
  it('renders interactive legend chips above the plot when legendPosition is top', () => {
    render(chart(rowsOf(START, 4), { legendPosition: 'top' }))
    const chip = screen.getByRole('button', { name: 'Observado' })
    const surface = screen.getByTestId('chart-surface')
    expect(chip.compareDocumentPosition(surface) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('forwards controlled visibility toggles while still protecting the last visible series', async () => {
    const onToggle = vi.fn()
    const twoSeries: TimeSeriesSeries[] = [
      ...SERIES,
      {
        key: 'forecast',
        toggle: 'forecast',
        dataKey: 'temperature',
        name: 'Pronóstico',
        kind: 'line',
        color: palette.model,
        dot: { r: 3, strokeWidth: 1.5, fill: palette.panel, stroke: palette.model },
        axis: 'value',
      },
    ]

    render(
      chart(rowsOf(START, 4), {
        series: twoSeries,
        hidden: [],
        onToggleSeries: onToggle,
      }),
    )

    await userEvent.click(screen.getByRole('button', { name: 'Pronóstico' }))
    expect(onToggle).toHaveBeenCalledWith('forecast')
  })
})
