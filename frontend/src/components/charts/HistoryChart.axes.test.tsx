import { render } from '@testing-library/react'
import type { ReactElement } from 'react'
import { cloneElement } from 'react'
import type * as RechartsModule from 'recharts'
import { describe, expect, it, vi } from 'vitest'

import type { WeatherPoint } from '@/api/schemas'
import { currentWeatherSchema } from '@/api/schemas'
import { HistoryChart } from '@/components/charts/HistoryChart'
import { readChartPalette } from '@/lib/chart-theme'

/* jsdom has no ResizeObserver; Recharts' ResponsiveContainer needs one. */
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
globalThis.ResizeObserver = ResizeObserverStub as unknown as typeof ResizeObserver

/* Recharts 2 collects axes by walking its children and does not descend into a
 * Fragment, so an axis wrapped in `<>{...}</>` disappears without a warning.
 * jsdom also has no layout, so ResponsiveContainer measures 0 and draws nothing:
 * give the chart fixed dimensions instead. */
vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal<typeof RechartsModule>()
  return {
    ...actual,
    ResponsiveContainer: ({
      children,
    }: {
      children: ReactElement<{ width?: number; height?: number }>
    }) => cloneElement(children, { width: 640, height: 240 }),
  }
})

vi.mock('@/app/preferences', () => ({ usePreferences: () => ({ units: 'metric' }) }))

function point(observedAt: string, temperature: number, precipitation = 0): WeatherPoint {
  return currentWeatherSchema.parse({
    city: 'Madrid',
    observed_at: observedAt,
    temperature,
    precipitation,
    wind_speed: 5,
  })
}

const POINTS = [
  point('2026-09-25T09:00:00Z', 20),
  point('2026-09-25T10:00:00Z', 21, 1.2),
  point('2026-09-25T11:00:00Z', 22),
  point('2026-09-25T12:00:00Z', 23),
]

const palette = readChartPalette(false)

function renderChart(variable: 'temperature' | 'wind' | 'precipitation') {
  return render(<HistoryChart points={POINTS} palette={palette} variable={variable} />)
}

describe('HistoryChart axes', () => {
  it('draws a labelled temperature scale and the right-hand rain scale', () => {
    const { container } = renderChart('temperature')
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(2)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts.some((text) => /\d/.test(text))).toBe(true)
    expect(texts).toContain('°C')
    expect(texts).toContain('mm')
  })

  it('labels the temperature scale in whole five-degree steps', () => {
    const { container } = renderChart('temperature')
    const ticks = [...container.querySelectorAll('.recharts-yAxis')][0]
      .querySelectorAll('text')
    const values = [...ticks]
      .map((node) => node.textContent ?? '')
      .filter((text) => /^-?\d+$/.test(text))
      .map(Number)
    expect(values.length).toBeGreaterThanOrEqual(3)
    for (const value of values) expect(Math.abs(value % 5)).toBe(0)
  })

  it('draws one scale for the single-series views', () => {
    const { container } = renderChart('wind')
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(1)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts).toContain('km/h')
  })
})
