import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactElement } from 'react'
import { cloneElement } from 'react'
import type * as RechartsModule from 'recharts'
import { describe, expect, it, vi } from 'vitest'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import { currentWeatherSchema, predictionSchema } from '@/api/schemas'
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

let units: 'metric' | 'imperial' = 'metric'
vi.mock('@/app/preferences', () => ({ usePreferences: () => ({ units }) }))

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

const DRY_POINTS = [
  point('2026-09-25T09:00:00Z', 20, 0),
  point('2026-09-25T10:00:00Z', 21, 0),
  point('2026-09-25T11:00:00Z', 22, 0),
  point('2026-09-25T12:00:00Z', 23, 0),
]

const RAIN_PREDICTIONS: Prediction[] = [
  predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T12:00:00Z',
    prediction_timestamp: '2026-09-25T12:05:00Z',
    horizon_hours: 1,
    predicted_temperature: 23.4,
    predicted_rain: 0.72,
    temp_lower: 22,
    temp_upper: 24.8,
    interval_level: 0.8,
  }),
  predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T12:00:00Z',
    prediction_timestamp: '2026-09-25T12:05:00Z',
    horizon_hours: 3,
    predicted_temperature: 24.1,
    predicted_rain: 0.84,
    temp_lower: 22.5,
    temp_upper: 25.7,
    interval_level: 0.8,
  }),
]

const palette = readChartPalette(false)

function renderChart(
  props: Partial<Parameters<typeof HistoryChart>[0]> = {},
) {
  return render(<HistoryChart points={POINTS} palette={palette} {...props} />)
}

describe('HistoryChart axes', () => {
  it('draws a labelled temperature scale and the right-hand rain scale', () => {
    const { container } = renderChart({ variable: 'temperature' })
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(2)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts.some((text) => /\d/.test(text))).toBe(true)
    expect(texts).toContain('°C')
    expect(texts).toContain('mm')
  })

  it('draws the dedicated % scale for rain probability predictions alongside °C and mm', () => {
    const { container } = renderChart({ predictions: RAIN_PREDICTIONS })
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(3)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts).toContain('°C')
    expect(texts).toContain('%')
    expect(texts).toContain('mm')
    expect(texts).toContain('100')
  })

  it('omits an empty mm axis gutter on dry windows while keeping the % rain forecast scale visible', () => {
    const { container } = renderChart({ points: DRY_POINTS, predictions: RAIN_PREDICTIONS })
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(2)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts).toContain('°C')
    expect(texts).toContain('%')
    expect(texts).not.toContain('mm')
  })

  it('dynamically mounts and unmounts the km/h scale when toggling Viento in the legend', async () => {
    const { container } = renderChart({ points: DRY_POINTS })
    const axisLabels = () =>
      [...container.querySelectorAll('.recharts-yAxis text')].map(
        (node) => node.textContent ?? '',
      )
    expect(axisLabels()).toContain('°C')
    expect(axisLabels()).not.toContain('km/h')

    await userEvent.click(screen.getByRole('button', { name: 'Viento' }))
    expect(axisLabels()).toContain('km/h')

    await userEvent.click(screen.getByRole('button', { name: 'Viento' }))
    expect(axisLabels()).not.toContain('km/h')
  })

  it('labels the temperature scale in whole five-degree steps', () => {
    const { container } = renderChart({ variable: 'temperature' })
    const ticks = [...container.querySelectorAll('.recharts-yAxis')][0]
      .querySelectorAll('text')
    const values = [...ticks]
      .map((node) => node.textContent ?? '')
      .filter((text) => /^-?\d+$/.test(text))
      .map(Number)
    expect(values.length).toBeGreaterThanOrEqual(3)
    for (const value of values) expect(Math.abs(value % 5)).toBe(0)
  })

  it('ticks every 10 °F on the imperial scale', () => {
    units = 'imperial'
    try {
      const { container } = renderChart({ variable: 'temperature' })
      const axisText = [...container.querySelectorAll('.recharts-yAxis text')].map(
        (node) => node.textContent ?? '',
      )
      expect(axisText).toContain('°F')
      /* Precipitation follows the unit system on every surface, not just the hero. */
      expect(axisText).toContain('in')
      const values = axisText.filter((text) => /^-?\d+$/.test(text)).map(Number)
      expect(values.length).toBeGreaterThanOrEqual(3)
      for (const value of values) expect(Math.abs(value % 10)).toBe(0)
    } finally {
      units = 'metric'
    }
  })

  it('draws one scale for the single-series preset views', () => {
    const { container } = renderChart({ variable: 'wind' })
    expect(container.querySelectorAll('.recharts-yAxis')).toHaveLength(1)
    const texts = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(texts).toContain('km/h')
  })
})
