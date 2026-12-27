import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactElement } from 'react'
import { cloneElement } from 'react'
import type * as RechartsModule from 'recharts'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { WeatherPoint } from '@/api/schemas'
import { currentWeatherSchema, predictionSchema } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { HistoryChart } from '@/components/charts/HistoryChart'
import { ChartSyncProvider, useChartSync } from '@/hooks/useChartSync'
import { readChartPalette } from '@/lib/chart-theme'

/* jsdom has no layout: give every chart a fixed box so Recharts renders the
 * plot, its tooltip and the brush instead of warning about a 0×0 container. */
/* Both supported widths are exercised: 390 px (phone) and 1440 px (desktop). */
const viewport = vi.hoisted(() => ({ width: 900 }))

vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal<typeof RechartsModule>()
  return {
    ...actual,
    ResponsiveContainer: ({
      children,
    }: {
      children: ReactElement<{ width?: number; height?: number }>
    }) => cloneElement(children, { width: viewport.width, height: 260 }),
  }
})

const palette = readChartPalette(true)
const HOUR = 3_600_000
const START = Date.UTC(2026, 8, 25, 9, 0, 0)

function point(index: number): WeatherPoint {
  return currentWeatherSchema.parse({
    city: 'Madrid',
    observed_at: new Date(START + index * HOUR).toISOString(),
    temperature: 20 + index,
    precipitation: index === 5 ? 1.4 : 0,
    wind_speed: 10 + index,
  })
}

const POINTS = Array.from({ length: 12 }, (_, index) => point(index))
const START_TS = new Date(POINTS[0].observed_at).getTime()
const END_TS = new Date(POINTS[POINTS.length - 1].observed_at).getTime()

const PREDICTIONS = [
  predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T20:00:00Z',
    prediction_timestamp: '2026-09-25T20:05:00Z',
    horizon_hours: 1,
    predicted_temperature: 30,
    predicted_rain: 0.68,
    temp_lower: 28,
    temp_upper: 32,
    interval_level: 0.8,
  }),
  predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T20:00:00Z',
    prediction_timestamp: '2026-09-25T20:05:00Z',
    horizon_hours: 3,
    predicted_temperature: 31.5,
    predicted_rain: 0.74,
    temp_lower: 29,
    temp_upper: 34,
    interval_level: 0.8,
  }),
]

/** Renders the shared chart domain, so the plotted x-range is observable. */
function DomainProbe() {
  const { domain } = useChartSync()
  return <output data-testid="domain">{domain ? `${domain[0]}:${domain[1]}` : 'none'}</output>
}

function sharedDomain(): [number, number] | null {
  const text = screen.getByTestId('domain').textContent ?? 'none'
  if (text === 'none') return null
  const [start, end] = text.split(':').map(Number)
  return [start, end]
}

function renderChart(predictions: typeof PREDICTIONS = []) {
  return render(
    <PreferencesProvider>
      <ChartSyncProvider>
        <DomainProbe />
        <HistoryChart points={POINTS} predictions={predictions} palette={palette} intervalLevel={0.8} />
      </ChartSyncProvider>
    </PreferencesProvider>,
  )
}

describe('HistoryChart range selection', () => {
  beforeEach(() => {
    viewport.width = 900
  })

  it('renders two keyboard-reachable range sliders', () => {
    renderChart()
    const sliders = screen.getAllByRole('slider')
    expect(sliders).toHaveLength(2)
    for (const slider of sliders) {
      expect(slider).toHaveAttribute('aria-label', 'Seleccionar la ventana temporal')
      expect(slider).toHaveAttribute('tabindex', '0')
    }
  })

  it('narrows the plotted range from the keyboard', () => {
    renderChart()
    expect(sharedDomain()).toBeNull()

    const [startHandle] = screen.getAllByRole('slider')
    fireEvent.keyDown(startHandle, { key: 'ArrowRight' })

    /* The start handle stepped one hourly row in, so the plotted domain now
       begins at the second observation. */
    expect(sharedDomain()).toEqual([START_TS + HOUR, END_TS])
  })

  it('paints a short track with accent grips and a hover state', () => {
    const { container } = renderChart()
    const brush = container.querySelector('.recharts-brush')
    const background = brush?.querySelector('rect')
    /* A 16 px track; the fill is transparent (and `index.css` also neutralises
       Recharts' grey slab), so nothing but the hairline shows at rest. */
    expect(background).toHaveAttribute('height', '16')
    expect(background).toHaveAttribute('fill', 'transparent')
    /* Unzoomed, the selection is the whole track: no accent block. */
    expect(container.querySelector('.recharts-brush-slide')).toHaveAttribute(
      'fill',
      palette.lineStrong,
    )

    const handles = screen.getAllByTestId('brush-handle')
    expect(handles).toHaveLength(2)
    for (const handle of handles) {
      expect(handle).toHaveAttribute('width', '3')
      expect(handle).toHaveAttribute('fill', palette.accent)
    }

    const halos = screen.getAllByTestId('brush-halo')
    expect(halos[0]).toHaveAttribute('opacity', '0')
    fireEvent.mouseEnter(handles[0].parentElement as Element)
    expect(halos[0]).toHaveAttribute('opacity', '0.16')
  })

  it('tints only a real selection', async () => {
    const { container } = renderChart()
    const slide = () => container.querySelector('.recharts-brush-slide')
    expect(slide()).toHaveAttribute('fill', palette.lineStrong)

    await userEvent.click(screen.getByRole('button', { name: 'Acercar' }))
    expect(slide()).toHaveAttribute('fill', palette.accent)
  })

  it('moves the handles with a toolbar zoom', async () => {
    renderChart()
    const before = screen.getAllByRole('slider').map((node) => node.getAttribute('aria-valuenow'))

    await userEvent.click(screen.getByRole('button', { name: 'Acercar' }))

    const after = screen.getAllByRole('slider').map((node) => node.getAttribute('aria-valuenow'))
    expect(after).not.toEqual(before)
    expect(sharedDomain()).not.toBeNull()
  })
})

describe.each([390, 1440])('HistoryChart interactions at %i px', (width) => {
  beforeEach(() => {
    viewport.width = width
  })

  it('narrows the plotted domain from the zoom toolbar', async () => {
    renderChart()
    expect(sharedDomain()).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: 'Acercar' }))

    const zoomed = sharedDomain()
    expect(zoomed).not.toBeNull()
    expect(zoomed![1] - zoomed![0]).toBeLessThan(END_TS - START_TS)
  })

  it('applies a range selection from the keyboard', () => {
    renderChart()
    const [startHandle] = screen.getAllByRole('slider')
    fireEvent.keyDown(startHandle, { key: 'ArrowRight' })
    expect(sharedDomain()).toEqual([START_TS + HOUR, END_TS])
  })

  it('shows observed and predicted signals in the unified tooltip', async () => {
    const { container } = renderChart(PREDICTIONS)
    /* Enable Viento via header chip so all observed + forecast signals are verified in the tooltip. */
    await userEvent.click(screen.getByRole('button', { name: 'Viento' }))
    const wrapper = container.querySelector('.recharts-wrapper') as Element

    /* Plot interior after left axes (temp 54 + wind 48) and right axes (prob 44 + rain 50 + margin 10). */
    const plotLeft = 102
    const plotRight = width - 104
    const observedX = Math.round(plotLeft + (plotRight - plotLeft) * 0.35)
    const forecastX = Math.round(plotLeft + (plotRight - plotLeft) * 0.92)

    fireEvent.mouseMove(wrapper, { clientX: observedX, clientY: 100 })
    const tooltip = container.querySelector('.recharts-tooltip-wrapper')
    expect(tooltip?.textContent).toContain('Temperatura')
    expect(tooltip?.textContent).toContain('°C')
    expect(tooltip?.textContent).toContain('Lluvia obs.')
    expect(tooltip?.textContent).toContain('Viento')
    expect(tooltip?.textContent).toContain('km/h')

    /* Cancel Recharts' internal mouseMove throttle before hovering the forecast horizon. */
    fireEvent.mouseLeave(wrapper)
    fireEvent.mouseMove(wrapper, { clientX: forecastX, clientY: 100 })
    expect(tooltip?.textContent).toContain('Pred. temp.')
    expect(tooltip?.textContent).toContain('IC 80%')
    expect(tooltip?.textContent).toContain('Pred. lluvia (%)')
    expect(tooltip?.textContent).toMatch(/68%|74%/)
  })

  it('hides and restores temperature and rain prediction curves from the header legend', async () => {
    const { container } = renderChart(PREDICTIONS)
    const curves = () => container.querySelectorAll('.recharts-line-curve').length
    const before = curves()
    expect(before).toBe(3) // Temperatura + Pred. temp. + Pred. lluvia (%)

    const tempPred = screen.getByRole('button', { name: 'Pred. temp.' })
    await userEvent.click(tempPred)
    expect(tempPred).toHaveAttribute('aria-pressed', 'false')
    expect(curves()).toBe(before - 1)

    const rainPred = screen.getByRole('button', { name: 'Pred. lluvia (%)' })
    await userEvent.click(rainPred)
    expect(rainPred).toHaveAttribute('aria-pressed', 'false')
    expect(curves()).toBe(before - 2)

    await userEvent.click(rainPred)
    await userEvent.click(tempPred)
    expect(rainPred).toHaveAttribute('aria-pressed', 'true')
    expect(tempPred).toHaveAttribute('aria-pressed', 'true')
    expect(curves()).toBe(before)
  })

  it('draws connected series with monotone interpolation', () => {
    const { container } = renderChart(PREDICTIONS)
    const temperature = [...container.querySelectorAll('.recharts-line-curve')].find(
      (path) => path.getAttribute('stroke') === palette.observed,
    )
    /* Monotone cubic: a smooth `C` segment per span instead of straight `L`
       segments, without a cardinal curve's overshoot. */
    expect(temperature?.getAttribute('d')).toMatch(/C/)
  })
})
