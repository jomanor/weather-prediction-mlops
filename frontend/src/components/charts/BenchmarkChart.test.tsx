import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { ReactElement } from 'react'
import { cloneElement } from 'react'
import type * as RechartsModule from 'recharts'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SeriesPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { BenchmarkChart } from '@/components/charts/BenchmarkChart'
import { ChartSyncProvider, useChartSync } from '@/hooks/useChartSync'
import { readChartPalette } from '@/lib/chart-theme'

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

function row(index: number, drop = false): SeriesPoint {
  return {
    timestamp: new Date(START + index * HOUR).toISOString(),
    observed: 20 + Math.sin(index) * 3,
    model: drop ? null : 20 + Math.sin(index + 0.4) * 3,
    aemet: drop ? null : 20 + Math.sin(index + 0.8) * 3,
    residual_model: null,
    residual_aemet: null,
  }
}

/* A missing sample in the middle of each model line: the plotted line must
   still be one continuous path. */
const POINTS = Array.from({ length: 8 }, (_, index) => row(index, index === 3))

function DomainProbe() {
  const { domain } = useChartSync()
  return <output data-testid="domain">{domain ? `${domain[0]}:${domain[1]}` : 'none'}</output>
}

function renderChart(points: SeriesPoint[] = POINTS) {
  return render(
    <PreferencesProvider>
      <ChartSyncProvider>
        <DomainProbe />
        <BenchmarkChart points={points} palette={palette} />
      </ChartSyncProvider>
    </PreferencesProvider>,
  )
}

describe('BenchmarkChart uses the shared chart base', () => {
  beforeEach(() => {
    viewport.width = 900
  })

  it('renders the same zoom toolbar, range slider and interactive legend', () => {
    renderChart()
    expect(screen.getByRole('group', { name: 'Zoom del gráfico' })).toBeInTheDocument()
    expect(screen.getAllByRole('slider')).toHaveLength(2)
    for (const label of ['Observado', 'Modelo', 'AEMET']) {
      expect(screen.getByRole('button', { name: label })).toHaveAttribute('aria-pressed', 'true')
    }
  })

  it('shares the plotted range with the page window', async () => {
    renderChart()
    expect(screen.getByTestId('domain').textContent).toBe('none')

    await userEvent.click(screen.getByRole('button', { name: 'Acercar' }))
    expect(screen.getByTestId('domain').textContent).not.toBe('none')

    const [startHandle] = screen.getAllByRole('slider')
    expect(startHandle).toHaveAttribute('tabindex', '0')
  })

  it('omits the AEMET legend entry when the forecast has no values', () => {
    renderChart(POINTS.map((point) => ({ ...point, aemet: null })))
    expect(screen.queryByRole('button', { name: 'AEMET' })).not.toBeInTheDocument()
  })
})

describe.each([390, 1440])('BenchmarkChart interactions at %i px', (width) => {
  beforeEach(() => {
    viewport.width = width
  })

  it('narrows the plotted range with the zoom toolbar', async () => {
    renderChart()
    await userEvent.click(screen.getByRole('button', { name: 'Acercar' }))
    expect(screen.getByTestId('domain').textContent).not.toBe('none')
  })

  it('applies a range selection from the keyboard', () => {
    renderChart()
    const [startHandle] = screen.getAllByRole('slider')
    fireEvent.keyDown(startHandle, { key: 'ArrowRight' })

    const domain = screen.getByTestId('domain').textContent ?? 'none'
    expect(Number(domain.split(':')[0])).toBe(START + HOUR)
  })

  it('hides a series from the interactive legend', async () => {
    const { container } = renderChart()
    const curves = () => container.querySelectorAll('.recharts-line-curve').length
    const before = curves()

    const aemet = screen.getByRole('button', { name: 'AEMET' })
    await userEvent.click(aemet)

    expect(aemet).toHaveAttribute('aria-pressed', 'false')
    expect(curves()).toBe(before - 1)
  })

  it('shows a tooltip on hover', () => {
    const { container } = renderChart()
    fireEvent.mouseMove(container.querySelector('.recharts-wrapper') as Element, {
      clientX: width / 4,
      clientY: 100,
    })

    const tooltip = container.querySelector('.recharts-tooltip-wrapper')
    expect(tooltip?.textContent).toContain('Observado')
    expect(tooltip?.textContent).toContain('Modelo')
  })

  it('draws every line as one continuous monotone path across a missing sample', () => {
    const { container } = renderChart()
    const model = [...container.querySelectorAll('.recharts-line-curve')].find(
      (path) => path.getAttribute('stroke') === palette.model,
    )
    const d = model?.getAttribute('d') ?? ''

    /* One `M` means no sub-path break at the null (connectNulls); `C` means the
       spans are joined by monotone cubic segments instead of straight lines. */
    expect(d.match(/M/g)).toHaveLength(1)
    expect(d).toMatch(/C/)
  })
})
