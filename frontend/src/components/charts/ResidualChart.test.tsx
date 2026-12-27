import { fireEvent, render, screen } from '@testing-library/react'
import type { ReactElement } from 'react'
import { cloneElement } from 'react'
import type * as RechartsModule from 'recharts'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { SeriesPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { ResidualChart } from '@/components/charts/ResidualChart'
import { ChartSyncProvider } from '@/hooks/useChartSync'
import { CHART_TICK_SIZE, readChartPalette } from '@/lib/chart-theme'

vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal<typeof RechartsModule>()
  return {
    ...actual,
    ResponsiveContainer: ({
      children,
    }: {
      children: ReactElement<{ width?: number; height?: number }>
    }) => cloneElement(children, { width: 640, height: 180 }),
  }
})

const palette = readChartPalette(true)
const HOUR = 3_600_000
const START = Date.UTC(2026, 11, 17, 6, 0, 0)

function makePoint(
  index: number,
  observed: number | null,
  model: number | null,
  residualModel: number | null =
    observed !== null && model !== null ? Number((model - observed).toFixed(2)) : null,
): SeriesPoint {
  return {
    timestamp: new Date(START + index * HOUR).toISOString(),
    observed,
    model,
    aemet: null,
    residual_model: residualModel,
    residual_aemet: null,
  }
}

const MIXED_POINTS: SeriesPoint[] = [
  makePoint(0, 18.0, 19.5), // +1.5 overestimate
  makePoint(1, 20.0, 18.2), // -1.8 underestimate
  makePoint(2, 21.0, 21.0), // 0.0 exact
  makePoint(3, 22.0, 23.4), // +1.4 overestimate
]

function renderResidual(points: SeriesPoint[] = MIXED_POINTS) {
  return render(
    <PreferencesProvider>
      <ChartSyncProvider>
        <ResidualChart points={points} palette={palette} />
      </ChartSyncProvider>
    </PreferencesProvider>,
  )
}

beforeEach(() => {
  localStorage.clear()
})

describe('ResidualChart', () => {
  it('colors positive overestimate bars warm and negative underestimate bars cool with an explicit legend', () => {
    const { container } = renderResidual()

    expect(screen.getByRole('list', { name: 'Leyenda del residuo' })).toBeInTheDocument()
    expect(screen.getByText('Sobreestima (+)')).toBeInTheDocument()
    expect(screen.getByText('Subestima (−)')).toBeInTheDocument()
    expect(screen.getByText('Predicción − observado (°C)')).toBeInTheDocument()

    const barFills = [...container.querySelectorAll('.recharts-bar-rectangle path')].map((node) =>
      node.getAttribute('fill'),
    )
    expect(barFills).toContain(palette.residualPositive)
    expect(barFills).toContain(palette.residualNegative)
    expect(barFills).not.toContain(palette.model)
  })

  it('computes predicted - observed even when residual_model is omitted and shows the signed formula in the tooltip', () => {
    const pointsWithoutField = [
      makePoint(0, 15.0, 17.25, null),
      makePoint(1, 16.0, 14.5, null),
    ]
    const { container } = renderResidual(pointsWithoutField)

    const barFills = [...container.querySelectorAll('.recharts-bar-rectangle path')].map((node) =>
      node.getAttribute('fill'),
    )
    expect(barFills).toEqual([palette.residualPositive, palette.residualNegative])

    fireEvent.mouseMove(container.querySelector('.recharts-wrapper') as Element, {
      clientX: 120,
      clientY: 80,
    })
    const tooltip = container.querySelector('.recharts-tooltip-wrapper')
    expect(tooltip?.textContent).toContain('Predicción − observado')
    expect(tooltip?.textContent).toContain('°C')
  })

  it('scales residuals to °F without adding 32 when imperial units are active', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    const { container } = renderResidual([
      makePoint(0, 10.0, 12.0), // +2 °C -> +3.6 °F
      makePoint(1, 12.0, 10.0), // -2 °C -> -3.6 °F
    ])

    expect(screen.getByText('Predicción − observado (°F)')).toBeInTheDocument()
    const yTicks = [...container.querySelectorAll('.recharts-yAxis text')].map(
      (node) => node.textContent ?? '',
    )
    expect(yTicks).toContain('°F')
    /* 12 px Source Sans 3 ticks from chart-theme. */
    const numericTick = container.querySelector('.recharts-yAxis .recharts-cartesian-axis-tick text')
    expect(numericTick?.getAttribute('font-size')).toBe(String(CHART_TICK_SIZE))
  })

  it('renders an honest empty state when no observed/model pairs exist', () => {
    renderResidual([makePoint(0, 18, null, null), makePoint(1, null, 19, null)])
    expect(screen.getByText('Sin residuos que mostrar')).toBeInTheDocument()
  })
})
