import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { MlHorizonControls } from '@/components/map/MlHorizonControls'

describe('MlHorizonControls', () => {
  it('switches forecast horizons and diagnostic modes with accessible pressed states', async () => {
    const onHorizonChange = vi.fn()
    const onModeChange = vi.fn()

    render(
      <MlHorizonControls
        horizon={1}
        onHorizonChange={onHorizonChange}
        mode="residual"
        onModeChange={onModeChange}
        status="ready"
        anyStale={false}
        activeModelLabel="ElasticNet"
        isDark={false}
      />,
    )

    expect(screen.getByRole('button', { name: '+1h' })).toHaveAttribute('aria-pressed', 'true')
    await userEvent.click(screen.getByRole('button', { name: '+6h' }))
    expect(onHorizonChange).toHaveBeenCalledWith(6)

    await userEvent.click(screen.getByRole('button', { name: 'MAE vs AEMET' }))
    expect(onModeChange).toHaveBeenCalledWith('mae')
    expect(screen.getByText('ElasticNet')).toBeInTheDocument()
  })

  it('surfaces stale and empty inference states honestly', () => {
    const { rerender } = render(
      <MlHorizonControls
        horizon={1}
        onHorizonChange={vi.fn()}
        mode="residual"
        onModeChange={vi.fn()}
        status="ready"
        anyStale={true}
        activeModelLabel="HistGBT"
        isDark={true}
      />,
    )
    expect(screen.getByText(/Predicción >12 h/)).toBeInTheDocument()

    rerender(
      <MlHorizonControls
        horizon={1}
        onHorizonChange={vi.fn()}
        mode="residual"
        onModeChange={vi.fn()}
        status="empty"
        anyStale={false}
        activeModelLabel={null}
        isDark={true}
      />,
    )
    expect(screen.getByText('Sin inferencias recientes')).toBeInTheDocument()
  })

  it('hides temperature-only Residuo/MAE toggles and renders rain probability ramp when surface is ml-rain', async () => {
    const onHorizonChange = vi.fn()
    render(
      <MlHorizonControls
        horizon={3}
        onHorizonChange={onHorizonChange}
        mode="residual"
        onModeChange={vi.fn()}
        surface="ml-rain"
        status="ready"
        anyStale={false}
        activeModelLabel="HistGBT"
        isDark={false}
      />,
    )

    expect(screen.getByRole('group', { name: 'Probabilidad de lluvia ML' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Residuo ΔT' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'MAE vs AEMET' })).toBeNull()
    expect(screen.getByText('Prob. lluvia ML')).toBeInTheDocument()
    expect(screen.getByText('0%')).toBeInTheDocument()
    expect(screen.getByText('100%')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: '+12h' }))
    expect(onHorizonChange).toHaveBeenCalledWith(12)
  })
})
