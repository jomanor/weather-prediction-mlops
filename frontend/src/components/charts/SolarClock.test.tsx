import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { SolarClock } from '@/components/charts/SolarClock'

describe('SolarClock', () => {
  it('renders NOAA solar arc, sunrise/noon/sunset/golden hour, daylight countdown, and keyboard scrubbing', async () => {
    /* Madrid midday on June 21: bright daylight, ~15 h total daylight. */
    render(
      <SolarClock
        latitude={40.4168}
        longitude={-3.7038}
        city="Madrid"
        now={new Date('2026-06-21T12:00:00Z')}
      />,
    )

    expect(screen.getByText('Luz diurna')).toBeInTheDocument()
    expect(screen.getByText(/Quedan .* de luz/)).toBeInTheDocument()
    expect(screen.getByText(/vs ayer/)).toBeInTheDocument()
    expect(screen.getByTestId('solar-live-dot')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /Reloj solar de Madrid/ })).toBeInTheDocument()

    const readout = screen.getByTestId('solar-readout')
    expect(readout).toHaveTextContent('Ahora (14:00)')

    /* Scrubbing with keyboard Home jumps to 00:00 (Noche). */
    const region = screen.getByRole('region', { name: /Recorrido solar en Madrid/ })
    region.focus()
    await userEvent.keyboard('{Home}')
    expect(readout).toHaveTextContent('00:00 · Noche')

    /* Escape returns to live Ahora readout. */
    await userEvent.keyboard('{Escape}')
    expect(readout).toHaveTextContent('Ahora (14:00)')
  })

  it('uses Atlantic/Canary local time for Canary Islands coordinates', () => {
    render(
      <SolarClock
        latitude={28.1235}
        longitude={-15.4363}
        city="Las Palmas"
        now={new Date('2026-01-15T12:00:00Z')}
      />,
    )

    expect(screen.getByTestId('solar-readout')).toHaveTextContent('Ahora (12:00)')
  })
})
