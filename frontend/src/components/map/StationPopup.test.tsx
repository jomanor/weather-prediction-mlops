import { createRef } from 'react'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { StationPopup } from '@/components/map/StationPopup'
import type { StationProperties } from '@/components/map/station-geojson'

const STATION: StationProperties = {
  city: 'Madrid',
  temperature: 8.3,
  apparent_temperature: null,
  relative_humidity: 78,
  wind_speed: 5.616,
  wind_direction: 315,
  precipitation: 0,
  weather_code: 0,
  is_day: 0,
  observed_at: '2026-12-13T06:15:00Z',
  weather_icon: 'moon',
}

function renderPopup(overrides: Partial<StationProperties> = {}) {
  const onClose = vi.fn()
  const onOpenStation = vi.fn()
  const containerRef = createRef<HTMLDivElement>()
  render(
    <StationPopup
      station={{ ...STATION, ...overrides }}
      units="metric"
      style={{ left: 12, top: 24 }}
      containerRef={containerRef}
      onClose={onClose}
      onOpenStation={onOpenStation}
    />,
  )
  return { onClose, onOpenStation }
}

describe('StationPopup', () => {
  it('shows the station state, temperature, wind and precipitation', () => {
    renderPopup()

    expect(screen.getByRole('dialog', { name: 'Madrid' })).toBeInTheDocument()
    expect(screen.getByText('Cielo despejado (noche)')).toBeInTheDocument()
    expect(screen.getByText('8,3°')).toBeInTheDocument()
    expect(screen.getByText('5,6 km/h NO')).toBeInTheDocument()
    expect(screen.getByText('0,0 mm')).toBeInTheDocument()
  })

  it('closes on Escape without leaving the map', async () => {
    const { onClose } = renderPopup()

    await userEvent.keyboard('{Escape}')

    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('only leaves the map through "Abrir estación"', async () => {
    const { onOpenStation, onClose } = renderPopup()

    await userEvent.click(screen.getByRole('button', { name: 'Abrir estación' }))

    expect(onOpenStation).toHaveBeenCalledWith('Madrid')
    expect(onClose).not.toHaveBeenCalled()
  })

  it('renders a placeholder when the station has no value', () => {
    renderPopup({ temperature: null, wind_speed: null, wind_direction: null, precipitation: null })

    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(3)
  })
})
