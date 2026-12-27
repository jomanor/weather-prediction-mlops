import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'

import type { WeatherPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { BarometerGauge } from '@/components/charts/BarometerGauge'

const BASE = Date.UTC(2026, 10, 12, 12, 0, 0)

function pt(hoursAgo: number, pressure: number): WeatherPoint {
  return {
    city: 'Bilbao',
    latitude: 43.26,
    longitude: -2.93,
    temperature: 14,
    apparent_temperature: 13,
    humidity: 78,
    pressure,
    wind_speed: 22,
    wind_direction: 300,
    precipitation: 0.4,
    cloud_cover: 80,
    weather_code: 61,
    is_day: 1,
    observed_at: new Date(BASE - hoursAgo * 3_600_000).toISOString(),
  }
}

const FALLING_POINTS = [pt(12, 1012.0), pt(6, 1008.0), pt(3, 1004.5), pt(0, 1001.2)]

beforeEach(() => {
  localStorage.clear()
})

describe('BarometerGauge', () => {
  it('renders the 985..1040 hPa SVG arc, plain-Spanish 3h tendency badge, and scrubbable barograph', async () => {
    render(
      <PreferencesProvider>
        <BarometerGauge points={FALLING_POINTS} city="Bilbao" />
      </PreferencesProvider>,
    )

    expect(screen.getByRole('img', { name: /Barómetro de Bilbao/ })).toBeInTheDocument()
    expect(screen.getByText('Bajando rápido')).toBeInTheDocument()
    expect(screen.getByText('Bajas presiones (borrasca)')).toBeInTheDocument()
    expect(screen.getByTestId('barometer-readout')).toHaveTextContent('1001,2 hPa')

    const traceRegion = screen.getByRole('region', { name: 'Barógrafo de presión' })
    traceRegion.focus()
    await userEvent.keyboard('{Home}')
    expect(screen.getByTestId('barometer-readout')).toHaveTextContent('1012,0 hPa')
  })

  it('converts pressure dial and barograph to inHg under imperial units', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    render(
      <PreferencesProvider>
        <BarometerGauge points={FALLING_POINTS} city="Bilbao" />
      </PreferencesProvider>,
    )

    expect(screen.getByTestId('barometer-readout')).toHaveTextContent('inHg')
    expect(screen.getByTestId('barometer-readout').textContent).not.toContain('hPa')
  })

  it('renders an honest empty state when pressure is missing', () => {
    render(
      <PreferencesProvider>
        <BarometerGauge points={[]} />
      </PreferencesProvider>,
    )
    expect(screen.getByText(/Sin lecturas de presión atmosférica/)).toBeInTheDocument()
  })
})
