import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'

import type { WeatherPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { ComfortChart } from '@/components/charts/ComfortChart'

const POINTS: WeatherPoint[] = [
  {
    city: 'Valencia',
    latitude: 39.47,
    longitude: -0.38,
    temperature: 24.0,
    apparent_temperature: 25.4,
    humidity: 72,
    pressure: 1015,
    wind_speed: 8,
    wind_direction: 110,
    precipitation: 0,
    cloud_cover: 20,
    weather_code: 1,
    is_day: 1,
    observed_at: '2026-07-10T10:00:00Z',
  },
  {
    city: 'Valencia',
    latitude: 39.47,
    longitude: -0.38,
    temperature: 28.0,
    apparent_temperature: 31.2,
    humidity: 68,
    pressure: 1014,
    wind_speed: 10,
    wind_direction: 120,
    precipitation: 0,
    cloud_cover: 15,
    weather_code: 0,
    is_day: 1,
    observed_at: '2026-07-10T14:00:00Z',
  },
]

beforeEach(() => {
  localStorage.clear()
})

describe('ComfortChart', () => {
  it('renders Air Temp, Feels-Like, Dew Point, 4-band comfort gauge, and keyboard scrubbing', async () => {
    render(
      <PreferencesProvider>
        <ComfortChart points={POINTS} city="Valencia" />
      </PreferencesProvider>,
    )

    expect(screen.getByTestId('comfort-gauge')).toBeInTheDocument()
    /* 28 °C at 68% RH -> dew point ~21.6 °C -> Bochorno. */
    expect(screen.getAllByText('Bochorno').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByTestId('comfort-readout')).toHaveTextContent('Temp 28,0°')
    expect(screen.getByTestId('comfort-readout')).toHaveTextContent('Sens. 31,2°')

    const region = screen.getByRole('region', { name: /Evolución térmica y punto de rocío/ })
    region.focus()
    await userEvent.keyboard('{ArrowLeft}')
    expect(screen.getByTestId('comfort-readout')).toHaveTextContent('Temp 24,0°')
  })

  it('converts comfort scale and readouts to °F under imperial units', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    render(
      <PreferencesProvider>
        <ComfortChart points={POINTS} city="Valencia" />
      </PreferencesProvider>,
    )

    expect(screen.getByText(/Escala de punto de rocío \(°F\)/)).toBeInTheDocument()
    expect(screen.getByTestId('comfort-readout')).toHaveTextContent('Temp 82,4°')
    expect(screen.queryByText(/°C/)).toBeNull()
  })

  it('renders an honest empty state when points are empty', () => {
    render(
      <PreferencesProvider>
        <ComfortChart points={[]} />
      </PreferencesProvider>,
    )
    expect(screen.getByText(/Sin observaciones de temperatura y humedad/)).toBeInTheDocument()
  })
})
