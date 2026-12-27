import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'

import type { WeatherPoint, WindRoseSector } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { WindRose, computeWindRoseRings } from '@/components/charts/WindRose'

const SECTORS: WindRoseSector[] = [
  { sector: 0, count: 318, mean_speed: 24.5 }, // N
  { sector: 4, count: 120, mean_speed: 14.0 }, // E
  { sector: 10, count: 62, mean_speed: 32.0 }, // SO
]

function makePoint(index: number, wind_speed: number, wind_direction: number): WeatherPoint {
  return {
    city: 'Bilbao',
    latitude: 43.26,
    longitude: -2.93,
    temperature: 16,
    apparent_temperature: 15,
    humidity: 70,
    pressure: 1015,
    wind_speed,
    wind_direction,
    precipitation: 0,
    cloud_cover: 40,
    weather_code: 2,
    is_day: 1,
    observed_at: new Date(Date.UTC(2026, 4, 10, index, 0, 0)).toISOString(),
  }
}

function renderRose(sectors: readonly WindRoseSector[] = SECTORS) {
  return render(
    <PreferencesProvider>
      <WindRose sectors={sectors} />
    </PreferencesProvider>,
  )
}

beforeEach(() => {
  localStorage.clear()
})

describe('computeWindRoseRings', () => {
  it('always produces unique ascending integer ticks without fractional decimals', () => {
    for (const peak of [1, 2, 3, 7, 10, 25, 99, 318, 1250]) {
      const { scaleMax, rings } = computeWindRoseRings(peak)
      expect(scaleMax).toBeGreaterThanOrEqual(peak)
      expect(rings.length).toBeGreaterThanOrEqual(1)
      expect(rings.length).toBeLessThanOrEqual(4)
      const values = rings.map((ring) => ring.value)
      for (const value of values) expect(Number.isInteger(value)).toBe(true)
      expect(new Set(values).size).toBe(values.length)
      expect(rings.at(-1)?.value).toBe(scaleMax)
    }
  })
})

describe('WindRose', () => {
  it('renders legible 11-12 px SVG labels, calm donut, resultant vector, and integer ring ticks', () => {
    renderRose()

    const ringTicks = screen.getAllByTestId('wind-rose-ring-tick')
    expect(ringTicks.map((el) => el.textContent)).toEqual(['100', '200', '300', '400'])
    for (const tick of ringTicks) {
      expect(Number(tick.getAttribute('font-size'))).toBeGreaterThanOrEqual(11)
      expect(tick.textContent).not.toContain(',')
    }

    const cardinals = screen.getAllByTestId('wind-rose-cardinal')
    expect(cardinals.map((el) => el.textContent)).toEqual(['N', 'E', 'S', 'O'])
    for (const cardinal of cardinals) {
      expect(Number(cardinal.getAttribute('font-size'))).toBeGreaterThanOrEqual(12)
    }

    expect(screen.getByTestId('wind-rose-calm-donut')).toHaveTextContent('0%')
    expect(screen.getByTestId('wind-rose-vector')).toBeInTheDocument()
  })

  it('shows the dominant sector + Beaufort badge by default and updates on tap/keyboard selection', async () => {
    renderRose()

    const readout = screen.getByTestId('wind-rose-readout')
    expect(within(readout).getByText('Dominante')).toBeInTheDocument()
    expect(within(readout).getByText('N')).toBeInTheDocument()
    expect(within(readout).getByText('318 obs (64%)')).toBeInTheDocument()
    expect(within(readout).getByText('24,5 km/h')).toBeInTheDocument()
    expect(within(readout).getByText(/Moderado · Bft 4/)).toBeInTheDocument()

    const swButton = screen.getByRole('button', { name: /Sector SO/ })
    await userEvent.click(swButton)

    expect(swButton).toHaveAttribute('aria-pressed', 'true')
    expect(within(readout).getByText('Sector')).toBeInTheDocument()
    expect(within(readout).getByText('SO')).toBeInTheDocument()
    expect(within(readout).getByText('62 obs (12%)')).toBeInTheDocument()
    expect(within(readout).getByText('32,0 km/h')).toBeInTheDocument()
    expect(within(readout).getByText(/Fuerte · Bft 5–6/)).toBeInTheDocument()

    /* Arrow navigation cycles sectors from the keyboard. */
    await userEvent.keyboard('{ArrowRight}')
    expect(screen.getByRole('button', { name: /Sector N:/ })).toHaveFocus()
  })

  it('builds stacked Beaufort bands, Calm % donut, and max gust directly from hourly points', () => {
    render(
      <PreferencesProvider>
        <WindRose
          points={[
            makePoint(0, 2.0, 90), // calm
            makePoint(1, 10.0, 315), // NO breeze
            makePoint(2, 24.0, 315), // NO moderate
            makePoint(3, 46.5, 315), // NO strong
          ]}
        />
      </PreferencesProvider>,
    )

    expect(screen.getByTestId('wind-rose-calm-donut')).toHaveTextContent('25%')
    const readout = screen.getByTestId('wind-rose-readout')
    expect(within(readout).getByText('NO')).toBeInTheDocument()
    expect(within(readout).getByText(/Máx 46,5 km\/h/)).toBeInTheDocument()
    expect(within(readout).getByText(/Dirección muy constante/)).toBeInTheDocument()
    /* Stacked 3-band petal group inside SVG. */
    expect(screen.getByTestId('wind-rose-sector-NO').querySelectorAll('path')).toHaveLength(3)
  })

  it('converts wind speed readout and Beaufort legend to mph under imperial units', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    renderRose()

    const readout = screen.getByTestId('wind-rose-readout')
    expect(readout.textContent).toContain('mph')
    expect(readout.textContent).not.toContain('km/h')
    expect(screen.getByLabelText('Escala de velocidad del viento')).toHaveTextContent('mph')
  })

  it('renders an honest empty state when all sector counts are zero', () => {
    renderRose([{ sector: 0, count: 0, mean_speed: null }])
    expect(
      screen.getByText('Sin observaciones de viento en la ventana seleccionada.'),
    ).toBeInTheDocument()
  })
})
