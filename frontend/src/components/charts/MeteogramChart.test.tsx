import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'

import type { Prediction, WeatherPoint } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { MeteogramChart } from '@/components/charts/MeteogramChart'

const BASE = Date.UTC(2026, 5, 14, 12, 0, 0)

function obs(hoursOffset: number, overrides: Partial<WeatherPoint> = {}): WeatherPoint {
  return {
    city: 'Madrid',
    latitude: 40.42,
    longitude: -3.7,
    temperature: 20,
    apparent_temperature: 19,
    humidity: 50,
    pressure: 1015,
    wind_speed: 14,
    wind_direction: 315,
    precipitation: 0,
    cloud_cover: 35,
    weather_code: 1,
    is_day: 1,
    observed_at: new Date(BASE + hoursOffset * 3_600_000).toISOString(),
    ...overrides,
  }
}

const POINTS: WeatherPoint[] = [
  obs(-2, { temperature: 16.5, apparent_temperature: 15.8, is_day: 0, cloud_cover: 75, precipitation: 0.8 }),
  obs(-1, { temperature: 18.0, apparent_temperature: 17.2, is_day: 1, cloud_cover: 50, precipitation: 0.2 }),
  obs(0, { temperature: 21.4, apparent_temperature: 20.8, is_day: 1, cloud_cover: 35, precipitation: 0 }),
]

const PREDICTIONS: Prediction[] = [
  {
    city: 'Madrid',
    source_timestamp: POINTS[2].observed_at,
    prediction_timestamp: POINTS[2].observed_at,
    horizon_hours: 3,
    predicted_temperature: 23.0,
    predicted_rain: 0.42,
    observed_temperature: null,
    temp_lower: 21.5,
    temp_upper: 24.5,
    interval_level: 0.8,
    temp_model_name: 'temp_h3',
    temp_model_version: 'v1',
    rain_model_name: 'rain_h3',
    rain_model_version: 'v1',
    source_age_hours: 0.1,
    stale: false,
  },
  {
    city: 'Madrid',
    source_timestamp: POINTS[2].observed_at,
    prediction_timestamp: POINTS[2].observed_at,
    horizon_hours: 6,
    predicted_temperature: 18.2,
    predicted_rain: 0.65,
    observed_temperature: null,
    temp_lower: 16.4,
    temp_upper: 20.0,
    interval_level: 0.8,
    temp_model_name: 'temp_h6',
    temp_model_version: 'v1',
    rain_model_name: 'rain_h6',
    rain_model_version: 'v1',
    source_age_hours: 0.1,
    stale: false,
  },
]

beforeEach(() => {
  localStorage.clear()
})

describe('MeteogramChart', () => {
  it('renders the 4-band synchronized SVG, Sensación toggle, and keyboard scrubbing into ML forecast', async () => {
    render(
      <PreferencesProvider>
        <MeteogramChart points={POINTS} predictions={PREDICTIONS} city="Madrid" />
      </PreferencesProvider>,
    )

    expect(screen.getByRole('img', { name: /Meteograma sincronizado/ })).toBeInTheDocument()
    const readout = screen.getByTestId('meteogram-readout')
    expect(readout).toHaveTextContent('21,4°')
    expect(readout).toHaveTextContent('Nubes 35%')

    /* Sensación toggle enables apparent temperature overlay. */
    const toggle = screen.getByRole('button', { name: 'Sensación' })
    expect(toggle).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-pressed', 'true')

    /* ArrowRight steps into the +3 h ML forecast row with CI 80% and rain prob. */
    const region = screen.getByRole('region', { name: /Meteograma de Madrid/ })
    expect(region.className).toContain('overflow-hidden')
    expect(region.className).not.toContain('overflow-x-auto')
    region.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(readout).toHaveTextContent('Predicción +3 h')
    expect(readout).toHaveTextContent('23,0°')
    expect(readout).toHaveTextContent('Prob. lluvia 42%')
  })

  it('converts temperature, wind and rain to imperial units without leaking °C or km/h', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    render(
      <PreferencesProvider>
        <MeteogramChart points={POINTS} predictions={PREDICTIONS} city="Madrid" />
      </PreferencesProvider>,
    )

    const readout = screen.getByTestId('meteogram-readout')
    expect(readout.textContent).toContain('mph')
    expect(readout.textContent).toContain('in')
    expect(readout.textContent).not.toContain('km/h')
    expect(screen.queryByText('°C')).toBeNull()
  })

  it('places the temperature unit cleanly above the top tick and enforces >= 26 px spacing on dense rain labels', () => {
    /* 16 consecutive observed hours with heavy consecutive rain + 6 close forecast bars. */
    const densePoints: WeatherPoint[] = Array.from({ length: 16 }, (_, idx) =>
      obs(idx - 15, {
        temperature: 12 + (idx % 6) * 2,
        precipitation: idx >= 4 && idx <= 8 ? [1.5, 2.2, 2.6, 2.3, 1.5][idx - 4] : 0,
      }),
    )
    const densePredictions: Prediction[] = [1, 2, 3, 4, 5, 6].map((h) => ({
      ...PREDICTIONS[0],
      source_timestamp: densePoints[densePoints.length - 1].observed_at,
      prediction_timestamp: densePoints[densePoints.length - 1].observed_at,
      horizon_hours: h,
      predicted_rain: h === 3 ? 0.45 : 0.27,
    }))

    const { container } = render(
      <PreferencesProvider>
        <MeteogramChart points={densePoints} predictions={densePredictions} city="Madrid" />
      </PreferencesProvider>,
    )

    const svg = container.querySelector('svg')!
    const unitNode = Array.from(svg.querySelectorAll('text')).find((el) => el.textContent === '°C')
    expect(unitNode).toBeDefined()
    const unitY = Number(unitNode!.getAttribute('y'))
    /* Top temperature tick sits at y = TEMP_TOP (58); unit must sit cleanly above it without touching. */
    expect(unitY).toBeLessThanOrEqual(52)

    /* Rain bar labels prioritize peaks (2,6 and 45%) and keep >= 26 px horizontal gap. */
    const rainLabels = Array.from(svg.querySelectorAll<SVGTextElement>('text[data-rain-label]'))
    expect(rainLabels.length).toBeGreaterThanOrEqual(2)
    expect(rainLabels.some((el) => el.textContent === '2,6')).toBe(true)
    expect(rainLabels.some((el) => el.textContent === '45%')).toBe(true)

    const xs = rainLabels.map((el) => Number(el.getAttribute('x'))).sort((a, b) => a - b)
    for (let i = 1; i < xs.length; i += 1) {
      expect(xs[i] - xs[i - 1]).toBeGreaterThanOrEqual(26)
    }
  })

  it('shows an honest empty state when there are no observations', () => {
    render(
      <PreferencesProvider>
        <MeteogramChart points={[]} />
      </PreferencesProvider>,
    )
    expect(screen.getByText(/Sin observaciones suficientes/)).toBeInTheDocument()
  })
})
