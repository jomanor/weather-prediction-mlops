import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { predictionSchema, type Prediction } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import {
  describeRainRegime,
  humanizeModelName,
  LatestPrediction,
  PREDICTION_STALE_HOURS,
} from '@/features/station/LatestPrediction'

function makePrediction(overrides: Record<string, unknown>): Prediction {
  return predictionSchema.parse({
    city: 'Madrid',
    source_timestamp: '2026-09-25T09:00:00Z',
    prediction_timestamp: '2026-09-25T10:00:00Z',
    horizon_hours: 1,
    predicted_temperature: 22.1,
    observed_temperature: 21,
    ...overrides,
  })
}

function renderLatest(
  predictions: Prediction[],
  horizon = 1,
  currentTemperature: number | null = null,
  currentPrecipitation: number | null = null,
) {
  return render(
    <PreferencesProvider>
      <LatestPrediction
        predictions={predictions}
        horizon={horizon}
        currentTemperature={currentTemperature}
        currentPrecipitation={currentPrecipitation}
      />
    </PreferencesProvider>,
  )
}

describe('LatestPrediction interval readout (Contract 2)', () => {
  it('renders the interval range and its nominal level', () => {
    renderLatest([
      makePrediction({ temp_lower: 20.1, temp_upper: 24.1, interval_level: 0.8 }),
    ])

    expect(screen.getByText('Intervalo')).toBeInTheDocument()
    expect(screen.getByText(/20,1°.*24,1°/)).toBeInTheDocument()
    expect(screen.getByText('Nivel')).toBeInTheDocument()
    expect(screen.getByText('80%')).toBeInTheDocument()
  })

  it('hides the interval rows for a legacy prediction with null fields', () => {
    renderLatest([makePrediction({})])

    expect(screen.queryByText('Intervalo')).not.toBeInTheDocument()
    expect(screen.queryByText('Nivel')).not.toBeInTheDocument()
    // The rest of the panel still renders real values.
    expect(screen.getByText('Temp. prevista')).toBeInTheDocument()
    expect(screen.getByText('Lluvia prevista')).toBeInTheDocument()
  })

  it('does not fabricate a level when the interval has bounds but no level', () => {
    renderLatest([makePrediction({ temp_lower: 20.1, temp_upper: 24.1 })])
    expect(screen.getByText('Intervalo')).toBeInTheDocument()
    expect(screen.queryByText('Nivel')).not.toBeInTheDocument()
  })
})

describe('LatestPrediction picks the newest run and horizon', () => {
  it('shows the newest run row for the selected horizon, updating temp and rain together', () => {
    /* The API returns history oldest -> newest, so the older run comes first. */
    const rows = [
      makePrediction({
        source_timestamp: '2026-09-25T08:00:00Z',
        prediction_timestamp: '2026-09-25T08:05:00Z',
        horizon_hours: 3,
        predicted_temperature: 15,
        predicted_rain: 0.12,
      }),
      makePrediction({
        source_timestamp: '2026-09-25T10:00:00Z',
        prediction_timestamp: '2026-09-25T10:05:00Z',
        horizon_hours: 1,
        predicted_temperature: 22,
        predicted_rain: 0.22,
      }),
      makePrediction({
        source_timestamp: '2026-09-25T10:00:00Z',
        prediction_timestamp: '2026-09-25T10:05:00Z',
        horizon_hours: 3,
        predicted_temperature: 25,
        predicted_rain: 0.78,
      }),
    ]

    const { rerender } = renderLatest(rows, 1)
    expect(screen.getByTestId('predicted-temp-value')).toHaveTextContent('22,0°')
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('22%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Baja')

    rerender(
      <PreferencesProvider>
        <LatestPrediction predictions={rows} horizon={3} />
      </PreferencesProvider>,
    )
    expect(screen.getByTestId('predicted-temp-value')).toHaveTextContent('25,0°')
    expect(screen.queryByText('15,0°')).not.toBeInTheDocument()
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('78%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Alta')
    /* The +h selector chip is the one place the selected horizon is printed;
       the card does not repeat it as a badge when the row matches. */
    expect(screen.queryByText('+3 h')).not.toBeInTheDocument()
  })

  it('falls back to the newest row when the selected horizon is missing', () => {
    renderLatest(
      [
        makePrediction({
          prediction_timestamp: '2026-09-25T10:01:00Z',
          horizon_hours: 1,
          predicted_temperature: 21,
        }),
        makePrediction({
          prediction_timestamp: '2026-09-25T10:06:00Z',
          horizon_hours: 6,
          predicted_temperature: 26,
        }),
      ],
      3,
    )

    // Horizon 3 was not written; the newest prediction_timestamp wins safely.
    expect(screen.getByText('26,0°')).toBeInTheDocument()
    expect(screen.getByText('+6 h')).toBeInTheDocument()
  })

  it('renders the empty state when there are no predictions', () => {
    renderLatest([], 3)
    expect(screen.getByText('Sin predicciones para esta estación')).toBeInTheDocument()
  })
})

/**
 * S10: the age and the "Antigua" badge told the same freshness fact twice in a
 * header that already has one job. The badge is gone; the age keeps the number
 * and grows the words when the origin is past the threshold, so the stale state
 * is still announced in text (never colour alone) without a second chip.
 */
describe('LatestPrediction age and stale announcement', () => {
  const NOW = new Date('2026-09-25T12:00:00Z').getTime()

  afterEach(() => vi.useRealTimers())

  it('shows how old the origin observation is next to the horizon', () => {
    vi.useFakeTimers()
    vi.setSystemTime(NOW)
    renderLatest([
      makePrediction({
        source_timestamp: '2026-09-25T09:00:00Z',
        prediction_timestamp: '2026-09-25T10:00:00Z',
      }),
    ])
    expect(screen.getByText('hace 3 h')).toBeInTheDocument()
    expect(screen.queryByText(/origen de más de 12 h/)).not.toBeInTheDocument()
  })

  it('does not render a stale badge', () => {
    vi.useFakeTimers()
    vi.setSystemTime(NOW)
    renderLatest([makePrediction({ source_timestamp: new Date(NOW - 13 * 3_600_000).toISOString() })])
    expect(screen.queryByText('Antigua')).not.toBeInTheDocument()
  })

  it('pins the 12 h stale fallback the API also uses', () => {
    expect(PREDICTION_STALE_HOURS).toBe(12)
  })

  it('flags a legacy payload one hour past the 12 h threshold, not at 24 h', () => {
    vi.useFakeTimers()
    vi.setSystemTime(NOW)
    renderLatest([
      makePrediction({ source_timestamp: new Date(NOW - 13 * 3_600_000).toISOString() }),
    ])
    expect(screen.getByText(`origen de más de ${PREDICTION_STALE_HOURS} h`)).toBeInTheDocument()
  })

  it('marks a prediction older than the stale threshold without hiding it', () => {
    vi.useFakeTimers()
    vi.setSystemTime(NOW)
    renderLatest([
      makePrediction({
        source_timestamp: new Date(NOW - (PREDICTION_STALE_HOURS + 6) * 3_600_000).toISOString(),
      }),
    ])
    expect(screen.getByText(`hace ${PREDICTION_STALE_HOURS + 6} h`)).toBeInTheDocument()
    expect(screen.getByText(`origen de más de ${PREDICTION_STALE_HOURS} h`)).toBeInTheDocument()
    expect(screen.getByText('Temp. prevista')).toBeInTheDocument()
    expect(screen.getByText('Lluvia prevista')).toBeInTheDocument()
  })
})

describe('LatestPrediction co-equal temperature and rain ML forecast blocks', () => {
  it('uses refined co-equal text-h1 numeric scale for both forecasts and never duplicates text-display', () => {
    const { container } = renderLatest([
      makePrediction({ predicted_temperature: 22.4, predicted_rain: 0.74 }),
    ])
    expect(container.querySelector('.text-display')).toBeNull()
    expect(screen.getByTestId('predicted-temp-value').className).toContain('text-h1')
    expect(screen.getByTestId('predicted-rain-value').className).toContain('text-h1')
  })

  it('renders a signed delta badge against current observed temperature', () => {
    renderLatest([makePrediction({ predicted_temperature: 22.4, observed_temperature: 21.0 })], 1, 21.0)
    expect(screen.getByTestId('forecast-delta-badge')).toHaveTextContent('+1,4 °C')

    renderLatest([makePrediction({ predicted_temperature: 19.2, observed_temperature: 20.0 })], 1, 20.0)
    const badges = screen.getAllByTestId('forecast-delta-badge')
    expect(badges[1]).toHaveTextContent('−0,8 °C')
  })

  it('falls back to currentTemperature (referenceTemp) for Observado origen when observed_temperature is null', () => {
    renderLatest([makePrediction({ predicted_temperature: 22.8, observed_temperature: null })], 1, 21.4)
    const term = screen.getByText('Observado origen')
    const valueCell = term.parentElement?.querySelector('dd')
    expect(valueCell).toHaveTextContent('21,4°')
  })

  it('renders the visual conformal uncertainty interval track with mono ticks', () => {
    renderLatest([
      makePrediction({
        predicted_temperature: 22.1,
        temp_lower: 20.1,
        temp_upper: 24.1,
        interval_level: 0.8,
      }),
    ])
    const track = screen.getByTestId('conformal-interval-track')
    expect(track).toHaveAttribute('role', 'img')
    expect(screen.getByText('±2,0 °C')).toBeInTheDocument()
  })

  it('classifies calibrated rain probabilities into semantic regimes', () => {
    expect(describeRainRegime(null)).toBeNull()
    expect(describeRainRegime(8)).toEqual({ label: 'Seco', tone: 'neutral' })
    expect(describeRainRegime(24)).toEqual({ label: 'Baja', tone: 'ok' })
    expect(describeRainRegime(52)).toEqual({ label: 'Posible', tone: 'warn' })
    expect(describeRainRegime(74)).toEqual({ label: 'Alta', tone: 'accent' })
  })

  it('renders the prominent rain ML block with regime pill, 50% marker, observed rain and rain model badge', () => {
    renderLatest(
      [
        makePrediction({
          predicted_rain: 0.74,
          temp_model_name: 'temp_prediction_1h_ElasticNet',
          rain_model_name: 'rain_prediction_1h_HistGradientBoostingClassifier',
        }),
      ],
      1,
      21.0,
      2.4,
    )

    const rainBlock = screen.getByTestId('prediction-rain-block')
    expect(within(rainBlock).getByText('Lluvia prevista')).toBeInTheDocument()
    expect(within(rainBlock).getByTestId('predicted-rain-value')).toHaveTextContent('74%')
    expect(within(rainBlock).getByTestId('rain-regime-badge')).toHaveTextContent('Alta')
    expect(within(rainBlock).getByTestId('rain-threshold-marker')).toBeInTheDocument()
    expect(within(rainBlock).getByText('Umbral 50%')).toBeInTheDocument()
    expect(within(rainBlock).getByTestId('observed-rain-context')).toHaveTextContent('2,4 mm')
    expect(within(rainBlock).getByText('HistGBT')).toBeInTheDocument()

    const bar = screen.getByRole('progressbar', { name: 'Probabilidad de lluvia' })
    expect(bar).toHaveAttribute('aria-valuenow', '74')
    expect(screen.queryByText('0,74')).not.toBeInTheDocument()
  })

  it('formats low rain probability as a real percentage with Seco regime', () => {
    renderLatest([makePrediction({ predicted_rain: 0.07 })])
    expect(screen.getByTestId('predicted-rain-value')).toHaveTextContent('7%')
    expect(screen.getByTestId('rain-regime-badge')).toHaveTextContent('Seco')
    expect(screen.queryByText('0,07')).not.toBeInTheDocument()
    const bar = screen.getByRole('progressbar', { name: 'Probabilidad de lluvia' })
    expect(bar).toHaveAttribute('aria-valuenow', '7')
  })

  it('humanizes actual serving model names for both targets and never hardcodes GBT', () => {
    expect(humanizeModelName('temp_prediction_1h_ElasticNet')).toBe('ElasticNet')
    expect(humanizeModelName('rain_prediction_24h_HistGradientBoostingClassifier')).toBe('HistGBT')
    expect(humanizeModelName('rain_prediction_6h_LogisticRegression')).toBe('LogisticRegression')
    expect(humanizeModelName('temp_prediction_6h_RandomForestRegressor')).toBe('RandomForest')
    expect(humanizeModelName('temp_1h_gbt')).toBe('Gradient Boosting')

    renderLatest([
      makePrediction({
        temp_model_name: 'temp_prediction_1h_ElasticNet',
        rain_model_name: 'rain_prediction_1h_HistGradientBoostingClassifier',
      }),
    ])
    expect(screen.getByText('ElasticNet')).toBeInTheDocument()
    expect(screen.getByText('HistGBT')).toBeInTheDocument()
    expect(screen.getByText('ElasticNet / HistGBT')).toBeInTheDocument()
    expect(screen.queryByText(/^GBT$/)).not.toBeInTheDocument()
  })

  it('keeps raw model lineage behind a collapsible disclosure until expanded', async () => {
    renderLatest(
      [
        makePrediction({
          source_timestamp: '2026-09-25T09:00:00Z',
          prediction_timestamp: '2026-09-25T09:05:00Z',
          horizon_hours: 3,
          temp_model_name: 'temp_prediction_3h_ElasticNet',
          temp_model_version: '20260925_090000',
          rain_model_name: 'rain_prediction_3h_RandomForestClassifier',
          rain_model_version: '20260925_090100',
        }),
      ],
      3,
    )

    const toggle = screen.getByRole('button', { name: /Linaje del modelo/ })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByText('temp_prediction_3h_ElasticNet')).not.toBeInTheDocument()
    expect(screen.queryByText('20260925_090000')).not.toBeInTheDocument()

    await userEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText('temp_prediction_3h_ElasticNet')).toBeInTheDocument()
    expect(screen.getByText('20260925_090000')).toBeInTheDocument()
    expect(screen.getByText('rain_prediction_3h_RandomForestClassifier')).toBeInTheDocument()
    expect(screen.getByText('20260925_090100')).toBeInTheDocument()
    expect(screen.getByText('Emitida')).toBeInTheDocument()
    expect(screen.getByText('Objetivo válido')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Abrir registro en Sistema/ })).toHaveAttribute(
      'href',
      '/sistema?tab=modelos',
    )
  })
})
