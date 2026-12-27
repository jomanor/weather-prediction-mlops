import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  useModels,
  useModelsFull,
  useModelsShadow,
  useModelsVerification,
} from '@/features/system/queries'
import {
  MODEL_COLUMNS,
  ModelsPanel,
  formatModelVersion,
  modelAlgorithm,
  sortModels,
  stageLabel,
} from '@/features/system/components/ModelsPanel'
import { buildChampionMatrix, shortAlgorithm } from '@/features/system/components/ChampionMatrix'

vi.mock('@/features/system/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/features/system/queries')>()
  return {
    ...actual,
    useModels: vi.fn(),
    useModelsFull: vi.fn(),
    useModelsVerification: vi.fn(),
    useModelsShadow: vi.fn(),
  }
})

const mocked = vi.mocked(useModels)
const mockedFull = vi.mocked(useModelsFull)
const mockedVerification = vi.mocked(useModelsVerification)
const mockedShadow = vi.mocked(useModelsShadow)

const MODEL = {
  name: 'gbt_temperature_24h',
  version: 'v42',
  target: 'temperature',
  horizon_hours: 24,
  created_at: '2026-09-25T12:00:00Z',
  metrics: {
    rmse: 1.2345,
    mae: 1.2345,
    r2: 0.8765,
    skill_score: 0.5321,
    persistence_rmse: 2.3456,
    climatology_rmse: 3.4567,
    brier: 0.1234,
    persistence_brier: 0.2345,
    prevalence: 0.1834,
    coverage: 0.9123,
    auc_roc: 0.8452,
    auc_pr: 0.6123,
  },
  split: {
    kind: 'temporal',
    train_end: '2026-08-01T00:00:00Z',
    val_end: null,
    test_start: '2026-09-01T00:00:00Z',
  },
  interval: { level: 0.9, lower_offset: -1.2345, upper_offset: 1.4345 },
  diagnostics: {
    by_city: [],
    by_hour_of_day: [],
    by_rain_bucket: [],
    drift_psi: { temperature: 0.1234 },
  },
  commit: 'abc123def4567890',
  stage: 'production',
  feature_importance: [],
}

function mockModels(models: unknown[] = [MODEL], fullModels?: unknown[]) {
  mocked.mockReturnValue({
    data: { count: models.length, models },
    isLoading: false,
    isError: false,
    isFetching: false,
    error: null,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useModels>)

  mockedFull.mockReturnValue({
    data: { count: (fullModels ?? models).length, models: fullModels ?? models },
    isLoading: false,
    isError: false,
    isFetching: false,
    error: null,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useModelsFull>)
}

function mockLiveTelemetry(verification: unknown = null, shadow: unknown = null) {
  mockedVerification.mockReturnValue({
    data: verification,
    isLoading: false,
    isError: false,
    error: null,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useModelsVerification>)

  mockedShadow.mockReturnValue({
    data: shadow,
    isLoading: false,
    isError: false,
    error: null,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useModelsShadow>)
}

function registryTable() {
  return within(screen.getByRole('region', { name: 'Modelos registrados' }))
}

beforeEach(() => {
  localStorage.clear()
  mocked.mockReset()
  mockedFull.mockReset()
  mockedVerification.mockReset()
  mockedShadow.mockReset()
  mockLiveTelemetry()
})

afterEach(() => {
  localStorage.clear()
})

describe('ModelsPanel stage labels and filters', () => {
  it('names the lifecycle stages in Spanish', () => {
    expect(stageLabel('production')).toBe('Producción')
    expect(stageLabel('staging')).toBe('Staging')
    expect(stageLabel('superseded')).toBe('Sustituido')
    expect(stageLabel('none')).toBe('Sin estado')
    expect(stageLabel('quarantined')).toBe('quarantined')
  })

  it('reads the drift badge from the slim payload maximum, not a slice block', () => {
    mockModels([{ ...MODEL, diagnostics: undefined, drift_psi_max: 0.31 }])
    render(<ModelsPanel />)

    expect(registryTable().getByTitle(/PSI máx\. 0,31/)).toHaveTextContent('Deriva')
  })

  it('prints mapped stages and filters rows via the stage Segmented tabs', async () => {
    const user = userEvent.setup()
    mockModels([
      { ...MODEL, name: 'temp_prediction_1h_ElasticNet', horizon_hours: 1, stage: 'production' },
      { ...MODEL, name: 'temp_prediction_3h_RandomForest', horizon_hours: 3, stage: 'staging' },
      { ...MODEL, name: 'temp_prediction_6h_HistGradientBoosting', horizon_hours: 6, stage: 'superseded' },
    ])
    render(<ModelsPanel />)

    expect(registryTable().getByText('Producción')).toBeInTheDocument()
    expect(registryTable().getByText('Staging')).toBeInTheDocument()
    expect(registryTable().getByText('Sustituido')).toBeInTheDocument()
    expect(screen.queryByText('production')).not.toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Staging (1)' }))
    expect(registryTable().getByText(/RandomForest/)).toBeInTheDocument()
    expect(registryTable().queryByText(/ElasticNet/)).not.toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Sustituidos (1)' }))
    expect(registryTable().getByText(/HistGBT/)).toBeInTheDocument()
    expect(registryTable().queryByText(/RandomForest/)).not.toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: 'Producción (1)' }))
    expect(registryTable().getByText(/ElasticNet/)).toBeInTheDocument()
    expect(registryTable().queryByText(/HistGBT/)).not.toBeInTheDocument()
  })
})

describe('ModelsPanel precision and adaptive rain metrics', () => {
  it('prints each metric at its canonical precision in the row', () => {
    mockModels()
    render(<ModelsPanel />)

    const table = registryTable()
    expect(table.getAllByText('1,23')).toHaveLength(2)
    expect(table.queryByText('1,235')).not.toBeInTheDocument()
    expect(table.getByText('0,53')).toBeInTheDocument()
    expect(table.getByText('0,88')).toBeInTheDocument()
    expect(table.getByText('91%')).toBeInTheDocument()
    expect(table.getByText('obj. 90%')).toBeInTheDocument()
    expect(table.queryByText('n90%')).toBeNull()
  })

  it('renders Brier, AUC ROC, AUC PR and prevalence on rain rows instead of four dashes', () => {
    mockModels([
      {
        ...MODEL,
        name: 'rain_prediction_1h_RandomForest',
        target: 'rain',
        horizon_hours: 1,
        metrics: {
          rmse: null,
          mae: null,
          r2: null,
          coverage: null,
          brier: 0.041,
          auc_roc: 0.892,
          auc_pr: 0.631,
          prevalence: 0.048,
          skill_score: 0.34,
          skill_reference: 'climatology_brier',
        },
        interval: null,
      },
    ])
    render(<ModelsPanel />)

    const table = registryTable()
    expect(table.getByText('Lluvia +1h · RandomForest')).toBeInTheDocument()
    expect(table.getByText('0,04')).toBeInTheDocument()
    expect(table.getByText('0,89')).toBeInTheDocument()
    expect(table.getByText('0,63')).toBeInTheDocument()
    expect(table.getByText('4,8%')).toBeInTheDocument()
  })

  it('expands into a rich Model Card with feature importance, params, lineage and promotion audit', async () => {
    const enriched = {
      ...MODEL,
      name: 'temp_prediction_1h_ElasticNet',
      horizon_hours: 1,
      artifact_format: 'joblib-v1',
      feature_importance: [
        { name: 'temperature', importance: 0.42 },
        { name: 'pressure_change_3h', importance: 0.18 },
      ],
      params: { alpha: 0.1, l1_ratio: 0.2, target_mode: 'residual_over_persistence_baseline' },
      data_snapshot: {
        rows: 58400,
        from: '2026-06-01T00:00:00Z',
        to: '2026-12-16T00:00:00Z',
        cities: 14,
        feature_count: 96,
      },
      lineage: {
        artifact_sha256: 'a1b2c3d4e5f67890abcd',
        artifact_bytes: 412800,
        sklearn: '1.6.1',
      },
      promotion: {
        promoted_at: '2026-12-16T08:15:00Z',
        promoted_by: 'jomanor',
        superseded_at: null,
        superseded_via: null,
        reason: null,
      },
    }
    mockModels([MODEL], [enriched])
    mockModels([enriched])
    render(<ModelsPanel />)

    await userEvent.click(screen.getByRole('button', { name: 'Mostrar detalles' }))

    expect(screen.queryByText('Skill score')).not.toBeInTheDocument()
    expect(screen.queryByText('0,532')).not.toBeInTheDocument()
    expect(screen.getByText('RMSE persistencia')).toBeInTheDocument()
    expect(screen.getByText('2,35')).toBeInTheDocument()
    expect(screen.getByText('Offsets intervalo')).toBeInTheDocument()
    expect(screen.getByText('Importancia de variables (top 2)')).toBeInTheDocument()
    expect(screen.getByText('pressure_change_3h')).toBeInTheDocument()
    expect(screen.getByText('Hiperparámetros ganadores')).toBeInTheDocument()
    expect(screen.getByText('l1_ratio')).toBeInTheDocument()
    const longParam = screen.getByText('residual_over_persistence_baseline')
    expect(longParam.className).toContain('break-words')
    expect(longParam.className).toContain('min-w-0')
    expect(screen.getByText('a1b2c3d4e5f6')).toBeInTheDocument()
    expect(screen.getByText('jomanor')).toBeInTheDocument()

    expect(registryTable().getAllByText('0,53')).toHaveLength(1)
  })

  it('fits all default visible desktop registry columns inside 720 px with zero horizontal overflow', () => {
    const desktopExpanderPx = 32
    const visibleWidth =
      desktopExpanderPx +
      MODEL_COLUMNS.filter((column) => !column.hidden).reduce(
        (sum, column) => sum + column.width,
        0,
      )
    const allWidth =
      36 + MODEL_COLUMNS.reduce((sum, column) => sum + column.width, 0)
    expect(visibleWidth).toBeLessThanOrEqual(720)
    expect(allWidth).toBeLessThanOrEqual(1140)
  })

  it('uses proportional 100% <col> widths including the expander and never overflows even with all 11 columns enabled', async () => {
    const user = userEvent.setup()
    mockModels()
    render(<ModelsPanel />)

    const region = screen.getByRole('region', { name: 'Modelos registrados' })
    expect(region.className).toContain('sm:overflow-x-hidden')

    const readColPercents = () => {
      const cols = Array.from(region.querySelectorAll<HTMLTableColElement>('colgroup col'))
      return cols.map((col) => {
        expect(col.style.width).toMatch(/%$/)
        return Number.parseFloat(col.style.width)
      })
    }

    const defaultPercents = readColPercents()
    expect(defaultPercents.reduce((sum, pct) => sum + pct, 0)).toBeCloseTo(100, 5)

    /* Filter inputs must never exceed their cell width. */
    for (const input of region.querySelectorAll<HTMLInputElement>('thead input[type="search"]')) {
      expect(input.className).toContain('w-full')
      expect(input.className).toContain('min-w-0')
      expect(input.className).toContain('max-w-full')
    }

    /* Enable every hidden column via the Columnas menu: sum of all 12 <col> (expander + 11 columns) remains 100%. */
    await user.click(screen.getByRole('button', { name: 'Columnas' }))
    const menu = screen.getByRole('group', { name: 'Columnas de la tabla' })
    for (const checkbox of within(menu).getAllByRole('checkbox')) {
      if (!(checkbox as HTMLInputElement).checked) {
        await user.click(checkbox)
      }
    }

    const allPercents = readColPercents()
    expect(allPercents).toHaveLength(MODEL_COLUMNS.length + 1)
    expect(allPercents.reduce((sum, pct) => sum + pct, 0)).toBeCloseTo(100, 5)
    expect(region.className).toContain('sm:overflow-x-hidden')

    await user.keyboard('{Escape}')

    /* Resizing a column switches cleanly to explicit px widths with internal overflow-x-auto containment. */
    const separator = within(region).getByRole('separator', { name: 'Cambiar ancho de Skill' })
    separator.focus()
    fireEvent.keyDown(separator, { key: 'ArrowRight' })

    expect(region.className).toContain('overflow-x-auto')
    expect(region.className).not.toContain('sm:overflow-x-hidden')
    const skillCol = region.querySelector<HTMLTableColElement>('col[data-col-id="skill"]')
    expect(skillCol?.style.width).toBe('74px')
  })
})

describe('ChampionMatrix and LiveTelemetryStrip', () => {
  it('displays real algorithm badges and challenger delta, and clicking a cell filters and opens its Model Card', async () => {
    const user = userEvent.setup()
    mockModels([
      {
        ...MODEL,
        name: 'temp_prediction_1h_ElasticNet',
        version: '20261216_023500',
        target: 'temperature',
        horizon_hours: 1,
        stage: 'production',
        metrics: { ...MODEL.metrics, skill_score: 0.45, skill_reference: 'persistence_rmse' },
      },
      {
        ...MODEL,
        name: 'temp_prediction_1h_HistGradientBoostingRegressor',
        version: '20261217_023500',
        target: 'temperature',
        horizon_hours: 1,
        stage: 'staging',
        metrics: { ...MODEL.metrics, skill_score: 0.51, skill_reference: 'persistence_rmse' },
      },
      {
        ...MODEL,
        name: 'rain_prediction_6h_RandomForestClassifier',
        version: '20261216_023500',
        target: 'rain',
        horizon_hours: 6,
        stage: 'production',
        metrics: {
          brier: 0.03,
          auc_roc: 0.87,
          skill_score: 0.28,
          skill_reference: 'climatology_brier',
        },
      },
    ])

    render(<ModelsPanel />)

    expect(screen.getByText('Matriz de campeones en producción')).toBeInTheDocument()
    expect(screen.getByText('ElasticNet')).toBeInTheDocument()
    expect(screen.getByText('RandomForest')).toBeInTheDocument()
    expect(screen.getByText('Δ +0,06')).toBeInTheDocument()

    /* Click the +1 h Temperatura champion cell to filter the registry and open its card. */
    const elasticCell = screen.getByText('ElasticNet').closest('button') as HTMLButtonElement
    await user.click(elasticCell)

    expect(screen.getByText('Ranura: Temperatura +1 h')).toBeInTheDocument()
    expect(registryTable().queryByText(/RandomForest/)).not.toBeInTheDocument()
    expect(screen.getByText('Métricas, baselines y calibración')).toBeInTheDocument()
  })

  it('renders collapsible Live Verified Skill and Shadow A/B strip when telemetry exists', async () => {
    const user = userEvent.setup()
    mockModels([MODEL])
    mockLiveTelemetry(
      {
        generated_at: '2026-12-17T10:00:00Z',
        window_end: '2026-12-17T09:00:00Z',
        days: 30,
        overall: null,
        horizons: [
          {
            horizon_hours: 1,
            window_label: '7d',
            n: 420,
            mae: 0.91,
            rmse: 1.24,
            bias: -0.05,
            persistence_mae: 1.4,
            skill: 0.35,
            coverage: 0.81,
            mean_width: 2.9,
            rain_brier: 0.02,
            rain_skill: 0.24,
          },
        ],
        by_city: [],
      },
      {
        count: 1,
        updated_at: '2026-12-17T09:30:00Z',
        pairs: [
          {
            target: 'temperature',
            horizon_hours: 1,
            production_model_name: 'temp_prediction_1h_ElasticNet',
            production_model_version: 'v1',
            shadow_model_name: 'temp_prediction_1h_HistGradientBoostingRegressor',
            shadow_model_version: 'v2',
            n_samples: 28,
            temp_abs_delta_mean: 0.24,
            temp_abs_delta_max: 0.61,
            rain_prob_delta_mean: null,
            rain_disagreement_rate: null,
            last_source_timestamp: null,
            updated_at: '2026-12-17T09:30:00Z',
          },
        ],
      },
    )

    render(<ModelsPanel />)
    await user.click(screen.getByRole('button', { name: /Verificación en vivo y Shadow A\/B/ }))

    expect(screen.getByText('Skill verificado en producción')).toBeInTheDocument()
    expect(screen.getByText('0,91')).toBeInTheDocument()
    expect(screen.getByText('Shadow A/B: campeón frente a candidato')).toBeInTheDocument()
    expect(screen.getByText('0,24 °C')).toBeInTheDocument()
  })
})

describe('ModelsPanel skill reference and empty/error states', () => {
  it('names each row’s own reference and stays neutral on a legacy row', () => {
    mockModels([
      { ...MODEL, name: 'temp_legacy', version: 'v1' },
      {
        ...MODEL,
        name: 'temp_nuevo',
        version: 'v2',
        metrics: { ...MODEL.metrics, skill_reference: 'persistence_rmse' },
      },
      {
        ...MODEL,
        name: 'rain_nuevo',
        version: 'v3',
        target: 'rain',
        metrics: { ...MODEL.metrics, skill_reference: 'climatology_brier' },
      },
    ])
    render(<ModelsPanel />)

    const row = (name: string) => registryTable().getByText(name).closest('tr') as HTMLElement

    expect(within(row('temp_legacy')).getByTitle(/referencia no registrada/)).toBeInTheDocument()
    expect(within(row('temp_legacy')).queryByTitle(/climatología|persistencia/)).toBeNull()
    expect(within(row('temp_nuevo')).getByTitle(/persistencia \(RMSE\)/)).toBeInTheDocument()
    expect(within(row('rain_nuevo')).getByTitle(/climatología \(Brier/)).toBeInTheDocument()
    expect(within(row('rain_nuevo')).queryByTitle(/persistencia/)).toBeNull()

    expect(screen.getByRole('columnheader', { name: /^Skill/ })).toHaveAttribute(
      'title',
      expect.stringContaining('El badge de cada fila indica cuál'),
    )
  })

  it('names the shared reference in the header only when every row carries it', () => {
    mockModels([
      {
        ...MODEL,
        name: 'rain_uniforme',
        target: 'rain',
        metrics: { ...MODEL.metrics, skill_reference: 'climatology_brier' },
      },
    ])
    render(<ModelsPanel />)

    expect(screen.getByRole('columnheader', { name: /^Skill/ })).toHaveAttribute(
      'title',
      expect.stringContaining('climatología (Brier'),
    )
  })

  it('references python -m pipeline.train instead of deleted ml_training.py when empty', () => {
    mockModels([])
    render(<ModelsPanel />)
    expect(screen.getByText(/python -m pipeline\.train/)).toBeInTheDocument()
    expect(screen.queryByText(/ml_training\.py/)).not.toBeInTheDocument()
  })

  it('renders no manual refresh button and keeps Reintentar on error', () => {
    mockModels()
    const { unmount } = render(<ModelsPanel />)
    expect(screen.queryByRole('button', { name: /Actualizar/ })).not.toBeInTheDocument()
    unmount()

    mocked.mockReturnValue({
      data: undefined,
      isLoading: false,
      isError: true,
      isFetching: false,
      error: new Error('registro caído'),
      refetch: vi.fn(),
    } as unknown as ReturnType<typeof useModels>)
    render(<ModelsPanel />)
    expect(screen.getByRole('button', { name: 'Reintentar' })).toBeInTheDocument()
  })
})

describe('ModelsPanel ordering and helpers', () => {
  it('puts what is serving first, then candidates, then history', () => {
    const sorted = sortModels([
      { name: 'z_history', stage: 'superseded', created_at: '2026-12-01T00:00:00Z' },
      { name: 'a_staging', stage: 'staging', created_at: '2026-12-02T00:00:00Z' },
      { name: 'b_prod', stage: 'production', created_at: '2026-11-01T00:00:00Z' },
    ])
    expect(sorted.map((model) => model.name)).toEqual(['b_prod', 'a_staging', 'z_history'])
  })

  it('sorts horizons numerically (+1h, +3h, +6h, +12h, +24h) instead of lexicographically', () => {
    const sorted = sortModels([
      { name: 'temp_prediction_12h_ElasticNet', target: 'temperature', horizon_hours: 12, stage: 'production' },
      { name: 'temp_prediction_1h_ElasticNet', target: 'temperature', horizon_hours: 1, stage: 'production' },
      { name: 'temp_prediction_24h_HistGradientBoosting', target: 'temperature', horizon_hours: 24, stage: 'production' },
      { name: 'temp_prediction_3h_ElasticNet', target: 'temperature', horizon_hours: 3, stage: 'production' },
      { name: 'temp_prediction_6h_ElasticNet', target: 'temperature', horizon_hours: 6, stage: 'production' },
    ])
    expect(sorted.map((model) => model.horizon_hours)).toEqual([1, 3, 6, 12, 24])
  })

  it('keeps the newest artefact first inside one model without mutating input', () => {
    const input = [
      { name: 'temp_1h', stage: 'staging', created_at: '2026-12-01T00:00:00Z' },
      { name: 'temp_1h', stage: 'staging', created_at: '2026-12-09T00:00:00Z' },
    ]
    const sorted = sortModels(input)
    expect(sorted[0].created_at).toBe('2026-12-09T00:00:00Z')
    expect(input[0].created_at).toBe('2026-12-01T00:00:00Z')
  })

  it('formats algorithms, short labels, versions, and 2x5 matrix slots cleanly', () => {
    expect(modelAlgorithm('temp_prediction_1h_ElasticNet')).toBe('ElasticNet')
    expect(modelAlgorithm('rain_prediction_24h_HistGradientBoostingClassifier')).toBe(
      'HistGradientBoostingClassifier',
    )
    expect(modelAlgorithm('custom_model')).toBe('custom_model')
    expect(shortAlgorithm('temp_prediction_24h_HistGradientBoostingRegressor')).toBe('HistGBT')
    expect(formatModelVersion('20261216_023500')).toBe('2026-12-16 02:35')
    expect(formatModelVersion('v42')).toBe('v42')
    expect(buildChampionMatrix([])).toHaveLength(10)
  })
})
