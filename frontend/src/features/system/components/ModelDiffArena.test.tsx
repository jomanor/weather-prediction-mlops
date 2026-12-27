import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'

import { ModelDiffArena } from '@/features/system/components/ModelDiffArena'
import type { SystemModel } from '@/features/system/queries'

function makeModel(overrides: Partial<SystemModel> = {}): SystemModel {
  return {
    name: 'temp_prediction_6h_HistGradientBoostingRegressor',
    version: '20261216_023500',
    target: 'temperature',
    horizon_hours: 6,
    created_at: '2026-12-16T02:35:00Z',
    stage: 'production',
    model_type: 'HistGradientBoostingRegressor',
    artifact_format: 'joblib-v1',
    metrics: {
      rmse: 1.44,
      mae: 1.09,
      r2: 0.87,
      skill_score: 0.5,
      skill_reference: 'persistence_rmse',
      coverage: 0.8,
      n_test: 1200,
    },
    split: null,
    interval: { level: 0.8, test_coverage: 0.8, mean_width: 2.2 },
    diagnostics: {
      by_city: [],
      by_hour_of_day: [],
      by_rain_bucket: [],
      drift_psi: {},
      drift_details: {},
      calibration_curve: [],
    },
    drift_psi_max: 0.09,
    commit: '1111aaaa',
    feature_importance: [
      { name: 'temperature', importance: 0.44 },
      { name: 'pressure_change_3h', importance: 0.22 },
      { name: 'humidity', importance: 0.14 },
    ],
    importance_method: 'permutation',
    params: { max_depth: 5, learning_rate: 0.08, l2_regularization: 0.1 },
    data_snapshot: null,
    lineage: { artifact_sha256: 'aaaa1111bbbb2222', artifact_bytes: 400000 },
    promotion: null,
    promoted_at: null,
    promoted_by: null,
    superseded_at: null,
    superseded_via: null,
    calibration: null,
    ...overrides,
  }
}

const CHAMPION = makeModel()
const CHALLENGER_PASS = makeModel({
  version: '20261217_023500',
  created_at: '2026-12-17T02:35:00Z',
  stage: 'staging',
  metrics: {
    rmse: 1.37,
    mae: 1.01,
    r2: 0.89,
    skill_score: 0.53,
    skill_reference: 'persistence_rmse',
    coverage: 0.81,
    n_test: 1200,
  },
  interval: { level: 0.8, test_coverage: 0.81, mean_width: 2.1 },
  drift_psi_max: 0.07,
  commit: '2222bbbb',
  feature_importance: [
    { name: 'pressure_change_3h', importance: 0.41 },
    { name: 'temperature', importance: 0.35 },
    { name: 'wind_speed', importance: 0.19 },
  ],
  params: { max_depth: 7, learning_rate: 0.08, l2_regularization: 0.2, min_samples_leaf: 20 },
})

function Harness({ initialOpen = true }: { initialOpen?: boolean }) {
  const [open, setOpen] = useState(initialOpen)
  const [detached, setDetached] = useState(false)
  const [aKey, setAKey] = useState<string | null>(null)
  const [bKey, setBKey] = useState<string | null>(null)

  return (
    <ModelDiffArena
      models={[CHAMPION, CHALLENGER_PASS]}
      shadowPairs={[]}
      open={open}
      onOpenChange={setOpen}
      modelAKey={aKey}
      modelBKey={bKey}
      onChangePair={(a, b) => {
        setAKey(a)
        setBKey(b)
      }}
      detached={detached}
      onDetachedChange={setDetached}
    />
  )
}

describe('ModelDiffArena', () => {
  it('auto-pairs Champion vs Staging Challenger, displays signed metric deltas, hyperparam diffs, rank shifts and 6-gate verdict', async () => {
    const user = userEvent.setup()
    render(<Harness />)

    expect(screen.getByText('Δ Error (RMSE)')).toBeInTheDocument()
    const rmseDelta = screen.getByText('−0,07 °C')
    expect(rmseDelta).toBeInTheDocument()
    expect(rmseDelta.className).toContain('whitespace-nowrap')
    expect(screen.getByText('Δ Habilidad')).toBeInTheDocument()
    expect(screen.getByText('+0,03')).toBeInTheDocument()
    expect(screen.getByText('80,0%')).toBeInTheDocument()
    expect(screen.getByText('81,0%')).toBeInTheDocument()

    /* Hyperparam diff hides unchanged learning_rate by default and reveals it when toggled off. */
    const paramSection = screen.getByRole('region', { name: 'Diferencias de hiperparámetros' })
    expect(within(paramSection).getByText('max_depth')).toBeInTheDocument()
    expect(within(paramSection).getByText('min_samples_leaf')).toBeInTheDocument()
    expect(within(paramSection).queryByText('learning_rate')).toBeNull()

    await user.click(within(paramSection).getByRole('button', { name: 'Solo diferencias' }))
    expect(within(paramSection).getByText('learning_rate')).toBeInTheDocument()

    /* Feature importance displays Model B ranks (#1, #2, #3, —), clear A → B weights, and signed weight deltas without cryptic rank-shift integers. */
    const impSection = screen.getByRole('region', { name: 'Cambios en importancia de variables' })
    expect(within(impSection).getByText('Peso en A → B (cambio de peso)')).toBeInTheDocument()
    expect(within(impSection).getByText('Gris: A · Morado: B')).toBeInTheDocument()
    expect(within(impSection).queryByText(/↑|↓/)).toBeNull()
    expect(within(impSection).queryByText('NUEVA')).toBeNull()

    const items = within(impSection).getAllByRole('listitem')
    expect(items).toHaveLength(4)

    /* Ordered cleanly by rank in Model B: #1 pressure_change_3h, #2 temperature, #3 wind_speed, — humidity. */
    expect(items[0]).toHaveTextContent('#1')
    expect(items[0]).toHaveTextContent('pressure_change_3h')
    expect(items[0]).toHaveTextContent('0,22 → 0,41')
    expect(items[0]).toHaveTextContent('+0,19')
    expect(items[0]).toHaveAttribute('title', 'pressure_change_3h · Puesto #2 en A → #1 en B')

    expect(items[1]).toHaveTextContent('#2')
    expect(items[1]).toHaveTextContent('temperature')
    expect(items[1]).toHaveTextContent('0,44 → 0,35')
    expect(items[1]).toHaveTextContent('−0,09')
    expect(items[1]).toHaveAttribute('title', 'temperature · Puesto #1 en A → #2 en B')

    expect(items[2]).toHaveTextContent('#3')
    expect(items[2]).toHaveTextContent('wind_speed')
    expect(items[2]).toHaveTextContent('0,00 → 0,19')
    expect(items[2]).toHaveTextContent('+0,19')
    expect(items[2]).toHaveAttribute('title', 'wind_speed · Nueva en B (puesto #3)')

    expect(items[3]).toHaveTextContent('—')
    expect(items[3]).toHaveTextContent('humidity')
    expect(items[3]).toHaveTextContent('0,14 → 0,00')
    expect(items[3]).toHaveTextContent('−0,14')
    expect(items[3]).toHaveAttribute('title', 'humidity · Sin peso en B (puesto #3 en A)')

    /* Promotion gate verdict and CLI command. */
    expect(screen.getByText(/6\/6 · APROBADO/)).toBeInTheDocument()
    expect(
      screen.getByText(/python scripts\/promote_model\.py --model-name temp_prediction_ --horizon 6 --dry-run/),
    ).toBeInTheDocument()
  })

  it('detaches cleanly into a FloatingWindow and re-docks inline', async () => {
    const user = userEvent.setup()
    render(<Harness />)

    await user.click(screen.getByRole('button', { name: 'Abrir en ventana flotante' }))
    expect(screen.getByText('Comparador Arena abierto en ventana flotante')).toBeInTheDocument()
    expect(
      screen.getByRole('dialog', { name: 'Comparador Arena · Campeón vs Candidato' }),
    ).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Acoplar a la vista' }))
    expect(screen.queryByText('Comparador Arena abierto en ventana flotante')).toBeNull()
  })
})
