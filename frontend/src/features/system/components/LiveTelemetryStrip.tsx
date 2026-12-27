import { ChevronDown, ChevronRight, GitCompareArrows, ShieldCheck } from 'lucide-react'
import { useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Panel } from '@/components/ui/Panel'
import { shortAlgorithm } from '@/features/system/components/ChampionMatrix'
import { ML_GLOSSARY } from '@/features/system/lib/model-utils'
import { useModelsShadow, useModelsVerification } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import {
  EMPTY,
  formatDateTime,
  formatInteger,
  formatNumber,
  formatPercent,
  isNum,
  PRECISION,
} from '@/lib/format'

function skillBadgeTone(skill: number | null | undefined): 'ok' | 'warn' | 'bad' | 'neutral' {
  if (!isNum(skill)) return 'neutral'
  if (skill >= 0.3) return 'ok'
  if (skill >= 0) return 'warn'
  return 'bad'
}

/**
 * Compact collapsible strip consuming `GET /models/verification` and `GET /models/shadow`.
 * Gracefully renders nothing if both endpoints return 404 (`null`) or have zero rows.
 */
export function LiveTelemetryStrip() {
  const verification = useModelsVerification(30)
  const shadow = useModelsShadow(50)
  const [open, setOpen] = useState(false)

  const horizons = verification.data?.horizons ?? []
  const pairs = shadow.data?.pairs ?? []
  const hasVerification = horizons.length > 0
  const hasShadow = pairs.length > 0

  if (verification.isLoading && shadow.isLoading) return null
  if (!hasVerification && !hasShadow) return null

  const verifiedSamples = horizons.reduce((sum, row) => sum + row.n, 0)

  return (
    <Panel flush>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
        className="flex min-h-11 w-full flex-wrap items-center justify-between gap-2 px-3.5 py-2 text-left hover:bg-panel-2/50 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
      >
        <div className="flex min-w-0 items-center gap-2">
          {open ? (
            <ChevronDown aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3" />
          ) : (
            <ChevronRight aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3" />
          )}
          <h2 className="font-display text-h2 font-semibold text-fg">
            Verificación en vivo y Shadow A/B
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {hasVerification ? (
            <Badge dense tone="ok">
              <ShieldCheck aria-hidden="true" className="h-3 w-3" />
              {formatInteger(verifiedSamples)} predicciones verificadas
            </Badge>
          ) : null}
          {hasShadow ? (
            <Badge dense tone="model">
              <GitCompareArrows aria-hidden="true" className="h-3 w-3" />
              {formatInteger(pairs.length)} pares Shadow A/B
            </Badge>
          ) : null}
        </div>
      </button>

      {open ? (
        <div className="divide-y divide-line border-t border-line">
          {hasVerification ? (
            <section aria-label="Skill verificado en producción" className="p-3.5">
              <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="label text-fg">Skill verificado en producción</h3>
                {verification.data?.generated_at ? (
                  <span className="nums text-caption text-fg-3">
                    Actualización {formatDateTime(verification.data.generated_at)}
                  </span>
                ) : null}
              </div>
              <div
                role="region"
                aria-label="Tabla de verificación en producción"
                tabIndex={0}
                className="max-sm:overflow-x-auto overscroll-contain"
              >
                <table className="w-full table-fixed border-collapse text-label">
                  <colgroup>
                    <col style={{ width: '14%' }} />
                    <col style={{ width: '12%' }} />
                    <col style={{ width: '14%' }} />
                    <col style={{ width: '15%' }} />
                    <col style={{ width: '15%' }} />
                    <col style={{ width: '15%' }} />
                    <col style={{ width: '15%' }} />
                  </colgroup>
                  <thead>
                    <tr className="border-b border-line">
                      <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal">
                        Horizonte
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                        Ventana
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                        Muestras
                      </th>
                      <th
                        scope="col"
                        title={ML_GLOSSARY.mae}
                        className="label truncate px-2 py-1.5 text-right font-normal"
                      >
                        MAE (°C)
                      </th>
                      <th
                        scope="col"
                        title={ML_GLOSSARY.skillTemp}
                        className="label truncate px-2 py-1.5 text-right font-normal"
                      >
                        Skill
                      </th>
                      <th
                        scope="col"
                        title={ML_GLOSSARY.cqr}
                        className="label truncate px-2 py-1.5 text-right font-normal"
                      >
                        Cobertura
                      </th>
                      <th
                        scope="col"
                        title={ML_GLOSSARY.brier}
                        className="label truncate px-2 py-1.5 text-right font-normal"
                      >
                        Brier
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {horizons.map((row) => (
                      <tr
                        key={`${row.horizon_hours}-${row.window_label}`}
                        className="border-b border-line/60 last:border-0"
                      >
                        <td className="nums truncate px-2 py-1.5 font-medium text-fg">
                          +{row.horizon_hours} h
                        </td>
                        <td className="nums truncate px-2 py-1.5 text-right text-fg-3">
                          {row.window_label}
                        </td>
                        <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                          {formatInteger(row.n)}
                        </td>
                        <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                          {formatNumber(row.mae, PRECISION.error)}
                        </td>
                        <td className="nums px-2 py-1.5 text-right">
                          <Badge dense tone={skillBadgeTone(row.skill)}>
                            {formatNumber(row.skill, PRECISION.skill)}
                          </Badge>
                        </td>
                        <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                          {isNum(row.coverage)
                            ? formatPercent(row.coverage * 100, PRECISION.percent)
                            : EMPTY}
                        </td>
                        <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                          {formatNumber(row.rain_brier, PRECISION.error)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}

          {hasShadow ? (
            <section aria-label="Comparativa Shadow A/B" className="p-3.5">
              <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="label text-fg">Shadow A/B: campeón frente a candidato</h3>
                {shadow.data?.updated_at ? (
                  <span className="nums text-caption text-fg-3">
                    Último dato {formatDateTime(shadow.data.updated_at)}
                  </span>
                ) : null}
              </div>
              <div
                role="region"
                aria-label="Tabla de comparativa Shadow A/B"
                tabIndex={0}
                className="max-sm:overflow-x-auto overscroll-contain"
              >
                <table className="w-full table-fixed border-collapse text-label">
                  <colgroup>
                    <col style={{ width: '21%' }} />
                    <col style={{ width: '16%' }} />
                    <col style={{ width: '17%' }} />
                    <col style={{ width: '12%' }} />
                    <col style={{ width: '16%' }} />
                    <col style={{ width: '18%' }} />
                  </colgroup>
                  <thead>
                    <tr className="border-b border-line">
                      <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal">
                        Ranura
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal">
                        Producción
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal">
                        Shadow
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                        Muestras
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                        Δ medio
                      </th>
                      <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                        Δ máx.
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {pairs.map((pair, index) => {
                      const isRain = pair.target === 'rain'
                      const prodAlgo = pair.production_model_name
                        ? shortAlgorithm(pair.production_model_name)
                        : EMPTY
                      const shadowAlgo = pair.shadow_model_name
                        ? shortAlgorithm(pair.shadow_model_name)
                        : EMPTY
                      return (
                        <tr
                          key={`${pair.target}-${pair.horizon_hours}-${pair.shadow_model_version ?? index}`}
                          className="border-b border-line/60 last:border-0"
                        >
                          <td className="nums truncate px-2 py-1.5 font-medium text-fg">
                            {isRain ? 'Lluvia' : 'Temperatura'} +{pair.horizon_hours} h
                          </td>
                          <td className="truncate px-2 py-1.5 text-fg-2" title={prodAlgo}>
                            {prodAlgo}
                          </td>
                          <td className="truncate px-2 py-1.5 text-fg" title={shadowAlgo}>
                            {shadowAlgo}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {formatInteger(pair.n_samples)}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {isRain
                              ? formatNumber(pair.rain_prob_delta_mean, PRECISION.error)
                              : isNum(pair.temp_abs_delta_mean)
                                ? `${formatNumber(pair.temp_abs_delta_mean, PRECISION.error)} °C`
                                : EMPTY}
                          </td>
                          <td className={cn('nums truncate px-2 py-1.5 text-right text-fg-2')}>
                            {isRain
                              ? isNum(pair.rain_disagreement_rate)
                                ? formatPercent(
                                    pair.rain_disagreement_rate * 100,
                                    PRECISION.percent,
                                  )
                                : EMPTY
                              : isNum(pair.temp_abs_delta_max)
                                ? `${formatNumber(pair.temp_abs_delta_max, PRECISION.error)} °C`
                                : EMPTY}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          ) : null}
        </div>
      ) : null}
    </Panel>
  )
}
