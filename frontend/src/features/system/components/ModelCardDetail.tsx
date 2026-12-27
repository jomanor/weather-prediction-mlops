import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/Badge'
import { shortAlgorithm } from '@/features/system/components/ChampionMatrix'
import { ModelSnippetBox } from '@/features/system/components/ModelSnippetBox'
import { ML_GLOSSARY } from '@/features/system/lib/model-utils'
import type {
  ShadowPair,
  SystemModel,
  VerificationHorizonRow,
} from '@/features/system/queries'
import {
  clamp,
  EMPTY,
  formatDate,
  formatDateTime,
  formatInteger,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
} from '@/lib/format'

function formatBytes(bytes: number | null | undefined): string {
  if (!isNum(bytes) || bytes < 0) return EMPTY
  if (bytes < 1024) return `${formatInteger(Math.round(bytes))} B`
  if (bytes < 1024 * 1024) {
    return `${formatNumber(bytes / 1024, PRECISION.temperature)} KiB`
  }
  return `${formatNumber(bytes / (1024 * 1024), PRECISION.error)} MiB`
}

interface ModelCardDetailProps {
  model: SystemModel
  verificationRow?: VerificationHorizonRow | null
  shadowPair?: ShadowPair | null
}

/**
 * Compact expanded Model Card for a single registry artefact:
 * baselines & calibration, top feature importances, hyperparameters,
 * data snapshot, lineage/promotion audit trail, live slot telemetry,
 * and copyable cURL / CLI / JSON integration snippet.
 */
export function ModelCardDetail({
  model,
  verificationRow,
  shadowPair,
}: ModelCardDetailProps) {
  const rawBaselines: Array<[string, ReactNode, string?]> = [
    [
      'RMSE persistencia',
      formatNumber(model.metrics.persistence_rmse ?? null, PRECISION.error),
      ML_GLOSSARY.rmse,
    ],
    [
      'RMSE climatología',
      formatNumber(model.metrics.climatology_rmse ?? null, PRECISION.error),
      ML_GLOSSARY.rmse,
    ],
    ['Brier', formatNumber(model.metrics.brier ?? null, PRECISION.error), ML_GLOSSARY.brier],
    [
      'Brier persistencia',
      formatNumber(model.metrics.persistence_brier ?? null, PRECISION.error),
      ML_GLOSSARY.brier,
    ],
    [
      'Prevalencia lluvia',
      formatPercent(
        isNum(model.metrics.prevalence) ? model.metrics.prevalence * 100 : null,
        PRECISION.probability,
      ),
    ],
    ['AUC ROC', formatNumber(model.metrics.auc_roc ?? null, PRECISION.skill), ML_GLOSSARY.aucRoc],
    ['AUC PR', formatNumber(model.metrics.auc_pr ?? null, PRECISION.skill), ML_GLOSSARY.aucPr],
    [
      'ECE',
      formatNumber(model.metrics.ece ?? model.calibration?.ece ?? null, PRECISION.error),
      ML_GLOSSARY.ece,
    ],
    [
      'Log-loss',
      formatNumber(model.metrics.log_loss ?? model.calibration?.log_loss ?? null, PRECISION.error),
    ],
    [
      'Muestras test',
      isNum(model.metrics.n_test) ? formatInteger(model.metrics.n_test) : EMPTY,
    ],
  ]
  const baselineItems: Array<[string, ReactNode, string?]> = rawBaselines.filter(
    ([, value]) => value !== EMPTY,
  )

  if (isNum(model.metrics.cv_score_mean)) {
    const cvText = isNum(model.metrics.cv_score_std)
      ? `${formatNumber(model.metrics.cv_score_mean, PRECISION.error)} ± ${formatNumber(model.metrics.cv_score_std, PRECISION.error)}`
      : formatNumber(model.metrics.cv_score_mean, PRECISION.error)
    baselineItems.push(['CV temporal', cvText])
  }

  if (model.split) {
    baselineItems.push(['Partición', model.split.kind ?? EMPTY])
    if (model.split.test_start) {
      baselineItems.push(['Test desde', formatDateTime(model.split.test_start)])
    }
  }

  const interval = model.interval
  if (interval && isNum(interval.lower_offset) && isNum(interval.upper_offset)) {
    baselineItems.push([
      'Offsets intervalo',
      `${formatSigned(interval.lower_offset, PRECISION.error)} / ${formatSigned(
        interval.upper_offset,
        PRECISION.error,
      )} °C`,
      ML_GLOSSARY.cqr,
    ])
  }
  const meanWidth = interval?.mean_width ?? model.calibration?.mean_width ?? null
  if (isNum(meanWidth)) {
    baselineItems.push([
      'Anchura media',
      `${formatNumber(meanWidth, PRECISION.error)} °C`,
      ML_GLOSSARY.cqr,
    ])
  }
  const calibrationMethod = interval?.method ?? model.calibration?.method ?? null
  if (calibrationMethod) {
    baselineItems.push(['Calibración', calibrationMethod])
  }
  const valCoverage = interval?.val_coverage ?? model.calibration?.val_coverage ?? null
  if (isNum(valCoverage)) {
    baselineItems.push([
      'Cob. validación',
      formatPercent(valCoverage * 100, PRECISION.percent),
      ML_GLOSSARY.cqr,
    ])
  }
  if (model.commit) {
    baselineItems.push([
      'Commit',
      <span key="commit" className="font-mono text-caption text-fg">
        {model.commit.slice(0, 10)}
      </span>,
    ])
  }

  const importances = Array.isArray(model.feature_importance)
    ? model.feature_importance.slice(0, 10)
    : []
  const maxImportance = importances.reduce(
    (max, item) => Math.max(max, Math.abs(item.importance)),
    0,
  )
  const paramEntries = model.params ? Object.entries(model.params) : []

  const snapshot = model.data_snapshot
  const lineage = model.lineage
  const promotion = model.promotion
  const auditItems: Array<[string, ReactNode]> = [
    [
      'Artefacto',
      <span key="art" className="font-mono text-caption text-fg">
        {model.name}
      </span>,
    ],
  ]
  if (model.version) {
    auditItems.push([
      'Versión',
      <span key="ver" className="font-mono text-caption text-fg-2">
        {model.version}
      </span>,
    ])
  }
  if (model.artifact_format) {
    auditItems.push([
      'Formato',
      <span key="fmt" className="font-mono text-caption text-fg-2">
        {model.artifact_format}
      </span>,
    ])
  }
  if (snapshot) {
    if (isNum(snapshot.rows)) {
      auditItems.push(['Filas snapshot', formatInteger(snapshot.rows)])
    }
    if (snapshot.from || snapshot.to) {
      auditItems.push([
        'Ventana datos',
        `${formatDate(snapshot.from)} a ${formatDate(snapshot.to)}`,
      ])
    }
    if (isNum(snapshot.feature_count)) {
      auditItems.push(['Variables', formatInteger(snapshot.feature_count)])
    }
    if (isNum(snapshot.cities)) {
      auditItems.push(['Estaciones', formatInteger(snapshot.cities)])
    }
  }
  if (lineage) {
    if (lineage.artifact_sha256) {
      auditItems.push([
        'SHA-256',
        <span
          key="sha"
          title={lineage.artifact_sha256}
          className="font-mono text-caption text-fg-2"
        >
          {lineage.artifact_sha256.slice(0, 12)}
        </span>,
      ])
    }
    if (isNum(lineage.artifact_bytes)) {
      auditItems.push(['Tamaño binario', formatBytes(lineage.artifact_bytes)])
    }
    if (lineage.feature_schema_hash) {
      auditItems.push([
        'Esquema features',
        <span key="fsh" className="font-mono text-caption text-fg-2">
          {lineage.feature_schema_hash.slice(0, 12)}
        </span>,
      ])
    }
    const rawSklearn = lineage.sklearn ?? lineage.runtime?.sklearn ?? null
    const sklearnVersion = typeof rawSklearn === 'string' && rawSklearn ? rawSklearn : null
    if (sklearnVersion) {
      auditItems.push([
        'scikit-learn',
        <span key="skl" className="font-mono text-caption text-fg-2">
          {sklearnVersion}
        </span>,
      ])
    }
  }
  if (promotion) {
    if (promotion.promoted_at) {
      auditItems.push(['Promocionado', formatDateTime(promotion.promoted_at)])
    }
    if (promotion.promoted_by) {
      auditItems.push(['Promovido por', promotion.promoted_by])
    }
    if (promotion.superseded_at) {
      auditItems.push(['Sustituido', formatDateTime(promotion.superseded_at)])
    }
    if (promotion.superseded_via) {
      auditItems.push(['Vía sustitución', promotion.superseded_via])
    }
  }

  return (
    <div className="space-y-3 py-0.5">
      <section aria-label="Métricas y calibración">
        <h4 className="label mb-1.5 text-fg-2">Métricas, baselines y calibración</h4>
        <dl className="grid grid-cols-1 gap-x-5 gap-y-1 sm:grid-cols-2 lg:grid-cols-4">
          {baselineItems.map(([label, value, hint]) => (
            <div
              key={label}
              title={hint}
              className="flex min-w-0 items-baseline justify-between gap-2"
            >
              <dt className="shrink-0 text-caption text-fg-3">{label}</dt>
              <dd className="nums min-w-0 break-words text-right text-label text-fg-2">{value}</dd>
            </div>
          ))}
        </dl>
      </section>

      {importances.length > 0 || paramEntries.length > 0 ? (
        <div className="grid gap-3.5 border-t border-line/70 pt-3 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          {importances.length > 0 ? (
            <section aria-label="Importancia de variables" className="min-w-0">
              <div className="mb-1.5 flex items-baseline justify-between gap-2">
                <h4 className="label text-fg-2">Importancia de variables (top {importances.length})</h4>
                {model.importance_method ? (
                  <span className="font-mono text-caption text-fg-3">
                    {model.importance_method}
                  </span>
                ) : null}
              </div>
              <ul className="space-y-1">
                {importances.map((item) => {
                  const pct =
                    maxImportance > 0 ? clamp((Math.abs(item.importance) / maxImportance) * 100, 2, 100) : 0
                  return (
                    <li
                      key={item.name}
                      className="grid grid-cols-[minmax(0,10rem)_1fr_3.5rem] items-center gap-2"
                    >
                      <span
                        className="truncate font-mono text-caption text-fg-2"
                        title={item.name}
                      >
                        {item.name}
                      </span>
                      <span
                        aria-hidden="true"
                        className="h-1.5 w-full overflow-hidden rounded-chip bg-panel-2"
                      >
                        <span
                          className="block h-full rounded-chip bg-model"
                          style={{ width: `${pct}%` }}
                        />
                      </span>
                      <span className="nums text-right text-caption text-fg-2">
                        {formatNumber(item.importance, PRECISION.skill)}
                      </span>
                    </li>
                  )
                })}
              </ul>
            </section>
          ) : null}

          {paramEntries.length > 0 ? (
            <section aria-label="Hiperparámetros" className="min-w-0">
              <h4 className="label mb-1.5 text-fg-2">Hiperparámetros ganadores</h4>
              <dl className="grid grid-cols-1 gap-x-5 gap-y-0.5 sm:grid-cols-2">
                {paramEntries.map(([key, value]) => {
                  const formatted =
                    value === null || value === undefined
                      ? EMPTY
                      : typeof value === 'object'
                        ? JSON.stringify(value)
                        : String(value)
                  return (
                    <div
                      key={key}
                      className="flex min-w-0 flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5 border-b border-line/40 py-0.5"
                    >
                      <dt
                        className="min-w-0 max-w-full truncate font-mono text-caption text-fg-3"
                        title={key}
                      >
                        {key}
                      </dt>
                      <dd
                        className="nums min-w-0 max-w-full break-words text-right font-mono text-caption text-fg"
                        title={formatted}
                      >
                        {formatted}
                      </dd>
                    </div>
                  )
                })}
              </dl>
            </section>
          ) : null}
        </div>
      ) : null}

      <section
        aria-label="Snapshot de datos, linaje y promoción"
        className="border-t border-line/70 pt-3"
      >
        <h4 className="label mb-1.5 text-fg-2">Snapshot de datos, linaje y promoción</h4>
        <dl className="grid grid-cols-1 gap-x-5 gap-y-1 sm:grid-cols-2 lg:grid-cols-4">
          {auditItems.map(([label, value]) => (
            <div key={label} className="flex min-w-0 items-baseline justify-between gap-2">
              <dt className="shrink-0 text-caption text-fg-3">{label}</dt>
              <dd className="nums min-w-0 truncate text-right text-caption text-fg-2">{value}</dd>
            </div>
          ))}
        </dl>
      </section>

      {verificationRow || shadowPair ? (
        <section
          aria-label="Telemetría en vivo de esta ranura"
          className="flex flex-wrap items-center gap-x-5 gap-y-1.5 border-t border-line/70 pt-2.5 text-caption"
        >
          <span className="label text-fg-2">En producción ahora</span>
          {verificationRow ? (
            <span className="nums inline-flex flex-wrap items-center gap-2 text-fg-2">
              <span>
                MAE real ({verificationRow.window_label}):{' '}
                <strong className="text-fg">
                  {formatNumber(verificationRow.mae, PRECISION.error)} °C
                </strong>
              </span>
              <span>
                Skill real:{' '}
                <strong className="text-fg">
                  {formatNumber(verificationRow.skill, PRECISION.skill)}
                </strong>
              </span>
              {isNum(verificationRow.coverage) ? (
                <span>
                  Cob.:{' '}
                  <strong className="text-fg">
                    {formatPercent(verificationRow.coverage * 100, PRECISION.percent)}
                  </strong>
                </span>
              ) : null}
              <span className="text-fg-3">n {formatInteger(verificationRow.n)}</span>
            </span>
          ) : null}
          {shadowPair ? (
            <span className="nums inline-flex flex-wrap items-center gap-2 text-fg-2">
              <Badge dense tone="model">
                Shadow: {shadowPair.shadow_model_name ? shortAlgorithm(shadowPair.shadow_model_name) : 'candidato'}
              </Badge>
              {isNum(shadowPair.temp_abs_delta_mean) ? (
                <span>
                  Δ medio {formatNumber(shadowPair.temp_abs_delta_mean, PRECISION.error)} °C
                </span>
              ) : isNum(shadowPair.rain_prob_delta_mean) ? (
                <span>
                  Δ prob. {formatNumber(shadowPair.rain_prob_delta_mean, PRECISION.error)}
                </span>
              ) : null}
              <span className="text-fg-3">n {formatInteger(shadowPair.n_samples)}</span>
            </span>
          ) : null}
        </section>
      ) : null}

      <div className="border-t border-line/70 pt-3">
        <ModelSnippetBox model={model} />
      </div>
    </div>
  )
}
