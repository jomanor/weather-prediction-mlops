import {
  ArrowUpRight,
  ChevronDown,
  CloudRain,
  Cpu,
  Minus,
  Thermometer,
  TrendingDown,
  TrendingUp,
} from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { Link, useInRouterContext } from 'react-router-dom'

import type { Prediction } from '@/api/schemas'
import { usePreferences } from '@/app/preferences'
import { Badge } from '@/components/ui/Badge'
import { EmptyState } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { cn } from '@/lib/cn'
import {
  ageInHours,
  clamp,
  EMPTY,
  formatAgeHours,
  formatDateTime,
  formatDateTimeMs,
  formatNumber,
  formatPercent,
  formatPrecipitation,
  formatSigned,
  formatTemperature,
  isNum,
  PRECISION,
  temperatureUnit,
} from '@/lib/format'
import { forecastTargetMs, latestRun, pickHorizon } from '@/lib/predictions'
import { rampColor } from '@/lib/ramps'

/** A prediction whose source observation is older than this is flagged, not hidden.
 * Must match the API's ``PREDICTION_STALE_AFTER_HOURS`` (12 h, one authority in
 * ``backend/app/core/thresholds.py``): this is only the fallback for a legacy
 * payload with no ``stale`` flag, so it must not disagree with the server. */
export const PREDICTION_STALE_HOURS = 12

const MODEL_FAMILY_LABELS: Record<string, string> = {
  elasticnet: 'ElasticNet',
  histgradientboostingregressor: 'HistGBT',
  histgradientboostingclassifier: 'HistGBT',
  histgradientboosting: 'HistGBT',
  randomforestregressor: 'RandomForest',
  randomforestclassifier: 'RandomForest',
  randomforest: 'RandomForest',
  gradientboostedtrees: 'Gradient Boosting',
  gradientboostingregressor: 'Gradient Boosting',
  gradientboostingclassifier: 'Gradient Boosting',
  lgbmregressor: 'LightGBM',
  lgbmclassifier: 'LightGBM',
  lightgbm: 'LightGBM',
  ridge: 'Ridge',
  logisticregression: 'LogisticRegression',
  gbt: 'Gradient Boosting',
}

/**
 * Turns a raw registry artefact name (`temp_prediction_1h_ElasticNet`,
 * `rain_prediction_24h_HistGradientBoostingClassifier`) into a concise,
 * human-readable model family name without hardcoding any algorithm.
 */
export function humanizeModelName(name: string | null | undefined): string | null {
  if (!name) return null
  const stripped = name.trim().replace(/^(?:temp|rain)(?:_prediction)?_\d+h_/i, '')
  if (!stripped) return name.trim()
  const mapped = MODEL_FAMILY_LABELS[stripped.toLowerCase()]
  if (mapped) return mapped
  return stripped.replace(/(?:Regressor|Classifier)$/i, '') || stripped
}

export interface RainRegime {
  label: 'Seco' | 'Baja' | 'Posible' | 'Alta'
  tone: 'neutral' | 'ok' | 'warn' | 'accent'
}

/** Semantic meteorological probability regime for calibrated rain forecasts (`0..100`). */
export function describeRainRegime(rainPct: number | null | undefined): RainRegime | null {
  if (!isNum(rainPct)) return null
  if (rainPct < 15) return { label: 'Seco', tone: 'neutral' }
  if (rainPct < 35) return { label: 'Baja', tone: 'ok' }
  if (rainPct < 65) return { label: 'Posible', tone: 'warn' }
  return { label: 'Alta', tone: 'accent' }
}

const RAIN_SEGMENTS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90] as const

interface LatestPredictionProps {
  /** Prediction history as served (oldest -> newest); the newest run is picked here. */
  predictions: Prediction[]
  /** Selected M2 horizon; falls back to the newest row when it is missing. */
  horizon: number
  /** Latest observed station temperature in C, used for the signed forecast delta badge. */
  currentTemperature?: number | null
  /** Latest observed station precipitation in mm, shown as recent rain context. */
  currentPrecipitation?: number | null
  /**
   * The +h selector, owned by the card so one switch updates both temperature
   * and rain predictions simultaneously.
   */
  horizonControl?: ReactNode
}

export function LatestPrediction({
  predictions,
  horizon,
  currentTemperature = null,
  currentPrecipitation = null,
  horizonControl,
}: LatestPredictionProps) {
  const { units } = usePreferences()
  const inRouter = useInRouterContext()
  const [lineageOpen, setLineageOpen] = useState(false)
  const lineageId = useId()

  /* The API is chronological, so the latest forecast is the newest
     `source_timestamp` run, then the row for the selected horizon. */
  const latest = pickHorizon(latestRun(predictions), horizon)
  const hasInterval =
    latest !== undefined && isNum(latest.temp_lower) && isNum(latest.temp_upper)
  /* The API resolves age/stale from the same timestamp, so both agree; the
     local fallback keeps a legacy payload honest too. */
  const ageHours = latest?.source_age_hours ?? (latest ? ageInHours(latest.source_timestamp) : null)
  /* OR, not `??`: a legacy payload without the field parses to `stale=false`,
     and the local age must still flag it. */
  const isStale =
    latest?.stale === true || (ageHours !== null && ageHours > PREDICTION_STALE_HOURS)
  /* One string, not a label plus a number: the stale state must read as a
     sentence in a screen reader as well as on screen. */
  const staleNote = `origen de más de ${PREDICTION_STALE_HOURS} h`
  /* The selected chip is the horizon; the badge is only the exception (the
     newest run has no row for that horizon and `pickHorizon` fell back). */
  const showsFallback = latest !== undefined && latest.horizon_hours !== horizon

  /* Signed forecast delta against current observed station temperature (or
     source observed temperature when rendered standalone). */
  const referenceTemp = isNum(currentTemperature)
    ? currentTemperature
    : (latest?.observed_temperature ?? null)
  const deltaC =
    latest && isNum(latest.predicted_temperature) && isNum(referenceTemp)
      ? latest.predicted_temperature - referenceTemp
      : null
  const displayDelta =
    deltaC !== null ? (units === 'imperial' ? deltaC * 1.8 : deltaC) : null

  const rainPct =
    latest && isNum(latest.predicted_rain) ? clamp(latest.predicted_rain * 100, 0, 100) : null
  const rainRegime = describeRainRegime(rainPct)

  const targetMs = latest ? forecastTargetMs(latest) : null
  const tempModelLabel = humanizeModelName(latest?.temp_model_name)
  const rainModelLabel = humanizeModelName(latest?.rain_model_name)
  const activeModelSummary =
    tempModelLabel && rainModelLabel && tempModelLabel !== rainModelLabel
      ? `${tempModelLabel} / ${rainModelLabel}`
      : (tempModelLabel ?? rainModelLabel)

  /* Proportional conformal uncertainty track geometry. */
  const intervalGeometry = (() => {
    if (!hasInterval || !latest) return null
    const lower = Math.min(latest.temp_lower!, latest.temp_upper!)
    const upper = Math.max(latest.temp_lower!, latest.temp_upper!)
    const point = isNum(latest.predicted_temperature) ? latest.predicted_temperature : null
    const minVal = point !== null ? Math.min(lower, point) : lower
    const maxVal = point !== null ? Math.max(upper, point) : upper
    const rawSpan = Math.max(maxVal - minVal, 1)
    const pad = rawSpan * 0.14
    const scaleMin = minVal - pad
    const scaleMax = maxVal + pad
    const scaleSpan = scaleMax - scaleMin
    const toPct = (v: number) => clamp(((v - scaleMin) / scaleSpan) * 100, 0, 100)
    const lowerPct = toPct(lower)
    const upperPct = toPct(upper)
    const pointPct = point !== null ? toPct(point) : null
    const halfWidthC = (upper - lower) / 2
    const halfWidthDisplay = units === 'imperial' ? halfWidthC * 1.8 : halfWidthC
    return {
      lower,
      upper,
      lowerPct,
      widthPct: Math.max(4, upperPct - lowerPct),
      pointPct,
      halfWidthDisplay,
    }
  })()

  return (
    <Panel flush className="overflow-hidden">
      <PanelHeader
        title="Predicción"
        className="px-3.5 py-2.5"
        subtitle={
          latest ? (
            <span className="inline-flex flex-wrap items-baseline gap-x-2 text-fg-3">
              <span className="nums" title="Antigüedad de la observación de origen">
                {formatAgeHours(latest.source_timestamp)}
              </span>
              {isStale ? (
                <span
                  className="text-warn"
                  title={`Más de ${PREDICTION_STALE_HOURS} h desde el origen`}
                >
                  {staleNote}
                </span>
              ) : null}
            </span>
          ) : undefined
        }
        actions={
          latest && showsFallback ? (
            <Badge
              tone="model"
              title="El horizonte seleccionado no tiene fila; se muestra la más reciente"
            >
              <Cpu aria-hidden="true" className="h-3 w-3" />
              +{latest.horizon_hours} h
            </Badge>
          ) : null
        }
      />

      {!latest ? (
        <EmptyState title="Sin predicciones para esta estación" />
      ) : (
        <>
          {horizonControl ? (
            <div className="border-b border-line bg-panel-2/40 px-3.5 py-2">{horizonControl}</div>
          ) : null}

          {/* Co-equal Block 1: Temperature ML forecast + signed delta + 80% conformal interval. */}
          <div data-testid="prediction-temp-block" className="border-b border-line px-3.5 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5">
                <Thermometer aria-hidden="true" className="h-3.5 w-3.5 text-model" />
                <span className="label">Temp. prevista</span>
              </span>
              {tempModelLabel ? (
                <Badge tone="model" title={`Modelo de temperatura: ${latest.temp_model_name}`}>
                  <Cpu aria-hidden="true" className="h-3 w-3" />
                  {tempModelLabel}
                </Badge>
              ) : null}
            </div>

            <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-2">
              <span
                data-testid="predicted-temp-value"
                className="nums text-h1 font-semibold text-fg"
              >
                {formatTemperature(latest.predicted_temperature, units)}
              </span>

              {displayDelta !== null ? (
                <DeltaBadge delta={displayDelta} unit={temperatureUnit(units)} />
              ) : null}
            </div>

            {intervalGeometry ? (
              <div className="mt-3 space-y-1.5">
                <div className="flex flex-wrap items-baseline justify-between gap-2 text-caption">
                  <span className="inline-flex items-baseline gap-1.5">
                    <span className="text-fg-3">Intervalo</span>
                    <span className="nums font-medium text-fg-2">
                      {formatTemperature(intervalGeometry.lower, units, PRECISION.temperature)} –{' '}
                      {formatTemperature(intervalGeometry.upper, units, PRECISION.temperature)}
                    </span>
                  </span>
                  {isNum(latest.interval_level) ? (
                    <span className="inline-flex items-baseline gap-1">
                      <span className="text-fg-3">Nivel</span>
                      <span className="nums font-semibold text-fg-2">
                        {formatPercent(latest.interval_level * 100, PRECISION.percent)}
                      </span>
                    </span>
                  ) : null}
                </div>

                <div
                  role="img"
                  data-testid="conformal-interval-track"
                  aria-label={`Intervalo conformal entre ${formatTemperature(intervalGeometry.lower, units, PRECISION.temperature)} y ${formatTemperature(intervalGeometry.upper, units, PRECISION.temperature)}, predicción puntual ${formatTemperature(latest.predicted_temperature, units, PRECISION.temperature)}`}
                  className="relative h-2 w-full rounded-chip bg-panel-2"
                >
                  <div
                    className="absolute inset-y-0 rounded-chip border-x border-model bg-model/30"
                    style={{
                      left: `${intervalGeometry.lowerPct}%`,
                      width: `${intervalGeometry.widthPct}%`,
                    }}
                  />
                  {intervalGeometry.pointPct !== null ? (
                    <div
                      className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-panel bg-model"
                      style={{ left: `${intervalGeometry.pointPct}%` }}
                    />
                  ) : null}
                </div>

                <div className="flex items-center justify-between font-mono tabular-nums text-caption text-fg-3">
                  <span>{formatTemperature(intervalGeometry.lower, units, PRECISION.temperature)}</span>
                  <span>
                    ±{formatNumber(intervalGeometry.halfWidthDisplay, PRECISION.temperature)}{' '}
                    {temperatureUnit(units)}
                  </span>
                  <span>{formatTemperature(intervalGeometry.upper, units, PRECISION.temperature)}</span>
                </div>
              </div>
            ) : null}
          </div>

          {/* Co-equal Block 2: Rain ML probability forecast + semantic regime + 50% threshold meter. */}
          <div data-testid="prediction-rain-block" className="border-b border-line px-3.5 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5">
                <CloudRain aria-hidden="true" className="h-3.5 w-3.5 text-rain-4" />
                <span className="label">Lluvia prevista</span>
              </span>
              {rainModelLabel ? (
                <Badge tone="model" title={`Modelo de lluvia: ${latest.rain_model_name}`}>
                  <Cpu aria-hidden="true" className="h-3 w-3" />
                  {rainModelLabel}
                </Badge>
              ) : null}
            </div>

            <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-2">
              <span
                data-testid="predicted-rain-value"
                className="nums text-h1 font-semibold text-fg"
              >
                {isNum(rainPct) ? formatPercent(rainPct, PRECISION.percent) : EMPTY}
              </span>

              {rainRegime ? (
                <span data-testid="rain-regime-badge">
                  <Badge tone={rainRegime.tone}>{rainRegime.label}</Badge>
                </span>
              ) : null}
            </div>

            <div className="mt-3 space-y-1.5">
              <div
                className="relative"
                role="progressbar"
                aria-label="Probabilidad de lluvia"
                aria-valuenow={isNum(rainPct) ? Math.round(rainPct) : 0}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <div className="grid h-2.5 grid-cols-10 gap-0.5">
                  {RAIN_SEGMENTS.map((start) => {
                    const fillRatio = isNum(rainPct)
                      ? clamp((rainPct - start) / 10, 0, 1)
                      : 0
                    return (
                      <div
                        key={start}
                        className="relative overflow-hidden rounded-chip bg-panel-2"
                      >
                        {fillRatio > 0 ? (
                          <div
                            className="h-full rounded-chip"
                            style={{
                              width: `${Math.round(fillRatio * 100)}%`,
                              backgroundColor: rampColor('rain', Math.max(25, start + 10), [0, 100]),
                            }}
                          />
                        ) : null}
                      </div>
                    )
                  })}
                </div>
                <span
                  aria-hidden="true"
                  data-testid="rain-threshold-marker"
                  title="Umbral de decisión 50%"
                  className="pointer-events-none absolute -top-0.5 -bottom-0.5 left-1/2 w-0.5 -translate-x-1/2 rounded-chip bg-fg-2"
                />
              </div>

              <div className="flex items-center justify-between font-mono tabular-nums text-caption text-fg-3">
                <span>0%</span>
                <span>Umbral 50%</span>
                <span>100%</span>
              </div>

              {isNum(currentPrecipitation) ? (
                <div className="flex items-baseline justify-between gap-2 pt-0.5 text-caption">
                  <span className="text-fg-3">Lluvia observada</span>
                  <span
                    data-testid="observed-rain-context"
                    className="nums font-medium text-fg-2"
                  >
                    {formatPrecipitation(currentPrecipitation, units)}
                  </span>
                </div>
              ) : null}
            </div>
          </div>

          {/* Compact origin reference & active models summary. */}
          <dl className="space-y-1 border-b border-line px-3.5 py-2 text-caption">
            <div className="flex items-baseline justify-between gap-3">
              <dt className="text-fg-3">Observado origen</dt>
              <dd className="nums font-medium text-fg-2">
                {formatTemperature(
                  isNum(latest.observed_temperature) ? latest.observed_temperature : referenceTemp,
                  units,
                )}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-3">
              <dt className="text-fg-3">Instante origen</dt>
              <dd className="nums text-fg-2">{formatDateTime(latest.source_timestamp)}</dd>
            </div>
            {activeModelSummary ? (
              <div className="flex items-baseline justify-between gap-3">
                <dt className="text-fg-3">Modelo activo</dt>
                <dd className="truncate font-medium text-fg-2">{activeModelSummary}</dd>
              </div>
            ) : null}
          </dl>

          {/* Collapsible MLOps model lineage disclosure: quiet by default for
              weather readers, one click away for ML/MLOps inspection. */}
          <div>
            <button
              type="button"
              aria-expanded={lineageOpen}
              aria-controls={lineageId}
              onClick={() => setLineageOpen((open) => !open)}
              className="motion-ui flex min-h-11 w-full items-center justify-between gap-2 px-3.5 py-2 text-caption font-medium text-fg-2 hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent md:min-h-8 pointer-coarse:min-h-11"
            >
              <span className="inline-flex items-center gap-1.5">
                <Cpu aria-hidden="true" className="h-3.5 w-3.5 text-fg-3" />
                <span>Linaje del modelo</span>
              </span>
              <ChevronDown
                aria-hidden="true"
                className={cn('h-4 w-4 text-fg-3 motion-ui', lineageOpen && 'rotate-180')}
              />
            </button>

            {lineageOpen ? (
              <div id={lineageId} className="border-t border-line bg-panel-2/40 px-3.5 py-2.5">
                <dl className="space-y-1.5 text-caption">
                  <LineageRow label="Artefacto temp." mono value={latest.temp_model_name ?? EMPTY} />
                  <LineageRow label="Versión temp." mono value={latest.temp_model_version ?? EMPTY} />
                  {latest.rain_model_name || latest.rain_model_version ? (
                    <>
                      <LineageRow
                        label="Artefacto lluvia"
                        mono
                        value={latest.rain_model_name ?? EMPTY}
                      />
                      <LineageRow
                        label="Versión lluvia"
                        mono
                        value={latest.rain_model_version ?? EMPTY}
                      />
                    </>
                  ) : null}
                  <LineageRow label="Emitida" value={formatDateTime(latest.prediction_timestamp)} />
                  <LineageRow
                    label="Objetivo válido"
                    value={targetMs !== null ? formatDateTimeMs(targetMs) : EMPTY}
                  />
                </dl>

                <div className="mt-2.5 border-t border-line pt-2">
                  {inRouter ? (
                    <Link
                      to="/sistema?tab=modelos"
                      className="inline-flex min-h-11 items-center gap-1 text-caption font-semibold text-accent underline-offset-2 hover:underline md:min-h-6 pointer-coarse:min-h-11"
                    >
                      Abrir registro en Sistema
                      <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
                    </Link>
                  ) : (
                    <a
                      href="/sistema?tab=modelos"
                      className="inline-flex min-h-11 items-center gap-1 text-caption font-semibold text-accent underline-offset-2 hover:underline md:min-h-6 pointer-coarse:min-h-11"
                    >
                      Abrir registro en Sistema
                      <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>
              </div>
            ) : null}
          </div>
        </>
      )}
    </Panel>
  )
}

function DeltaBadge({ delta, unit }: { delta: number; unit: string }) {
  const warming = delta > 0.05
  const cooling = delta < -0.05
  const Icon = warming ? TrendingUp : cooling ? TrendingDown : Minus
  return (
    <span
      data-testid="forecast-delta-badge"
      title="Diferencia respecto a la temperatura observada actual"
      className={cn(
        'nums inline-flex items-center gap-1 rounded-control border px-2 py-0.5 text-caption font-semibold',
        warming
          ? 'border-warn/35 bg-panel-2 text-warn'
          : cooling
            ? 'border-accent/35 bg-accent-soft text-accent'
            : 'border-line bg-panel-2 text-fg-3',
      )}
    >
      <Icon aria-hidden="true" className="h-3 w-3 shrink-0" />
      <span>
        {formatSigned(delta, PRECISION.temperature)} {unit}
      </span>
    </span>
  )
}

function LineageRow({
  label,
  value,
  mono = false,
}: {
  label: string
  value: string
  mono?: boolean
}) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
      <dt className="text-fg-3">{label}</dt>
      <dd
        className={cn(
          'break-all text-right text-fg-2',
          mono ? 'font-mono tabular-nums' : 'nums',
        )}
      >
        {value}
      </dd>
    </div>
  )
}
