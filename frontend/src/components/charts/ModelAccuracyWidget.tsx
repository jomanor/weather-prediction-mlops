import { ArrowUpRight } from 'lucide-react'
import { Link, useInRouterContext } from 'react-router-dom'

import { usePreferences } from '@/app/preferences'
import type {
  ExtendedBenchmarkSummary,
  ModelAccuracyHorizonRow,
  ModelAccuracyVerification,
} from '@/components/charts/climate-queries'
import { Badge } from '@/components/ui/Badge'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatInteger,
  formatNumber,
  formatPercent,
  formatSigned,
  isNum,
  PRECISION,
  temperatureUnit,
} from '@/lib/format'
import { convertTemperatureDelta } from '@/lib/regions'

export interface ModelAccuracyWidgetProps {
  verification?: ModelAccuracyVerification | null
  benchmark?: ExtendedBenchmarkSummary | null
  days?: number
  className?: string
}

function skillBadgeLabel(skill: number | null): string | null {
  if (!isNum(skill)) return null
  return `${formatSigned(skill * 100, PRECISION.percent)}% vs base`
}

function coverageTone(coverage: number | null): 'ok' | 'warn' | 'neutral' {
  if (!isNum(coverage)) return 'neutral'
  return coverage >= 0.72 && coverage <= 0.88 ? 'ok' : 'warn'
}

/**
 * Compact Live ML Accuracy Scorecard (Temp MAE + 80% CI Coverage + Rain Brier / Hit Rate):
 * Honest closed-loop verification across forecast horizons (+1 h..+24 h) with graceful
 * fallback to the national benchmark when closed-loop verification has 0 rows yet.
 */
export function ModelAccuracyWidget({
  verification,
  benchmark,
  days = 30,
  className,
}: ModelAccuracyWidgetProps) {
  const { units } = usePreferences()
  const inRouter = useInRouterContext()
  const tempUnit = temperatureUnit(units)

  const horizons: readonly ModelAccuracyHorizonRow[] = verification?.horizons ?? []
  const hasVerification =
    horizons.length > 0 || (verification?.overall !== null && (verification?.overall?.n ?? 0) > 0)

  /* Aggregate fallback when closed-loop verification has 0 rows yet. */
  const benchmarkCities = benchmark?.cities ?? []
  const hasBenchmarkFallback = !hasVerification && benchmarkCities.length > 0

  if (!hasVerification && !hasBenchmarkFallback) {
    return (
      <p className={cn('px-1 py-6 text-center text-body text-fg-3', className)}>
        Sin suficientes predicciones comprobadas.
      </p>
    )
  }

  /* Resolve summary KPIs strictly from real returned fields — never fabricate metrics. */
  const overall = verification?.overall ?? null
  const primaryRow = overall ?? horizons[0] ?? null

  let tempMaeC: number | null = primaryRow?.mae ?? null
  let tempSkill: number | null = primaryRow?.skill ?? null
  let coverage: number | null = primaryRow?.coverage ?? null
  let intervalLevel = primaryRow?.interval_level ?? 0.8
  let rainBrier: number | null = primaryRow?.rain_brier ?? benchmark?.rain?.model_brier ?? null
  let rainSkill: number | null = primaryRow?.rain_skill ?? benchmark?.rain?.brier_skill ?? null
  let rainHitRate: number | null = primaryRow?.rain_hit_rate ?? benchmark?.rain?.hit_rate ?? null
  let totalSamples =
    overall?.n ?? horizons.reduce((sum, row) => sum + row.n, 0)

  if (hasBenchmarkFallback) {
    let weightedMae = 0
    let weightedAemet = 0
    let nTemp = 0
    let nAemet = 0
    for (const city of benchmarkCities) {
      if (isNum(city.model.mae) && city.model.n > 0) {
        weightedMae += city.model.mae * city.model.n
        nTemp += city.model.n
      }
      if (isNum(city.aemet.mae) && city.aemet.n > 0) {
        weightedAemet += city.aemet.mae * city.aemet.n
        nAemet += city.aemet.n
      }
    }
    tempMaeC = nTemp > 0 ? weightedMae / nTemp : null
    const aemetMae = nAemet > 0 ? weightedAemet / nAemet : null
    tempSkill =
      tempMaeC !== null && aemetMae !== null && aemetMae > 0
        ? (aemetMae - tempMaeC) / aemetMae
        : null
    totalSamples = nTemp
    coverage = null
    intervalLevel = 0.8
  }

  const formatMae = (maeC: number | null) =>
    isNum(maeC)
      ? `${formatNumber(convertTemperatureDelta(maeC, units), PRECISION.error)} ${tempUnit}`
      : EMPTY

  const maxBarMae = horizons.reduce((max, row) => {
    const m = Math.max(row.mae ?? 0, row.persistence_mae ?? 0)
    return Math.max(max, m)
  }, 1.5)

  const tempSkillText = skillBadgeLabel(tempSkill)
  const rainSkillText = skillBadgeLabel(rainSkill)

  const detailLink = inRouter ? (
    <Link
      to="/sistema?tab=modelos"
      className="inline-flex items-center gap-1 text-caption font-medium text-accent hover:underline"
    >
      Abrir detalle en Sistema
      <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
    </Link>
  ) : (
    <a
      href="/sistema?tab=modelos"
      className="inline-flex items-center gap-1 text-caption font-medium text-accent hover:underline"
    >
      Abrir detalle en Sistema
      <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5" />
    </a>
  )

  return (
    <div className={cn('@container min-w-0 space-y-3', className)}>
      {/* 3-Column Summary KPI Strip */}
      <dl className="nums grid gap-2 sm:grid-cols-3">
        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-3 py-2">
          <dt className="label truncate">Error medio temp.</dt>
          <dd className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="text-numeric font-semibold text-fg">{formatMae(tempMaeC)}</span>
            {tempSkillText ? (
              <Badge tone={tempSkill !== null && tempSkill >= 0 ? 'ok' : 'warn'} dense>
                {tempSkillText}
              </Badge>
            ) : null}
          </dd>
        </div>

        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-3 py-2">
          <dt className="label truncate">
            Banda {formatPercent(intervalLevel * 100, PRECISION.percent)} acertada
          </dt>
          <dd className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="text-numeric font-semibold text-fg">
              {isNum(coverage) ? formatPercent(coverage * 100, PRECISION.percent) : EMPTY}
            </span>
            {isNum(coverage) ? (
              <Badge tone={coverageTone(coverage)} dense>
                {coverageTone(coverage) === 'ok' ? 'Bien calibrada' : 'Revisar ancho'}
              </Badge>
            ) : null}
          </dd>
          <dd className="mt-0.5 text-caption text-fg-3">
            Objetivo {formatPercent(intervalLevel * 100, PRECISION.percent)}
          </dd>
        </div>

        <div className="min-w-0 rounded-control border border-line bg-panel-2/40 px-3 py-2">
          <dt className="label truncate">Calibración lluvia</dt>
          <dd className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="text-numeric font-semibold text-fg">
              {isNum(rainBrier)
                ? `Brier ${formatNumber(rainBrier, PRECISION.error)}`
                : isNum(rainHitRate)
                  ? formatPercent(rainHitRate * 100, PRECISION.percent)
                  : EMPTY}
            </span>
            {rainSkillText ? (
              <Badge tone={rainSkill !== null && rainSkill >= 0 ? 'ok' : 'warn'} dense>
                {rainSkillText}
              </Badge>
            ) : null}
          </dd>
          {isNum(rainHitRate) ? (
            <dd className="mt-0.5 text-caption text-fg-3">
              Tasa de acierto {formatPercent(rainHitRate * 100, PRECISION.percent)}
            </dd>
          ) : null}
        </div>
      </dl>

      {/* Horizon Verification Ladder (+1 h..+24 h) */}
      {horizons.length > 0 ? (
        <div
          data-testid="ml-accuracy-ladder"
          className="space-y-1.5 rounded-control border border-line bg-panel p-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-caption text-fg-3">
            <span>Por horizonte</span>
            <span>Temp. MAE · IC 80% · Lluvia</span>
          </div>

          <ul aria-label="Acierto por horizonte" className="divide-y divide-line">
            {horizons.map((row) => {
              const maeWidth = isNum(row.mae) ? clamp((row.mae / maxBarMae) * 100, 4, 100) : 0
              const basePct = isNum(row.persistence_mae)
                ? clamp((row.persistence_mae / maxBarMae) * 100, 0, 100)
                : null
              const covPct = isNum(row.coverage) ? clamp(row.coverage * 100, 0, 100) : null

              return (
                <li
                  key={row.horizon_hours}
                  className="nums grid grid-cols-[3.25rem_minmax(0,1fr)_auto] items-center gap-2.5 py-2 first:pt-1 last:pb-1 @[32rem]:grid-cols-[3.25rem_minmax(0,1fr)_6.5rem_6.5rem]"
                >
                  <Badge tone="neutral" dense className="justify-center">
                    +{formatInteger(row.horizon_hours)} h
                  </Badge>

                  {/* Temp MAE bar + persistence reference tick */}
                  <div className="min-w-0 space-y-1">
                    <div className="flex items-center justify-between gap-2 text-caption">
                      <span className="font-semibold text-fg">{formatMae(row.mae)}</span>
                      {isNum(row.skill) ? (
                        <span
                          className={cn(
                            row.skill >= 0 ? 'text-ok' : 'text-warn',
                          )}
                        >
                          {formatSigned(row.skill * 100, PRECISION.percent)}%
                        </span>
                      ) : null}
                    </div>
                    <div className="relative h-2 w-full rounded-chip bg-panel-2">
                      {isNum(row.mae) ? (
                        <span
                          aria-hidden="true"
                          style={{ width: `${maeWidth}%` }}
                          className="block h-full rounded-chip bg-model"
                        />
                      ) : null}
                      {basePct !== null ? (
                        <span
                          aria-hidden="true"
                          style={{ left: `${basePct}%` }}
                          title={`Referencia persistencia: ${formatMae(row.persistence_mae)}`}
                          className="absolute top-0 bottom-0 w-0.5 -translate-x-1/2 bg-fg-2"
                        />
                      ) : null}
                    </div>
                  </div>

                  {/* 80% coverage mini-gauge */}
                  <div className="hidden space-y-1 @[32rem]:block">
                    <div className="flex items-center justify-between text-caption">
                      <span className="text-fg-3">IC 80%</span>
                      <span className="font-medium text-fg">
                        {covPct !== null ? formatPercent(covPct, PRECISION.percent) : EMPTY}
                      </span>
                    </div>
                    <div className="relative h-2 w-full rounded-chip bg-panel-2">
                      {covPct !== null ? (
                        <span
                          aria-hidden="true"
                          style={{ width: `${covPct}%` }}
                          className={cn(
                            'block h-full rounded-chip',
                            coverageTone(row.coverage) === 'ok' ? 'bg-ok' : 'bg-warn',
                          )}
                        />
                      ) : null}
                      <span
                        aria-hidden="true"
                        style={{ left: '80%' }}
                        className="absolute top-0 bottom-0 w-0.5 -translate-x-1/2 bg-fg-3"
                      />
                    </div>
                  </div>

                  {/* Rain Brier */}
                  <div className="text-right text-caption">
                    <div className="font-medium text-fg">
                      {isNum(row.rain_brier)
                        ? formatNumber(row.rain_brier, PRECISION.error)
                        : EMPTY}
                    </div>
                    <div className="text-fg-3">
                      {isNum(row.rain_skill)
                        ? `${formatSigned(row.rain_skill * 100, PRECISION.percent)}% lluvia`
                        : 'Brier'}
                    </div>
                  </div>
                </li>
              )
            })}
          </ul>
        </div>
      ) : (
        <p className="rounded-control border border-line bg-panel-2/40 px-3 py-2 text-caption text-fg-2">
          Benchmark nacional ({formatInteger(benchmarkCities.length)} estaciones).
        </p>
      )}

      {/* Footer sample count + deep link */}
      <div className="nums flex flex-wrap items-center justify-between gap-2 px-0.5 text-caption text-fg-3">
        <span>
          {formatInteger(totalSamples)} predicciones comprobadas · últimos {formatInteger(days)} días
        </span>
        {detailLink}
      </div>
    </div>
  )
}
