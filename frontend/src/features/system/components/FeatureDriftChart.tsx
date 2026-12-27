import { useMemo, useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Segmented } from '@/components/ui/Segmented'
import type { FeatureDriftEntry, ModelsDrift } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import { clamp, formatNumber, formatRelative, isNum, PRECISION } from '@/lib/format'
import { driftLabel, driftTone } from '@/lib/models'

const FEATURE_LABELS: Record<string, string> = {
  temperature: 'Temperatura',
  temperature_2m: 'Temperatura (2 m)',
  apparent_temperature: 'Sensación térmica',
  humidity: 'Humedad relativa',
  relative_humidity: 'Humedad relativa',
  relative_humidity_2m: 'Humedad relativa (2 m)',
  specific_humidity: 'Humedad específica',
  dew_point: 'Punto de rocío',
  dew_point_depression: 'Depresión punto de rocío',
  dewpoint_depression: 'Depresión punto de rocío',
  pressure: 'Presión superficial',
  surface_pressure: 'Presión superficial',
  pressure_msl: 'Presión nivel del mar',
  pressure_change_3h: 'Tendencia barométrica 3 h',
  pressure_delta_3h: 'Tendencia barométrica 3 h',
  pressure_change_6h: 'Tendencia barométrica 6 h',
  wind_speed: 'Velocidad del viento',
  wind_speed_10m: 'Velocidad del viento (10 m)',
  wind_direction: 'Dirección del viento',
  wind_direction_10m: 'Dirección del viento (10 m)',
  wind_speed_80m: 'Viento a 80 m',
  wind_shear_80m_10m: 'Cizalladura vertical',
  wind_gusts: 'Rachas de viento',
  wind_gusts_10m: 'Rachas de viento (10 m)',
  precipitation: 'Precipitación',
  rain: 'Lluvia',
  cloud_cover: 'Nubosidad',
  shortwave_radiation: 'Radiación solar',
  cape: 'CAPE convectivo',
}

function humanFeature(key: string): string {
  return FEATURE_LABELS[key] ?? key.replace(/_/g, ' ')
}

const PSI_WARN = 0.1
const PSI_DRIFT = 0.25

function interpretDrift(item: FeatureDriftEntry): string {
  const psi = item.psi ?? 0
  const label = humanFeature(item.feature).toLowerCase()
  const ksPart = isNum(item.ks_pvalue)
    ? ` (KS p = ${formatNumber(item.ks_pvalue, PRECISION.error)})`
    : ''
  if (psi > PSI_DRIFT) {
    return `PSI > 0,25${ksPart}: deriva en ${label}.`
  }
  if (psi >= PSI_WARN) {
    return `PSI 0,10–0,25${ksPart}: variación moderada en ${label}.`
  }
  return `PSI < 0,10${ksPart}: ${label} estable.`
}

interface FeatureDriftChartProps {
  modelDriftPsi: Record<string, number | null>
  modelDriftDetails?: Record<
    string,
    {
      psi?: number | null
      ks_stat?: number | null
      ks_pvalue?: number | null
      wasserstein?: number | null
      status?: string | null
    }
  >
  liveDrift: ModelsDrift | null | undefined
}

type DriftSource = 'live' | 'model'

/**
 * Ranked Feature Drift (PSI / KS / Wasserstein) Diagnostic with explicit 0,10
 * (aviso) and 0,25 (deriva) markers, summary status ribbon and click-to-inspect
 * plain-Spanish interpretation.
 */
export function FeatureDriftChart({
  modelDriftPsi,
  modelDriftDetails,
  liveDrift,
}: FeatureDriftChartProps) {
  const modelEntries = useMemo<FeatureDriftEntry[]>(() => {
    const entries: FeatureDriftEntry[] = []
    for (const [feature, psi] of Object.entries(modelDriftPsi)) {
      if (!isNum(psi)) continue
      const detail = modelDriftDetails?.[feature]
      entries.push({
        feature,
        psi,
        ks_stat: isNum(detail?.ks_stat) ? detail.ks_stat : null,
        ks_pvalue: isNum(detail?.ks_pvalue) ? detail.ks_pvalue : null,
        wasserstein: isNum(detail?.wasserstein) ? detail.wasserstein : null,
        status: detail?.status ?? null,
        source: 'registry',
      })
    }
    return entries.sort((a, b) => (b.psi ?? -1) - (a.psi ?? -1))
  }, [modelDriftPsi, modelDriftDetails])

  const liveEntries = useMemo(
    () => (liveDrift?.features ?? []).filter((item) => isNum(item.psi)),
    [liveDrift],
  )
  const hasLive = liveEntries.length > 0
  const hasModel = modelEntries.length > 0

  const [preferredSource, setPreferredSource] = useState<DriftSource>('live')
  const [showAll, setShowAll] = useState(false)
  const [selectedFeature, setSelectedFeature] = useState<string | null>(null)

  const activeSource: DriftSource =
    preferredSource === 'live' && hasLive
      ? 'live'
      : hasModel
        ? 'model'
        : hasLive
          ? 'live'
          : 'model'

  const rows = activeSource === 'live' ? liveEntries : modelEntries

  const summaryCounts = useMemo(() => {
    let drift = 0
    let warn = 0
    let stable = 0
    for (const item of rows) {
      const tone = driftTone(item.psi)
      if (tone === 'bad') drift += 1
      else if (tone === 'warn') warn += 1
      else if (tone === 'ok') stable += 1
    }
    return { drift, warn, stable }
  }, [rows])

  if (!rows.length) {
    return (
      <p className="text-label text-fg-3">
        Sin datos de deriva (PSI).
      </p>
    )
  }

  const maxPsi = rows.reduce((max, item) => Math.max(max, item.psi ?? 0), 0)
  const scaleMax = Math.max(0.35, maxPsi * 1.15)
  const warnPos = clamp((PSI_WARN / scaleMax) * 100, 0, 100)
  const driftPos = clamp((PSI_DRIFT / scaleMax) * 100, 0, 100)
  const visible = showAll ? rows : rows.slice(0, 8)
  const inspected =
    (selectedFeature ? rows.find((r) => r.feature === selectedFeature) : null) ?? rows[0] ?? null

  return (
    <div className="space-y-2.5">
      {/* Status summary ribbon */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 text-caption">
          <Badge dense tone={summaryCounts.drift > 0 ? 'bad' : 'neutral'}>
            {summaryCounts.drift} en deriva
          </Badge>
          <Badge dense tone={summaryCounts.warn > 0 ? 'warn' : 'neutral'}>
            {summaryCounts.warn} en aviso
          </Badge>
          <Badge dense tone="ok">
            {summaryCounts.stable} estables
          </Badge>
          {activeSource === 'live' && liveDrift?.generated_at ? (
            <span className="nums text-fg-3">
              · {formatRelative(liveDrift.generated_at, 'es-ES', 'short')}
            </span>
          ) : null}
        </div>

        {hasLive && hasModel ? (
          <Segmented
            value={activeSource}
            onChange={setPreferredSource}
            options={[
              {
                value: 'live' as const,
                label: liveDrift?.window_days
                  ? `En vivo (${liveDrift.window_days} d)`
                  : 'En vivo',
              },
              { value: 'model' as const, label: 'Train vs Test' },
            ]}
            label="Fuente de deriva por variable"
          />
        ) : hasLive ? (
          <Badge dense tone="accent">
            En vivo{liveDrift?.window_days ? ` (${liveDrift.window_days} d)` : ''}
          </Badge>
        ) : null}
      </div>

      <ul className="space-y-1.5" aria-label="Deriva PSI por variable">
        {visible.map((item) => {
          const psi = item.psi as number
          const tone = driftTone(psi)
          const barClass =
            tone === 'bad' ? 'bg-bad' : tone === 'warn' ? 'bg-warn' : 'bg-ok'
          const widthPct = clamp((psi / scaleMax) * 100, 2, 100)
          const isSelected = inspected?.feature === item.feature

          return (
            <li key={item.feature}>
              <button
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelectedFeature(item.feature)}
                className={cn(
                  'grid w-full min-w-0 grid-cols-1 gap-1.5 rounded-control border px-2 py-1.5 text-left transition-colors sm:grid-cols-[minmax(0,9.5rem)_1fr_auto] sm:items-center sm:gap-2.5',
                  isSelected
                    ? 'border-accent/40 bg-accent-soft/50'
                    : 'border-transparent border-b-line/50 hover:bg-panel-2/50',
                )}
              >
                <div className="min-w-0">
                  <div className="truncate text-label font-medium text-fg">
                    {humanFeature(item.feature)}
                  </div>
                  <div className="truncate font-mono text-caption text-fg-3">{item.feature}</div>
                </div>

                <div className="relative flex h-4 items-center">
                  <div className="relative h-2 w-full rounded-chip bg-panel-2">
                    <div
                      className={cn('h-full rounded-chip', barClass)}
                      style={{ width: `${widthPct}%` }}
                    />
                    <span
                      aria-hidden="true"
                      title="Umbral de aviso: PSI 0,10"
                      className="absolute -top-1 h-4 w-0 border-r border-dashed border-warn"
                      style={{ left: `${warnPos}%` }}
                    />
                    <span
                      aria-hidden="true"
                      title="Umbral de deriva: PSI 0,25"
                      className="absolute -top-1 h-4 w-0 border-r border-dashed border-bad"
                      style={{ left: `${driftPos}%` }}
                    />
                  </div>
                </div>

                <div className="nums flex flex-wrap items-center justify-end gap-1.5">
                  <span className="min-w-[2.5rem] text-right text-label font-medium text-fg">
                    {formatNumber(psi, PRECISION.skill)}
                  </span>
                  <Badge dense tone={tone}>
                    {driftLabel(psi)}
                  </Badge>
                  {isNum(item.ks_stat) ? (
                    <span
                      className="text-caption text-fg-3"
                      title={
                        isNum(item.ks_pvalue)
                          ? `Kolmogorov-Smirnov (p = ${formatNumber(item.ks_pvalue, PRECISION.error)})`
                          : 'Estadístico Kolmogorov-Smirnov'
                      }
                    >
                      KS {formatNumber(item.ks_stat, PRECISION.skill)}
                    </span>
                  ) : null}
                  {isNum(item.wasserstein) ? (
                    <span className="text-caption text-fg-3" title="Distancia de Wasserstein">
                      W {formatNumber(item.wasserstein, PRECISION.error)}
                    </span>
                  ) : null}
                </div>
              </button>
            </li>
          )
        })}
      </ul>

      {inspected ? (
        <p
          aria-live="polite"
          className="rounded-control border border-line bg-panel-2/40 px-2.5 py-2 text-caption text-fg-2"
        >
          <strong className="font-semibold text-fg">{humanFeature(inspected.feature)}:</strong>{' '}
          {interpretDrift(inspected)}
        </p>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-2 text-caption text-fg-3">
        <span>Umbrales PSI: 0,10 aviso · 0,25 deriva</span>
        {rows.length > 8 ? (
          <Button size="sm" variant="ghost" onClick={() => setShowAll((prev) => !prev)}>
            {showAll ? 'Mostrar top 8' : `Ver las ${rows.length} variables`}
          </Button>
        ) : null}
      </div>
    </div>
  )
}
