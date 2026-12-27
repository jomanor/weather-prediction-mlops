import {
  Activity,
  CloudDownload,
  Cpu,
  Database,
  GitCompareArrows,
  Layers,
  Server,
  ShieldCheck,
  X,
} from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'

import type { WeatherQuality } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { buildChampionMatrix } from '@/features/system/components/ChampionMatrix'
import { ML_GLOSSARY } from '@/features/system/lib/model-utils'
import { evaluatePromotionGates } from '@/features/system/lib/promotion-gates'
import type {
  ModelsDrift,
  ModelsShadow,
  ModelsVerification,
  ServiceMetrics,
  SystemModel,
} from '@/features/system/queries'
import { cn } from '@/lib/cn'
import {
  EMPTY,
  formatAgeHours,
  formatDateTime,
  formatInteger,
  formatNumber,
  formatPercent,
  formatRelative,
  isNum,
  PRECISION,
} from '@/lib/format'
import { driftTone } from '@/lib/models'

type NodeTone = 'ok' | 'warn' | 'bad' | 'neutral'

interface DagNode {
  id: string
  step: number
  title: string
  subtitle: string
  icon: LucideIcon
  tone: NodeTone
  metric: string
  module: string
  details: Array<[string, string]>
  guarantees: string[]
  actionLabel?: string
  onAction?: () => void
}

const BAR_CLASS: Record<NodeTone, string> = {
  ok: 'bg-ok',
  warn: 'bg-warn',
  bad: 'bg-bad',
  neutral: 'bg-line-strong',
}

const DOT_CLASS: Record<NodeTone, string> = {
  ok: 'bg-ok',
  warn: 'bg-warn',
  bad: 'bg-bad',
  neutral: 'bg-fg-3',
}

interface PipelineDagProps {
  models: readonly SystemModel[]
  quality: WeatherQuality | null | undefined
  metrics: ServiceMetrics | null | undefined
  verification: ModelsVerification | null | undefined
  shadow: ModelsShadow | null | undefined
  drift: ModelsDrift | null | undefined
  onOpenArena?: () => void
}

/**
 * Interactive 7-node live MLOps Pipeline Lineage DAG driven by real API data:
 * Fuentes -> Ingesta -> Variables -> Entrenamiento -> Validación y Promoción ->
 * API FastAPI -> Verificación y Deriva.
 */
export function PipelineDag({
  models,
  quality,
  metrics,
  verification,
  shadow,
  drift,
  onOpenArena,
}: PipelineDagProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null)

  useEffect(() => {
    if (!selectedId) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setSelectedId(null)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedId])

  const nodes = useMemo<DagNode[]>(() => {
    // 1. Fuentes (Open-Meteo + AEMET)
    const aemetState = metrics?.upstreams?.aemet?.state ?? null
    const aemetFails = metrics?.upstreams?.aemet?.consecutive_failures ?? 0
    const sourcesTone: NodeTone =
      aemetState === 'open'
        ? 'bad'
        : aemetState === 'half_open'
          ? 'warn'
          : metrics
            ? 'ok'
            : 'neutral'
    const sourcesMetric =
      aemetState === 'open'
        ? 'AEMET en pausa'
        : aemetState === 'half_open'
          ? 'AEMET en sonda'
          : metrics
            ? '2 fuentes activas'
            : 'Sin lectura'

    // 2. Ingesta (raw_weather)
    const cities = quality?.cities ?? []
    const totalExpected = cities.reduce((sum, c) => sum + c.expected_hours, 0)
    const totalObserved = cities.reduce((sum, c) => sum + c.observed_hours, 0)
    const nationalPct = totalExpected > 0 ? (totalObserved / totalExpected) * 100 : null
    const flaggedCount = cities.filter((c) => c.status !== 'ok').length
    const freshest = cities
      .map((c) => c.last_observed_at)
      .filter((v): v is string => Boolean(v))
      .sort()
      .at(-1)
    const ingestTone: NodeTone =
      cities.length === 0
        ? 'neutral'
        : cities.some((c) => c.status === 'bad')
          ? 'bad'
          : flaggedCount > 0
            ? 'warn'
            : 'ok'

    // 3. Variables (merge_asof)
    const maxGap = cities.reduce<number | null>(
      (max, c) => (isNum(c.max_gap_hours) ? Math.max(max ?? 0, c.max_gap_hours) : max),
      null,
    )
    const meanNullRate =
      cities.length > 0
        ? cities.reduce((sum, c) => sum + (c.null_rate ?? 0), 0) / cities.length
        : null
    const featureCount =
      models.find((m) => isNum(m.data_snapshot?.feature_count))?.data_snapshot?.feature_count ?? 46
    const featuresTone: NodeTone =
      cities.length === 0
        ? 'neutral'
        : isNum(meanNullRate) && meanNullRate > 0.1
          ? 'warn'
          : 'ok'

    // 4. Entrenamiento (CQR + Isotónica)
    const newestModel = [...models]
      .filter((m) => Boolean(m.created_at))
      .sort((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? ''))[0]
    const trainDurations = models
      .map((m) => m.lineage?.training_duration_seconds)
      .filter((v): v is number => isNum(v))
    const meanTrainSecs =
      trainDurations.length > 0
        ? trainDurations.reduce((sum, v) => sum + v, 0) / trainDurations.length
        : null
    const snapshotRows =
      models.find((m) => isNum(m.data_snapshot?.rows))?.data_snapshot?.rows ?? null
    const trainTone: NodeTone = models.length === 0 ? 'neutral' : 'ok'

    // 5. Validación y Promoción
    const slots = buildChampionMatrix(models)
    const prodSlots = slots.filter((s) => s.champion !== null).length
    const stagingSlots = slots.filter((s) => s.challenger !== null)
    let passCount = 0
    let holdCount = 0
    for (const slot of stagingSlots) {
      const verdict = evaluatePromotionGates(slot.challenger!, slot.champion).verdict
      if (verdict === 'APROBADO') passCount += 1
      else holdCount += 1
    }
    const promoTone: NodeTone =
      models.length === 0
        ? 'neutral'
        : prodSlots < slots.length || holdCount > 0
          ? 'warn'
          : 'ok'

    // 6. API FastAPI
    const p95 = metrics?.slo.p95_ms ?? null
    const targetMs = metrics?.slo.latency_p95_ms_target ?? 2000
    const apiOk =
      metrics !== null &&
      metrics !== undefined &&
      metrics.slo.met &&
      metrics.requests.errors_5xx === 0 &&
      metrics.database.indexes.ok !== false
    const apiTone: NodeTone = !metrics
      ? 'neutral'
      : !metrics.slo.met || metrics.requests.errors_5xx > 0
        ? 'bad'
        : apiOk
          ? 'ok'
          : 'warn'

    // 7. Verificación y Deriva
    const maxPsi = drift?.max_psi ?? null
    const verifiedTotal = (verification?.horizons ?? []).reduce((sum, row) => sum + row.n, 0)
    const verifyTone: NodeTone = isNum(maxPsi)
      ? driftTone(maxPsi)
      : verifiedTotal > 0
        ? 'ok'
        : 'neutral'

    return [
      {
        id: 'fuentes',
        step: 1,
        title: 'Fuentes',
        subtitle: 'Open-Meteo + AEMET',
        icon: CloudDownload,
        tone: sourcesTone,
        metric: sourcesMetric,
        module: 'Open-Meteo · AEMET OpenData',
        details: [
          ['Red de estaciones', `${formatInteger(cities.length || 14)} estaciones`],
          [
            'Estado AEMET',
            aemetState === 'open'
              ? 'Circuito abierto'
              : aemetState === 'half_open'
                ? 'En sonda'
                : 'Operativo',
          ],
          ['Fallos consecutivos', formatInteger(aemetFails)],
        ],
        guarantees: [
          'Circuit breaker ante caídas externas sin cortar predicciones.',
          'Consultas horarias normalizadas en UTC.',
        ],
      },
      {
        id: 'ingesta',
        step: 2,
        title: 'Ingesta',
        subtitle: 'raw_weather',
        icon: Database,
        tone: ingestTone,
        metric: isNum(nationalPct)
          ? formatPercent(nationalPct, PRECISION.probability)
          : 'Sin lectura',
        module: 'scripts/ingest_weather.py → raw_weather',
        details: [
          [
            'Datos completos (7 d)',
            isNum(nationalPct) ? formatPercent(nationalPct, PRECISION.probability) : EMPTY,
          ],
          [
            'Horas registradas',
            totalExpected > 0
              ? `${formatInteger(totalObserved)} / ${formatInteger(totalExpected)} h`
              : EMPTY,
          ],
          ['Último dato', freshest ? formatAgeHours(freshest) : EMPTY],
          ['Estaciones con aviso', formatInteger(flaggedCount)],
        ],
        guarantees: [
          'Escritura idempotente por estación y hora.',
          'Retención automática con TTL de 180 días.',
        ],
      },
      {
        id: 'variables',
        step: 3,
        title: 'Variables',
        subtitle: 'merge_asof',
        icon: Layers,
        tone: featuresTone,
        metric: `${formatInteger(featureCount)} vars.`,
        module: 'pipeline.features → weather_features',
        details: [
          ['Variables calculadas', formatInteger(featureCount)],
          [
            'Hueco máximo (7 d)',
            isNum(maxGap) ? `${formatNumber(maxGap, PRECISION.temperature)} h` : EMPTY,
          ],
          [
            'Campos vacíos',
            isNum(meanNullRate)
              ? formatPercent(meanNullRate * 100, PRECISION.probability)
              : EMPTY,
          ],
        ],
        guarantees: [
          'Alineación con merge_asof (tolerancia ≤ 15 min) sin fuga futura.',
          'Retardos (1–12 h) y ventanas móviles (6–24 h) por estación.',
        ],
      },
      {
        id: 'entrenamiento',
        step: 4,
        title: 'Entreno',
        subtitle: 'CQR + Isotónica',
        icon: Cpu,
        tone: trainTone,
        metric: newestModel?.created_at
          ? formatRelative(newestModel.created_at, 'es-ES', 'short')
          : 'Sin datos',
        module: 'pipeline.train → model_registry + GridFS',
        details: [
          ['Último entrenamiento', formatDateTime(newestModel?.created_at)],
          [
            'Filas del snapshot',
            isNum(snapshotRows) ? formatInteger(snapshotRows) : EMPTY,
          ],
          [
            'Duración media',
            isNum(meanTrainSecs)
              ? `${formatNumber(meanTrainSecs, PRECISION.temperature)} s`
              : EMPTY,
          ],
          ['Artefactos totales', formatInteger(models.length)],
        ],
        guarantees: [
          `Partición temporal 60/20/20 y CQR (${ML_GLOSSARY.cqr}).`,
          'Calibración isotónica para lluvia y SHA-256 en joblib-v1.',
        ],
      },
      {
        id: 'promocion',
        step: 5,
        title: 'Promoción',
        subtitle: '6 reglas',
        icon: ShieldCheck,
        tone: promoTone,
        metric: `${prodSlots}/${slots.length} prod`,
        module: 'scripts/promote_model.py',
        details: [
          ['Ranuras en producción', `${prodSlots} de ${slots.length}`],
          ['Candidatos en staging', formatInteger(stagingSlots.length)],
          ['Veredicto candidatos', `${passCount} aprobados · ${holdCount} en espera`],
          [
            'Muestras Shadow A/B',
            formatInteger(
              shadow?.summary?.total_samples ??
                (shadow?.pairs ?? []).reduce((sum, p) => sum + p.n_samples, 0),
            ),
          ],
        ],
        guarantees: [
          'Exige integridad, muestra mínima, skill positivo y superar al campeón.',
          'Seguimiento Shadow A/B antes del cambio de campeón.',
        ],
        actionLabel: onOpenArena ? 'Abrir Comparador Arena' : undefined,
        onAction: onOpenArena,
      },
      {
        id: 'api',
        step: 6,
        title: 'API',
        subtitle: 'FastAPI',
        icon: Server,
        tone: apiTone,
        metric: isNum(p95) ? `p95 ${formatInteger(Math.round(p95))} ms` : 'Sin tráfico',
        module: 'backend/app/main.py → GET /api/v1/metrics',
        details: [
          [
            'Tiempo de respuesta p95',
            isNum(p95)
              ? `${formatInteger(Math.round(p95))} ms (objetivo < ${formatInteger(targetMs)} ms)`
              : EMPTY,
          ],
          [
            'Aciertos de caché',
            isNum(metrics?.requests.cache_hit_rate)
              ? formatPercent(metrics.requests.cache_hit_rate * 100, PRECISION.probability)
              : EMPTY,
          ],
          ['Errores de servidor (5xx)', formatInteger(metrics?.requests.errors_5xx ?? 0)],
          ['Peticiones totales', formatInteger(metrics?.requests.total ?? 0)],
        ],
        guarantees: [
          'Caché LRU en memoria e índices MongoDB verificados al arranque.',
          'Contratos JSON validados en cliente y servidor.',
        ],
      },
      {
        id: 'verificacion',
        step: 7,
        title: 'Deriva',
        subtitle: 'Verificación',
        icon: Activity,
        tone: verifyTone,
        metric: isNum(maxPsi)
          ? `PSI ${formatNumber(maxPsi, PRECISION.skill)}`
          : `${formatInteger(verifiedTotal)} verif.`,
        module: 'pipeline.verify + pipeline.drift',
        details: [
          [
            'PSI máximo reciente',
            isNum(maxPsi) ? formatNumber(maxPsi, PRECISION.skill) : EMPTY,
          ],
          ['Predicciones verificadas', formatInteger(verifiedTotal)],
          [
            'Error medio real (MAE)',
            isNum(verification?.overall?.mae)
              ? `${formatNumber(verification.overall.mae, PRECISION.error)} °C`
              : EMPTY,
          ],
          ['Último informe deriva', formatDateTime(drift?.generated_at)],
        ],
        guarantees: [
          'Compara cada predicción con la observación real al vencer el horizonte.',
          'Monitoriza deriva con PSI, Kolmogorov-Smirnov y Wasserstein.',
        ],
      },
    ]
  }, [models, quality, metrics, verification, shadow, drift, onOpenArena])

  const selectedNode = useMemo(
    () => nodes.find((node) => node.id === selectedId) ?? null,
    [nodes, selectedId],
  )
  const selectedIndex = selectedNode ? nodes.findIndex((node) => node.id === selectedNode.id) : -1

  return (
    <Panel flush>
      <PanelHeader
        compact
        title="Flujo de datos en producción"
        subtitle="Pulsa una etapa para inspeccionar"
        actions={
          <Badge dense tone="neutral">
            7 etapas
          </Badge>
        }
      />

      <div className="px-3 py-3">
        <ol
          aria-label="Etapas del flujo de datos MLOps"
          className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7"
        >
          {nodes.map((node, index) => {
            const Icon = node.icon
            const isSelected = node.id === selectedId
            const edgeHighlighted =
              selectedIndex >= 0 && (index === selectedIndex - 1 || index === selectedIndex)

            return (
              <li key={node.id} className="relative min-w-0">
                <button
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() =>
                    setSelectedId((current) => (current === node.id ? null : node.id))
                  }
                  className={cn(
                    'group relative flex min-h-20 w-full min-w-0 flex-col justify-between overflow-hidden rounded-control border px-2 py-2 text-left transition-colors',
                    'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                    isSelected
                      ? 'border-accent bg-accent-soft/60 ring-1 ring-accent'
                      : 'border-line bg-panel hover:border-line-strong hover:bg-panel-2/50',
                  )}
                >
                  <span
                    aria-hidden="true"
                    className={cn('absolute inset-x-0 top-0 h-0.5', BAR_CLASS[node.tone])}
                  />
                  <div className="flex items-center justify-between gap-1">
                    <span className="inline-flex min-w-0 items-center gap-1">
                      <span
                        aria-hidden="true"
                        className={cn('h-1.5 w-1.5 shrink-0 rounded-chip', DOT_CLASS[node.tone])}
                      />
                      <Icon aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
                    </span>
                    <span className="nums shrink-0 text-caption text-fg-3">{node.step}/7</span>
                  </div>

                  <div className="mt-1 min-w-0">
                    <div className="truncate text-label font-semibold text-fg" title={node.title}>
                      {node.title}
                    </div>
                    <div className="truncate text-caption text-fg-3" title={node.subtitle}>
                      {node.subtitle}
                    </div>
                  </div>

                  <div
                    className="nums mt-1.5 truncate text-caption font-medium text-fg-2"
                    title={node.metric}
                  >
                    {node.metric}
                  </div>
                </button>

                {index < nodes.length - 1 ? (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute -right-2 top-1/2 z-10 hidden w-2 -translate-y-1/2 items-center justify-center lg:flex"
                  >
                    <svg viewBox="0 0 8 10" className="h-2.5 w-2" fill="none">
                      <path
                        d="M1.5 1.5L6 5L1.5 8.5"
                        stroke={edgeHighlighted ? 'var(--accent)' : 'var(--line-strong)'}
                        strokeWidth="1.4"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </span>
                ) : null}
              </li>
            )
          })}
        </ol>
      </div>

      {selectedNode ? (
        <div
          role="region"
          aria-label={`Detalle de etapa ${selectedNode.title}`}
          className="border-t border-line bg-panel-2/35 px-4 py-3"
        >
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="font-display text-h2 font-semibold text-fg">
                  {selectedNode.step}. {selectedNode.title}
                </h3>
                <Badge dense tone={selectedNode.tone}>
                  {selectedNode.tone === 'ok'
                    ? 'Operativo'
                    : selectedNode.tone === 'warn'
                      ? 'En revisión'
                      : selectedNode.tone === 'bad'
                        ? 'Atención'
                        : 'Sin lectura'}
                </Badge>
              </div>
              <p className="mt-0.5 font-mono text-caption text-fg-3">{selectedNode.module}</p>
            </div>

            <div className="flex items-center gap-2">
              {selectedNode.actionLabel && selectedNode.onAction ? (
                <Button size="sm" variant="outline" onClick={selectedNode.onAction}>
                  <GitCompareArrows aria-hidden="true" className="h-3.5 w-3.5" />
                  {selectedNode.actionLabel}
                </Button>
              ) : null}
              <button
                type="button"
                onClick={() => setSelectedId(null)}
                aria-label="Cerrar detalle de etapa"
                className="inline-flex h-7 w-7 items-center justify-center rounded-control text-fg-3 hover:bg-panel hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
              >
                <X aria-hidden="true" className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          <div className="mt-3 grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
            <dl className="grid grid-cols-1 gap-x-4 gap-y-1.5 rounded-control border border-line bg-panel px-3 py-2 sm:grid-cols-2">
              {selectedNode.details.map(([label, value]) => (
                <div key={label} className="flex flex-col">
                  <dt className="text-caption text-fg-3">{label}</dt>
                  <dd className="nums text-label font-medium text-fg">{value}</dd>
                </div>
              ))}
            </dl>

            <div className="rounded-control border border-line bg-panel px-3 py-2">
              <div className="label text-fg-2">Garantías técnicas</div>
              <ul className="mt-1 space-y-1 text-caption text-fg-2">
                {selectedNode.guarantees.map((line) => (
                  <li key={line} className="flex items-start gap-1.5">
                    <span aria-hidden="true" className="mt-1.5 h-1 w-1 shrink-0 rounded-chip bg-accent" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      ) : null}
    </Panel>
  )
}
