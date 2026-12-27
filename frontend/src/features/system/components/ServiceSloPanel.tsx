import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Database,
  Gauge,
} from 'lucide-react'
import { useMemo, useState } from 'react'

import { Badge } from '@/components/ui/Badge'
import { Button } from '@/components/ui/Button'
import { ErrorState, Skeleton } from '@/components/ui/Feedback'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Readout } from '@/components/ui/Readout'
import { useServiceMetrics, type ServiceMetrics } from '@/features/system/queries'
import { cn } from '@/lib/cn'
import {
  clamp,
  EMPTY,
  formatInteger,
  formatPercent,
  isNum,
  PRECISION,
} from '@/lib/format'

const UPSTREAM_LABELS: Record<string, string> = {
  aemet: 'AEMET',
  open_meteo: 'Open-Meteo',
  'open-meteo': 'Open-Meteo',
  opensky: 'OpenSky',
  rainviewer: 'RainViewer',
}

function formatUpstreamName(raw: string): string {
  const mapped = UPSTREAM_LABELS[raw.toLowerCase()]
  if (mapped) return mapped
  return raw
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase())
}

function formatUptime(seconds: number | null): string {
  if (!isNum(seconds) || seconds < 0) return EMPTY
  const totalMinutes = Math.floor(seconds / 60)
  if (totalMinutes < 1) return `${formatInteger(Math.round(seconds))} s`
  const hours = Math.floor(totalMinutes / 60)
  const minutes = totalMinutes % 60
  if (hours < 24) {
    return hours > 0
      ? `${formatInteger(hours)} h ${formatInteger(minutes)} min`
      : `${formatInteger(minutes)} min`
  }
  const days = Math.floor(hours / 24)
  const remHours = hours % 24
  return `${formatInteger(days)} d ${formatInteger(remHours)} h`
}

function formatMs(ms: number | null): string {
  if (!isNum(ms)) return EMPTY
  return `${formatInteger(Math.round(ms))} ms`
}

/**
 * Derive conservative process-wide p50 and p99 estimates when the backend only
 * reports top-level `slo.p95_ms` plus per-route quantiles.
 */
function deriveLatencyQuantiles(data: ServiceMetrics): {
  p50: number | null
  p95: number | null
  p99: number | null
  derivedFromRoutes: boolean
} {
  const p95 = data.slo.p95_ms
  if (isNum(data.slo.p50_ms) && isNum(data.slo.p99_ms)) {
    return { p50: data.slo.p50_ms, p95, p99: data.slo.p99_ms, derivedFromRoutes: false }
  }
  const populated = data.routes.filter((route) => route.count > 0)
  if (populated.length === 0) {
    return {
      p50: data.slo.p50_ms,
      p95,
      p99: data.slo.p99_ms,
      derivedFromRoutes: false,
    }
  }
  const totalCount = populated.reduce((sum, route) => sum + route.count, 0)
  const weightedP50 =
    totalCount > 0 && populated.every((route) => isNum(route.p50_ms))
      ? populated.reduce((sum, route) => sum + (route.p50_ms ?? 0) * route.count, 0) / totalCount
      : null
  const p99Values = populated.map((route) => route.p99_ms).filter(isNum)
  const maxP99 = p99Values.length ? Math.max(...p99Values) : null

  return {
    p50: data.slo.p50_ms ?? weightedP50,
    p95,
    p99: data.slo.p99_ms ?? maxP99,
    derivedFromRoutes: !isNum(data.slo.p50_ms) || !isNum(data.slo.p99_ms),
  }
}

function indexBadge(ok: boolean | null, error: string | null) {
  if (ok === true) {
    return {
      tone: 'ok' as const,
      label: 'Activos',
      hint: 'Índices MongoDB verificados al arranque',
    }
  }
  if (ok === false) {
    return {
      tone: 'bad' as const,
      label: 'Error',
      hint: error ?? 'Fallo al verificar índices al arranque',
    }
  }
  return {
    tone: 'neutral' as const,
    label: 'Preparando',
    hint: 'Tarea de índices en curso',
  }
}

/**
 * Live Service Performance & Observability panel backed by `GET /metrics`.
 * Uses plain-Spanish operational copy ("Tiempo de respuesta", "Objetivos de
 * servicio", "Aciertos de caché", "Errores de servidor") and degrades quietly
 * on 404 (`data === null`).
 */
export function ServiceSloPanel({ className }: { className?: string }) {
  const metrics = useServiceMetrics()
  const [routesOpen, setRoutesOpen] = useState(false)
  const data = metrics.data

  const quantiles = useMemo(() => (data ? deriveLatencyQuantiles(data) : null), [data])
  const errorRatePct =
    data && data.requests.total > 0 ? (data.requests.errors_5xx / data.requests.total) * 100 : 0
  const cacheRatePct = isNum(data?.requests.cache_hit_rate)
    ? data.requests.cache_hit_rate * 100
    : isNum(data?.cache?.hit_rate)
      ? data.cache.hit_rate * 100
      : null

  const responseTarget = data?.slo.latency_p95_ms_target ?? 2000
  const targetMet = data?.slo.met ?? true
  const budgetRatio =
    isNum(quantiles?.p95) && responseTarget > 0 ? quantiles.p95 / responseTarget : null
  const scaleMax = Math.max(
    responseTarget * 1.25,
    isNum(quantiles?.p99) ? quantiles.p99 * 1.1 : 0,
    isNum(quantiles?.p95) ? quantiles.p95 * 1.15 : 0,
  )
  const markerPos = (ms: number | null) =>
    isNum(ms) && scaleMax > 0 ? clamp((ms / scaleMax) * 100, 0, 100) : null
  const targetPos = scaleMax > 0 ? clamp((responseTarget / scaleMax) * 100, 0, 100) : 80
  const p95Fill = markerPos(quantiles?.p95 ?? null) ?? 0
  const p50Pos = markerPos(quantiles?.p50 ?? null)
  const p99Pos = markerPos(quantiles?.p99 ?? null)
  const p95BarTone = !targetMet
    ? 'bg-bad'
    : budgetRatio !== null && budgetRatio >= 0.7
      ? 'bg-warn'
      : 'bg-ok'

  const idxStatus = data ? indexBadge(data.database.indexes.ok, data.database.indexes.error) : null
  const topRoutes = useMemo(() => (data?.routes ?? []).slice(0, 8), [data?.routes])
  const upstreamEntries = useMemo(
    () => (data?.upstreams ? Object.entries(data.upstreams) : []),
    [data?.upstreams],
  )

  return (
    <Panel flush className={className}>
      <PanelHeader
        compact
        title="Rendimiento del servicio"
        actions={
          data ? (
            <div className="flex flex-wrap items-center gap-2">
              {isNum(data.uptime_seconds) ? (
                <span className="nums inline-flex items-center gap-1 text-caption text-fg-3">
                  <Clock aria-hidden="true" className="h-3 w-3" />
                  Activo {formatUptime(data.uptime_seconds)}
                </span>
              ) : null}
              <Badge dense tone={targetMet ? 'ok' : 'bad'}>
                {targetMet ? (
                  <CheckCircle2 aria-hidden="true" className="h-3 w-3" />
                ) : (
                  <AlertTriangle aria-hidden="true" className="h-3 w-3" />
                )}
                {targetMet
                  ? `Objetivo < ${formatInteger(responseTarget)} ms`
                  : 'Objetivo de respuesta superado'}
              </Badge>
            </div>
          ) : null
        }
      />

      {metrics.isLoading ? (
        <div className="space-y-3 p-3.5">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2, 3].map((slot) => (
              <Skeleton key={slot} className="h-14 w-full" />
            ))}
          </div>
          <Skeleton className="h-7 w-full" />
        </div>
      ) : metrics.isError ? (
        <ErrorState
          title="No se pudo consultar la telemetría de la API"
          description={metrics.error.message}
          action={<Button onClick={() => metrics.refetch()}>Reintentar</Button>}
        />
      ) : !data ? (
        <div className="flex items-center gap-2.5 px-4 py-3.5 text-label text-fg-3">
          <Gauge aria-hidden="true" className="h-4 w-4 shrink-0" />
          <span>La instancia conectada no expone telemetría de tiempo de respuesta en /metrics.</span>
        </div>
      ) : (
        <>
          <div className="grid grid-cols-1 divide-y divide-line border-b border-line sm:grid-cols-2 lg:grid-cols-4 lg:divide-x lg:divide-y-0">
            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Tiempo de respuesta p95"
                value={formatMs(quantiles?.p95 ?? null)}
                hint={
                  isNum(quantiles?.p50) || isNum(quantiles?.p99)
                    ? `p50 ${formatMs(quantiles?.p50 ?? null)}, p99 ${formatMs(quantiles?.p99 ?? null)}`
                    : 'Sin tráfico registrado aún'
                }
              />
            </div>

            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Aciertos de caché"
                value={formatPercent(cacheRatePct, PRECISION.probability)}
                hint={
                  data.requests.total > 0
                    ? `${formatInteger(data.requests.cache_hits)} de ${formatInteger(data.requests.total)} peticiones`
                    : 'Sin peticiones servidas'
                }
              />
            </div>

            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Errores de servidor"
                value={formatPercent(data.requests.total > 0 ? errorRatePct : 0, PRECISION.probability)}
                trailing={
                  <Badge dense tone={data.requests.errors_5xx > 0 ? 'bad' : 'ok'}>
                    {data.requests.errors_5xx > 0
                      ? `${formatInteger(data.requests.errors_5xx)} errores`
                      : 'Sin 5xx'}
                  </Badge>
                }
                hint={`${formatInteger(data.requests.total)} peticiones totales`}
              />
            </div>

            <div className="px-3.5 py-2.5">
              <Readout
                compact
                label="Índices MongoDB"
                value={
                  idxStatus ? (
                    <Badge dense tone={idxStatus.tone}>
                      <Database aria-hidden="true" className="h-3 w-3" />
                      {idxStatus.label}
                    </Badge>
                  ) : (
                    EMPTY
                  )
                }
                hint={idxStatus?.hint}
              />
            </div>
          </div>

          <div className="border-b border-line px-3.5 py-3">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="label text-fg-2">
                Objetivos de servicio (tiempo de respuesta p95 {formatInteger(responseTarget)} ms)
              </span>
              <span className="nums text-caption text-fg-3">
                {budgetRatio !== null
                  ? `${formatPercent(budgetRatio * 100, PRECISION.percent)} del margen consumido`
                  : 'Esperando peticiones'}
              </span>
            </div>

            <div
              role="img"
              aria-label={`Tiempo de respuesta p95 ${formatMs(quantiles?.p95 ?? null)} frente al objetivo de ${formatInteger(responseTarget)} ms`}
              className="relative mt-2 h-2.5 w-full overflow-visible rounded-chip bg-panel-2"
            >
              <div
                className={cn('h-full rounded-chip', p95BarTone)}
                style={{ width: `${p95Fill}%` }}
              />
              {p50Pos !== null ? (
                <span
                  aria-hidden="true"
                  title={`p50: ${formatMs(quantiles?.p50 ?? null)}`}
                  className="absolute top-0 h-2.5 w-0.5 bg-fg"
                  style={{ left: `${p50Pos}%` }}
                />
              ) : null}
              {p99Pos !== null ? (
                <span
                  aria-hidden="true"
                  title={`p99: ${formatMs(quantiles?.p99 ?? null)}`}
                  className="absolute top-0 h-2.5 w-0.5 bg-fg-3"
                  style={{ left: `${p99Pos}%` }}
                />
              ) : null}
              <span
                aria-hidden="true"
                title={`Objetivo de servicio: ${formatInteger(responseTarget)} ms`}
                className="absolute -top-1 h-4.5 w-0 border-r border-dashed border-fg-2"
                style={{ left: `${targetPos}%` }}
              />
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-caption text-fg-3">
              <span className="nums">
                p50 <strong className="font-semibold text-fg-2">{formatMs(quantiles?.p50 ?? null)}</strong>
              </span>
              <span className="nums">
                p95 <strong className="font-semibold text-fg">{formatMs(quantiles?.p95 ?? null)}</strong>
              </span>
              <span className="nums">
                p99 <strong className="font-semibold text-fg-2">{formatMs(quantiles?.p99 ?? null)}</strong>
              </span>
              <span className="nums">
                Límite objetivo{' '}
                <strong className="font-semibold text-fg-2">{formatInteger(responseTarget)} ms</strong>
              </span>
              {data.cache && isNum(data.cache.entries) && isNum(data.cache.max_entries) ? (
                <span className="nums">
                  Caché LRU {formatInteger(data.cache.entries)}/{formatInteger(data.cache.max_entries)}
                </span>
              ) : null}
              {upstreamEntries.map(([name, info]) => (
                <span key={name} className="inline-flex items-center gap-1">
                  <span>{formatUpstreamName(name)}</span>
                  <Badge
                    dense
                    tone={info.state === 'open' ? 'bad' : info.state === 'half_open' ? 'warn' : 'ok'}
                  >
                    {info.state === 'open'
                      ? 'Circuito abierto'
                      : info.state === 'half_open'
                        ? 'Sonda'
                        : 'Operativo'}
                  </Badge>
                </span>
              ))}
            </div>
          </div>

          {topRoutes.length > 0 ? (
            <div>
              <button
                type="button"
                aria-expanded={routesOpen}
                onClick={() => setRoutesOpen((open) => !open)}
                className="flex min-h-11 w-full items-center justify-between gap-2 px-3.5 py-2 text-left text-label text-fg-2 hover:bg-panel-2/50 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent md:min-h-8 pointer-coarse:min-h-11"
              >
                <span className="inline-flex items-center gap-1.5">
                  {routesOpen ? (
                    <ChevronDown aria-hidden="true" className="h-3.5 w-3.5 text-fg-3" />
                  ) : (
                    <ChevronRight aria-hidden="true" className="h-3.5 w-3.5 text-fg-3" />
                  )}
                  Desglose por ruta ({topRoutes.length})
                </span>
              </button>

              {routesOpen ? (
                <div
                  role="region"
                  aria-label="Tiempo de respuesta y caché por ruta de la API"
                  tabIndex={0}
                  className="max-sm:overflow-x-auto border-t border-line overscroll-contain"
                >
                  <table className="w-full table-fixed border-collapse text-label">
                    <colgroup>
                      <col style={{ width: '34%' }} />
                      <col style={{ width: '12%' }} />
                      <col style={{ width: '11%' }} />
                      <col style={{ width: '11%' }} />
                      <col style={{ width: '11%' }} />
                      <col style={{ width: '11%' }} />
                      <col style={{ width: '10%' }} />
                    </colgroup>
                    <thead>
                      <tr className="border-b border-line">
                        <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal sm:px-3">
                          Ruta
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          Peticiones
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          Caché
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          p50
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          p95
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          p99
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal sm:px-3">
                          5xx
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {topRoutes.map((route) => (
                        <tr
                          key={`${route.method}-${route.route}`}
                          className="border-b border-line/60 last:border-0"
                        >
                          <td
                            className="truncate px-2 py-1.5 sm:px-3"
                            title={`${route.method} ${route.route}`}
                          >
                            <span className="font-mono text-caption text-fg-3">{route.method}</span>{' '}
                            <span className="font-mono text-caption text-fg">{route.route}</span>
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {formatInteger(route.count)}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {formatPercent(
                              isNum(route.cache_hit_rate) ? route.cache_hit_rate * 100 : null,
                              PRECISION.percent,
                            )}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {formatMs(route.p50_ms)}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right font-medium text-fg">
                            {formatMs(route.p95_ms)}
                          </td>
                          <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                            {formatMs(route.p99_ms)}
                          </td>
                          <td
                            className={cn(
                              'nums truncate px-2 py-1.5 text-right sm:px-3',
                              route.error_count > 0 ? 'font-semibold text-bad' : 'text-fg-3',
                            )}
                          >
                            {formatInteger(route.error_count)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          ) : null}
        </>
      )}
    </Panel>
  )
}
