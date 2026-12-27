import { lazy, Suspense, useCallback } from 'react'
import { useSearchParams } from 'react-router-dom'

import { ChartSkeleton, Skeleton, TableSkeleton } from '@/components/ui/Feedback'
import { PageHeader } from '@/components/ui/PageHeader'
import { Panel } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { ModelsPanel } from '@/features/system/components/ModelsPanel'
import { useUrlState, type UrlCodec } from '@/hooks/useUrlState'

/* Heavy observability and benchmark tabs stay out of the default Modelos chunk. */
const ObservabilityPanel = lazy(() =>
  import('@/features/system/components/ObservabilityPanel').then((module) => ({
    default: module.ObservabilityPanel,
  })),
)
const BenchmarkPanel = lazy(() =>
  import('@/features/system/components/BenchmarkPanel').then((module) => ({
    default: module.BenchmarkPanel,
  })),
)

export const SYSTEM_TABS = ['modelos', 'observabilidad', 'benchmark'] as const
export type SystemTab = (typeof SYSTEM_TABS)[number]

const TABS: ReadonlyArray<{ value: SystemTab; label: string }> = [
  { value: 'modelos', label: 'Modelos' },
  { value: 'observabilidad', label: 'Observabilidad' },
  { value: 'benchmark', label: 'Benchmark' },
]

const LEGACY_TAB_ALIASES: Record<string, SystemTab> = {
  calidad: 'observabilidad',
  simulador: 'modelos',
}

/** Custom URL codec preserving legacy bookmarks (`?tab=calidad`, `?tab=simulador`). */
const systemTabCodec: UrlCodec<SystemTab> = {
  fallback: 'modelos',
  parse(raw) {
    if (!raw) return 'modelos'
    if (raw in LEGACY_TAB_ALIASES) return LEGACY_TAB_ALIASES[raw]
    return SYSTEM_TABS.find((value) => value === raw) ?? 'modelos'
  },
  format(value) {
    return value
  },
}

const TAB_SCHEMA: { tab: UrlCodec<SystemTab> } = { tab: systemTabCodec }

function SystemTabSkeleton({ kind }: { kind: 'observabilidad' | 'benchmark' }) {
  return (
    <div
      role="status"
      aria-label="Cargando sección de Sistema"
      className="space-y-4 px-4 sm:px-6"
    >
      <div className="flex flex-wrap gap-3">
        <Skeleton className="h-8 w-36" />
        <Skeleton className="h-8 w-52" />
        <Skeleton className="h-8 w-36" />
      </div>
      {kind === 'benchmark' ? (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
          <Panel flush>
            <ChartSkeleton height={260} />
          </Panel>
          <Panel flush>
            <TableSkeleton rows={4} />
          </Panel>
        </div>
      ) : (
        <Panel flush>
          <TableSkeleton rows={6} />
        </Panel>
      )}
    </div>
  )
}

/**
 * Sistema: the 3-tab MLOps Workbench (`?tab=modelos|observabilidad|benchmark`).
 * Gracefully aliases legacy `?tab=calidad -> observabilidad` and
 * `?tab=simulador -> modelos`.
 */
export function SystemPage() {
  const [state, setState] = useUrlState(TAB_SCHEMA)
  const [searchParams, setSearchParams] = useSearchParams()
  const tab = state.tab
  const autoCompare = searchParams.get('compare') === 'auto'

  const handleOpenArena = useCallback(() => {
    setSearchParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        next.delete('tab')
        next.set('compare', 'auto')
        return next
      },
      { replace: false },
    )
  }, [setSearchParams])

  return (
    <div className="space-y-3.5 pb-8">
      <PageHeader compact title="Sistema" />

      <div className="px-4 sm:px-6">
        <Segmented
          value={tab}
          onChange={(value) => setState({ tab: value }, { replace: false })}
          options={TABS}
          label="Sección de Sistema"
          className="grid w-full grid-cols-3 sm:inline-flex sm:w-auto"
        />
      </div>

      {tab === 'modelos' ? (
        <ModelsPanel autoCompare={autoCompare} />
      ) : tab === 'observabilidad' ? (
        <Suspense fallback={<SystemTabSkeleton kind="observabilidad" />}>
          <ObservabilityPanel onOpenArena={handleOpenArena} />
        </Suspense>
      ) : (
        <Suspense fallback={<SystemTabSkeleton kind="benchmark" />}>
          <BenchmarkPanel />
        </Suspense>
      )}
    </div>
  )
}
