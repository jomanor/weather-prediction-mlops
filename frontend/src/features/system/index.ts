import { Boxes } from 'lucide-react'
import { lazy } from 'react'

import type { FeatureManifest } from '@/app/nav'

/**
 * Sistema: the 3-tab MLOps workbench (`?tab=modelos|observabilidad|benchmark`).
 * Modelos hosts the champion matrix, Champion-vs-Challenger Diff Arena, horizon
 * decay curve and draggable model registry; Observabilidad hosts the 7-node
 * pipeline DAG, calibration/conformal diagnostics, drift, diurnal errors, API
 * performance and station data quality; Benchmark compares both temperature
 * (vs AEMET) and probabilistic rain forecasts.
 */
const load = () =>
  import('@/features/system/SystemPage').then((module) => ({ default: module.SystemPage }))
const SystemPage = lazy(load)

export const systemFeature: FeatureManifest = {
  id: 'system',
  navItem: {
    load,
    to: '/sistema',
    label: 'Sistema',
    icon: Boxes,
    order: 30,
  },
  routes: [{ path: 'sistema', component: SystemPage }],
  redirects: [
    { path: 'benchmark', to: '/sistema?tab=benchmark' },
    { path: 'models', to: '/sistema?tab=modelos' },
    { path: 'analytics', to: '/estaciones' },
  ],
}
