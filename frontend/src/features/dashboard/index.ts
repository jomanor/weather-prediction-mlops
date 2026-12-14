import { lazy } from 'react'

import type { FeatureManifest } from '@/app/nav'

/**
 * Panel: the user-composable dashboard. Unlike the four primary surfaces it has
 * no server-side content — the layout lives in `localStorage` and every card is
 * a read-only view of endpoints that already exist. It is no longer a tab; the
 * registry keeps its route and Resumen/Ajustes link to it.
 */
const load = () =>
  import('@/features/dashboard/DashboardPage').then((module) => ({ default: module.DashboardPage }))
const DashboardPage = lazy(load)

export const dashboardFeature: FeatureManifest = {
  id: 'dashboard',
  routes: [{ path: 'panel', component: DashboardPage }],
}
