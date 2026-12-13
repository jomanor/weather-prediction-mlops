import { LayoutGrid } from 'lucide-react'
import { lazy } from 'react'

import type { FeatureManifest } from '@/app/nav'

const load = () =>
  import('@/features/overview/OverviewPage').then((module) => ({ default: module.OverviewPage }))
const OverviewPage = lazy(load)

export const overviewFeature: FeatureManifest = {
  id: 'overview',
  navItem: {
    load,
    to: '/',
    label: 'Resumen',
    icon: LayoutGrid,
    order: 10,
  },
  routes: [{ path: '', component: OverviewPage }],
}
