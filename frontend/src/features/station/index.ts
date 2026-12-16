import { Thermometer } from 'lucide-react'
import { lazy } from 'react'

import type { FeatureManifest } from '@/app/nav'

const load = () =>
  import('@/features/station/StationPage').then((module) => ({ default: module.StationPage }))
const StationPage = lazy(load)

export const stationFeature: FeatureManifest = {
  id: 'station',
  navItem: {
    load,
    to: '/estaciones',
    label: 'Estación',
    icon: Thermometer,
    order: 20,
  },
  routes: [{ path: 'estaciones', component: StationPage }],
  redirects: [{ path: 'stations', to: '/estaciones' }],
}
