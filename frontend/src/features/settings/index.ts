import { Settings } from 'lucide-react'
import { lazy } from 'react'

import type { FeatureManifest } from '@/app/nav'

/**
 * Ajustes: the device preference hub (§5). It is the fourth and last primary
 * destination; the shell's quick controls write the same storage keys.
 */
const load = () =>
  import('@/features/settings/SettingsPage').then((module) => ({
    default: module.SettingsPage,
  }))
const SettingsPage = lazy(load)

export const settingsFeature: FeatureManifest = {
  id: 'settings',
  navItem: {
    load,
    to: '/ajustes',
    label: 'Ajustes',
    icon: Settings,
    order: 40,
  },
  routes: [{ path: 'ajustes', component: SettingsPage }],
}
