import type { LucideIcon } from 'lucide-react'
import type { ComponentType, LazyExoticComponent } from 'react'

/**
 * Navigation + feature-module contract.
 *
 * A feature is a self-describing folder: its `index.ts` exports a
 * `FeatureManifest`, and `app/registry.ts` is the only place that lists it.
 */

export interface NavItem {
  /** Absolute route path, e.g. `/` or `/estaciones`. */
  to: string
  label: string
  /** Optional lucide icon, rendered by the compact (mobile) navigation. */
  icon?: LucideIcon
  /** Lower sorts first; ties break on `to`. */
  order?: number
  /**
   * Warm this surface's route chunk (and everything the page statically
   * imports: recharts, maplibre) on hover/focus. The page modules stay
   * `React.lazy`; this only moves the download off the click.
   */
  load?: () => Promise<unknown>
}

export interface FeatureRoute {
  /** Path relative to the app shell; `''` is the index route. */
  path: string
  component: LazyExoticComponent<ComponentType>
}

export interface FeatureRedirect {
  /** Legacy path relative to the app shell, e.g. `benchmark`. */
  path: string
  /** Target, search included, e.g. `/sistema?tab=benchmark`. */
  to: string
}

export interface FeatureManifest {
  /** Unique across the registry. */
  id: string
  navItem?: NavItem
  routes: FeatureRoute[]
  /**
   * Permanent redirects for paths this feature absorbed. Old deep links keep
   * working without a fourth (or fifth) surface in the navigation.
   */
  redirects?: FeatureRedirect[]
}

export function orderNavItems(items: NavItem[]): NavItem[] {
  return [...items].sort((a, b) => (a.order ?? 100) - (b.order ?? 100) || a.to.localeCompare(b.to))
}
