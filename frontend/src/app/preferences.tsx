import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'

import {
  ACCENTS,
  ACCENT_KEY,
  BASEMAP_KEY,
  DENSITIES,
  DENSITY_KEY,
  MOTION_KEY,
  MOTION_PREFERENCES,
  THEME_KEY,
  UNITS_KEY,
  readChartDefaults,
  readEnum,
  readOptionalEnum,
  clearEnum,
  writeChartDefaults,
  writeEnum,
  type AccentId,
  type ChartDefaults,
  type Density,
  type EffectiveMotion,
  type MotionPreference,
} from '@/features/settings/storage'
import { readChartPalette, type ChartPalette, type ThemeChoice } from '@/lib/chart-theme'
import type { UnitSystem } from '@/lib/format'

export type BasemapId = 'positron' | 'dark' | 'voyager' | 'topo'
const BASEMAPS = ['positron', 'dark', 'voyager', 'topo'] as const

export type NavLayout = 'sidebar' | 'topbar' | 'compact'
export const NAV_LAYOUTS = ['sidebar', 'topbar', 'compact'] as const
export const NAV_LAYOUT_KEY = 'meteoml.navLayout'

interface PreferencesValue {
  theme: ThemeChoice
  isDark: boolean
  setTheme: (theme: ThemeChoice) => void
  /** Bounded accent pair; only interaction colour changes. */
  accent: AccentId
  setAccent: (accent: AccentId) => void
  density: Density
  setDensity: (density: Density) => void
  /** Desktop shell navigation distribution (`Barra lateral` | `Barra superior` | `Compacta`). */
  navLayout: NavLayout
  setNavLayout: (layout: NavLayout) => void
  units: UnitSystem
  setUnits: (units: UnitSystem) => void
  /** Stored intensity; the OS reduction is applied on top. */
  motion: MotionPreference
  setMotion: (motion: MotionPreference) => void
  /** Resolved mode written to `<html data-motion>`. */
  effectiveMotion: EffectiveMotion
  /** Keyless basemap; `null` means "follow the theme", which is the default. */
  basemap: BasemapId
  /** `null` clears the explicit choice so the basemap follows the theme again. */
  setBasemap: (basemap: BasemapId | null) => void
  /** Defaults for the station page and new chart widgets. A URL param wins. */
  chartDefaults: ChartDefaults
  setChartDefaults: (defaults: ChartDefaults) => void
  locale: string
  palette: ChartPalette
}

const PreferencesContext = createContext<PreferencesValue | null>(null)

function prefersDark(): boolean {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches === true
  )
}

/**
 * The effective mode can only get stricter than the stored one: if the OS asks
 * for reduction, no option can re-enable movement.
 */
export function resolveMotion(
  preference: MotionPreference,
  systemReduced: boolean,
): EffectiveMotion {
  if (preference === 'off') return 'off'
  if (preference === 'subtle') return 'subtle'
  return systemReduced ? 'subtle' : 'full'
}

const LIGHT_THEME_COLOR = '#f3f5f7'
const DARK_THEME_COLOR = '#0b0d11'

function syncThemeColorMeta(theme: ThemeChoice, isDark: boolean) {
  if (typeof document === 'undefined') return
  const metas = document.querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')
  if (!metas.length) return
  if (theme === 'system') {
    metas.forEach((meta) => {
      if (meta.media.includes('dark')) meta.content = DARK_THEME_COLOR
      else if (meta.media.includes('light')) meta.content = LIGHT_THEME_COLOR
      else meta.content = isDark ? DARK_THEME_COLOR : LIGHT_THEME_COLOR
    })
    return
  }
  const activeColor = isDark ? DARK_THEME_COLOR : LIGHT_THEME_COLOR
  metas.forEach((meta) => {
    meta.content = activeColor
  })
}

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeChoice>(() =>
    readEnum(THEME_KEY, ['light', 'dark', 'system'] as const, 'system'),
  )
  const [accent, setAccentState] = useState<AccentId>(() =>
    readEnum(ACCENT_KEY, ACCENTS, 'cielo'),
  )
  const [density, setDensityState] = useState<Density>(() =>
    readEnum(DENSITY_KEY, DENSITIES, 'comfortable'),
  )
  const [navLayout, setNavLayoutState] = useState<NavLayout>(() =>
    readEnum(NAV_LAYOUT_KEY, NAV_LAYOUTS, 'sidebar'),
  )
  const [units, setUnitsState] = useState<UnitSystem>(() =>
    readEnum(UNITS_KEY, ['metric', 'imperial'] as const, 'metric'),
  )
  const [motion, setMotionState] = useState<MotionPreference>(() =>
    readEnum(MOTION_KEY, MOTION_PREFERENCES, 'system'),
  )
  const [systemDark, setSystemDark] = useState(prefersDark)
  const [systemReduced, setSystemReduced] = useState(prefersReducedMotion)
  const [chartDefaults, setChartDefaultsState] = useState<ChartDefaults>(readChartDefaults)
  /* Explicit choice wins; until there is one the basemap follows the *resolved*
     theme, so flipping to dark does not leave a white map in a dark shell.
     `null` is what distinguishes "never chosen" from "chose positron". */
  const [explicitBasemap, setExplicitBasemap] = useState<BasemapId | null>(() =>
    readOptionalEnum(BASEMAP_KEY, BASEMAPS),
  )

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const onChange = (event: MediaQueryListEvent) => setSystemDark(event.matches)
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])

  useEffect(() => {
    const media = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    if (!media) return
    const onChange = (event: MediaQueryListEvent) => setSystemReduced(event.matches)
    media.addEventListener?.('change', onChange)
    return () => media.removeEventListener?.('change', onChange)
  }, [])

  const isDark = theme === 'dark' || (theme === 'system' && systemDark)
  const basemap: BasemapId = explicitBasemap ?? (isDark ? 'dark' : 'positron')
  const effectiveMotion = resolveMotion(motion, systemReduced)

  /* The `dark` class and the preference attributes live on <html>, so the chart
   * palette read from `getComputedStyle` must run *after* they flip. A post-paint
   * effect leaves the charts one theme behind until the next toggle; a layout
   * effect applies them before paint and `applied` mirrors what is actually on
   * the DOM, so the palette recomputes in the same commit. */
  const [applied, setApplied] = useState(() => ({
    dark: typeof document !== 'undefined' && document.documentElement.classList.contains('dark'),
    accent: typeof document !== 'undefined' ? (document.documentElement.dataset.accent ?? '') : '',
  }))

  useLayoutEffect(() => {
    const root = document.documentElement
    root.classList.toggle('dark', isDark)
    root.dataset.accent = accent
    root.dataset.density = density
    root.dataset.navLayout = navLayout
    root.dataset.motion = effectiveMotion
    syncThemeColorMeta(theme, isDark)
    /* Only bump `applied` when theme or accent actually changed so toggling
       density, layout or motion preserves `palette` object identity and avoids
       re-running downstream MapLibre layer syncs. */
    setApplied((prev) =>
      prev.dark === isDark && prev.accent === accent ? prev : { dark: isDark, accent },
    )
  }, [accent, density, effectiveMotion, isDark, navLayout, theme])

  const setTheme = useCallback((next: ThemeChoice) => {
    setThemeState(next)
    writeEnum(THEME_KEY, next)
  }, [])

  const setAccent = useCallback((next: AccentId) => {
    setAccentState(next)
    writeEnum(ACCENT_KEY, next)
  }, [])

  const setDensity = useCallback((next: Density) => {
    setDensityState(next)
    writeEnum(DENSITY_KEY, next)
  }, [])

  const setNavLayout = useCallback((next: NavLayout) => {
    setNavLayoutState(next)
    writeEnum(NAV_LAYOUT_KEY, next)
  }, [])

  const setUnits = useCallback((next: UnitSystem) => {
    setUnitsState(next)
    writeEnum(UNITS_KEY, next)
  }, [])

  const setMotion = useCallback((next: MotionPreference) => {
    setMotionState(next)
    writeEnum(MOTION_KEY, next)
  }, [])

  const setBasemap = useCallback((next: BasemapId | null) => {
    setExplicitBasemap(next)
    if (next) writeEnum(BASEMAP_KEY, next)
    else clearEnum(BASEMAP_KEY)
  }, [])

  const setChartDefaults = useCallback((next: ChartDefaults) => {
    setChartDefaultsState(next)
    writeChartDefaults(next)
  }, [])

  /* Recomputed only when the applied theme or accent changes. */
  const palette = useMemo(
    () => readChartPalette(applied.dark),
    [applied.dark, applied.accent],
  )

  const value = useMemo<PreferencesValue>(
    () => ({
      theme,
      isDark,
      setTheme,
      accent,
      setAccent,
      density,
      setDensity,
      navLayout,
      setNavLayout,
      units,
      setUnits,
      motion,
      setMotion,
      effectiveMotion,
      basemap,
      setBasemap,
      chartDefaults,
      setChartDefaults,
      locale: 'es-ES',
      palette,
    }),
    [
      theme,
      isDark,
      setTheme,
      accent,
      setAccent,
      density,
      setDensity,
      navLayout,
      setNavLayout,
      units,
      setUnits,
      motion,
      setMotion,
      effectiveMotion,
      basemap,
      setBasemap,
      chartDefaults,
      setChartDefaults,
      palette,
    ],
  )

  return <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>
}

export function usePreferences(): PreferencesValue {
  const context = useContext(PreferencesContext)
  if (!context) throw new Error('usePreferences must be used within PreferencesProvider')
  return context
}

/** Optional reader for shared shell primitives that may mount standalone in tests. */
export function useOptionalPreferences(): PreferencesValue | null {
  return useContext(PreferencesContext)
}
