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

export type BasemapId = 'positron' | 'dark' | 'topo'
const BASEMAPS = ['positron', 'dark', 'topo'] as const

interface PreferencesValue {
  theme: ThemeChoice
  isDark: boolean
  setTheme: (theme: ThemeChoice) => void
  /** Bounded accent pair; only interaction colour changes. */
  accent: AccentId
  setAccent: (accent: AccentId) => void
  density: Density
  setDensity: (density: Density) => void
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
    root.dataset.motion = effectiveMotion
    setApplied({ dark: isDark, accent })
  }, [accent, density, effectiveMotion, isDark])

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

  /* Recomputed from the attributes actually applied to the DOM, never the
     pending values. Accent is part of the palette (focus/link colour). */
  const palette = useMemo(() => readChartPalette(applied.dark), [applied])

  const value = useMemo<PreferencesValue>(
    () => ({
      theme,
      isDark,
      setTheme,
      accent,
      setAccent,
      density,
      setDensity,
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
