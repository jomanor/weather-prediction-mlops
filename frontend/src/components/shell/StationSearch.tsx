import { QueryClientContext, type QueryClient } from '@tanstack/react-query'
import {
  ArrowUpRight,
  Keyboard,
  Layers,
  Moon,
  PanelLeft,
  PanelLeftClose,
  PanelTop,
  RotateCcw,
  Search,
  Sun,
  X,
} from 'lucide-react'
import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { useCities } from '@/api/queries'
import type { City, StationCollection, StationsResponse } from '@/api/schemas'
import { useOptionalPreferences } from '@/app/preferences'
import { useOptionalSpatialWorkspace } from '@/components/spatial'
import { useCoarsePointer } from '@/hooks/useCoarsePointer'
import { cn } from '@/lib/cn'
import { formatTemperature, isNum } from '@/lib/format'
import {
  dispatchShortcutsToggle,
  dispatchSpatialReset,
  MAP_LAYER_TOGGLE_EVENT,
  MAP_LAYERS_SYNC_EVENT,
} from '@/lib/spatial'

/* The hint inside the field names the shortcut of this platform: a Mac or an
 * iPad reads ⌘K, everything else Ctrl K. */
const IS_MAC =
  typeof navigator !== 'undefined' &&
  /mac|iphone|ipad/i.test(`${navigator.platform} ${navigator.userAgent}`)
const SHORTCUT_HINT = IS_MAC ? '⌘K' : 'Ctrl K'

const STATIONS_KEY = ['stations'] as const
const MAP_STATIONS_KEY = ['stations', 'map'] as const
/** Shared v1 layer storage contract (`components/map/layer-catalog.ts`). */
const LAYER_STORAGE_KEY = 'meteoml.layers.v1'
const LAYER_STORAGE_VERSION = 1

interface QuickNavItem {
  kind: 'nav'
  id: string
  label: string
  hint: string
  to: string
  primary?: boolean
  keywords: readonly string[]
}

interface MapLayerAction {
  kind: 'layer'
  id: string
  /** Optional legacy alias in `meteoml.layers.v1` (e.g. `buildings` for `buildings-3d`). */
  aliasId?: string
  /** Layers sharing an exclusive group auto-swap when toggled ON (`layer-catalog.ts`). */
  exclusiveGroup?: 'surface'
  label: string
  hint: string
  defaultVisible: boolean
  defaultOpacity: number
  keywords: readonly string[]
}

/** Canonical + alias ids belonging to `exclusiveGroup: 'surface'` in `layer-catalog.ts`. */
const SURFACE_EXCLUSIVE_IDS = new Set([
  'thermal',
  'apparent',
  'humidity',
  'barometric',
  'ml-skill',
  'ml-rain',
  'rain-prob',
  'gusts',
])

interface WorkspaceAction {
  kind: 'action'
  id:
    | 'toggle-theme'
    | 'open-shortcuts'
    | 'reset-windows'
    | 'layout-sidebar'
    | 'layout-topbar'
    | 'layout-compact'
  label: string
  hint: string
  primary?: boolean
  keywords: readonly string[]
}

const QUICK_NAV: readonly QuickNavItem[] = [
  {
    kind: 'nav',
    id: 'sistema',
    label: 'Sistema',
    hint: 'Modelos, observabilidad y benchmark',
    to: '/sistema',
    primary: true,
    keywords: ['sistema', 'calidad', 'mlops', 'deriva', 'salud'],
  },
  {
    kind: 'nav',
    id: 'panel',
    label: 'Mi panel',
    hint: 'Vistas personalizables',
    to: '/panel',
    primary: true,
    keywords: ['panel', 'mi panel', 'dashboard', 'vistas', 'widgets'],
  },
  {
    kind: 'nav',
    id: 'sistema-diff-arena',
    label: 'Arena Diff: Campeón vs Candidato',
    hint: 'Comparar modelos y gates de promoción',
    to: '/sistema?tab=modelos&compare=auto',
    primary: true,
    keywords: ['arena', 'diff', 'comparar', 'campeon', 'candidato', 'challenger', 'promocion'],
  },
  {
    kind: 'nav',
    id: 'sistema-modelos',
    label: 'Modelos ML',
    hint: 'Campeones en producción y registro',
    to: '/sistema?tab=modelos',
    keywords: ['modelos', 'ml', 'campeones', 'registro', 'artefactos'],
  },
  {
    kind: 'nav',
    id: 'sistema-observabilidad',
    label: 'Observabilidad y pipeline',
    hint: 'Linaje, calibración, deriva y calidad',
    to: '/sistema?tab=observabilidad',
    keywords: ['observabilidad', 'pipeline', 'dag', 'calidad', 'deriva', 'calibracion', 'psi'],
  },
  {
    kind: 'nav',
    id: 'sistema-benchmark',
    label: 'Benchmark AEMET',
    hint: 'Comparativa verificada frente a AEMET',
    to: '/sistema?tab=benchmark',
    keywords: ['benchmark', 'aemet', 'comparativa', 'residual'],
  },
  {
    kind: 'nav',
    id: 'ajustes',
    label: 'Ajustes',
    hint: 'Unidades, densidad, tema y mapa base',
    to: '/ajustes',
    keywords: ['ajustes', 'configuracion', 'unidades', 'densidad', 'preferencias'],
  },
]

const MAP_LAYER_ACTIONS: readonly MapLayerAction[] = [
  {
    kind: 'layer',
    id: 'wind',
    label: 'Capa: Viento interpolado',
    hint: 'Filamentos de viento y desvío urbano',
    defaultVisible: true,
    defaultOpacity: 0.6,
    keywords: ['viento', 'wind', 'corrientes', 'filamentos', 'capa', 'mapa'],
  },
  {
    kind: 'layer',
    id: 'weather-fx',
    label: 'Capa: Clima en vivo',
    hint: 'Lluvia, niebla, tormenta y brillo solar',
    defaultVisible: false,
    defaultOpacity: 0.8,
    keywords: ['clima', 'weather', 'weather-fx', 'lluvia', 'niebla', 'tormenta', 'sol', 'capa'],
  },
  {
    kind: 'layer',
    id: 'clouds',
    label: 'Capa: Nubes volumétricas',
    hint: 'Nubes en deriva con el viento',
    defaultVisible: false,
    defaultOpacity: 0.7,
    keywords: ['nubes', 'clouds', 'nubosidad', 'cielo', 'capa'],
  },
  {
    kind: 'layer',
    id: 'buildings-3d',
    aliasId: 'buildings',
    label: 'Capa: Edificios 3D',
    hint: 'Edificios 3D desde zoom 13',
    defaultVisible: false,
    defaultOpacity: 0.65,
    keywords: ['3d', 'edificios', 'buildings', 'buildings-3d', 'arquitectura', 'capa'],
  },
  {
    kind: 'layer',
    id: 'ml-skill',
    exclusiveGroup: 'surface',
    label: 'Capa: Diagnóstico ML',
    hint: 'Residuo térmico (ΔT) e intervalo 80 %',
    defaultVisible: false,
    defaultOpacity: 0.65,
    keywords: ['ml', 'ml-skill', 'diagnostico', 'campo ml', 'residuo', 'skill', 'capa'],
  },
  {
    kind: 'layer',
    id: 'isobars',
    label: 'Capa: Isobaras (hPa)',
    hint: 'Curvas de presión y centros A/B',
    defaultVisible: false,
    defaultOpacity: 0.78,
    keywords: ['isobaras', 'isobars', 'presion', 'hpa', 'borrasca', 'anticiclon', 'capa'],
  },
  {
    kind: 'layer',
    id: 'thermal',
    exclusiveGroup: 'surface',
    label: 'Capa: Campo térmico',
    hint: 'Superficie de temperatura e isotermas',
    defaultVisible: false,
    defaultOpacity: 0.38,
    keywords: ['termico', 'thermal', 'temperatura', 'isotermas', 'calor', 'capa'],
  },
  {
    kind: 'layer',
    id: 'radar',
    label: 'Capa: Radar precipitaciones',
    hint: 'Precipitación RainViewer',
    defaultVisible: false,
    defaultOpacity: 0.7,
    keywords: ['radar', 'precipitaciones', 'precipitacion', 'lluvia', 'rainviewer', 'capa'],
  },
  {
    kind: 'layer',
    id: 'spain-live',
    label: 'Capa: Red España (120 ciudades)',
    hint: '120 ciudades en vivo (provincias e islas)',
    defaultVisible: true,
    defaultOpacity: 0.92,
    keywords: ['espana', 'red espana', '120', 'ciudades', 'spain-live', 'provincias', 'capa'],
  },
]

const WORKSPACE_ACTIONS: readonly WorkspaceAction[] = [
  {
    kind: 'action',
    id: 'toggle-theme',
    label: 'Alternar tema',
    hint: 'Cambiar entre modo claro y oscuro',
    primary: true,
    keywords: ['tema', 'oscuro', 'claro', 'dark', 'light', 'apariencia'],
  },
  {
    kind: 'action',
    id: 'open-shortcuts',
    label: 'Atajos de teclado (?)',
    hint: 'Abrir guía rápida de atajos',
    primary: true,
    keywords: ['atajos', 'teclado', 'shortcuts', 'ayuda', '?'],
  },
  {
    kind: 'action',
    id: 'reset-windows',
    label: 'Restaurar ventanas flotantes',
    hint: 'Devolver paneles y diálogos a su origen',
    primary: true,
    keywords: ['restaurar', 'ventanas', 'flotantes', 'reset', 'posicion', 'orden'],
  },
  {
    kind: 'action',
    id: 'layout-sidebar',
    label: 'Distribución: Barra lateral',
    hint: 'Menú fijo a la izquierda con etiquetas',
    keywords: ['distribucion', 'layout', 'barra lateral', 'sidebar', 'menu'],
  },
  {
    kind: 'action',
    id: 'layout-topbar',
    label: 'Distribución: Barra superior',
    hint: 'Navegación horizontal arriba y ancho completo',
    keywords: ['distribucion', 'layout', 'barra superior', 'topbar', 'arriba'],
  },
  {
    kind: 'action',
    id: 'layout-compact',
    label: 'Distribución: Barra compacta',
    hint: 'Raíl estrecho de iconos a la izquierda',
    keywords: ['distribucion', 'layout', 'barra compacta', 'compacta', 'iconos'],
  },
]

type CommandItem =
  | { kind: 'station'; city: City }
  | QuickNavItem
  | MapLayerAction
  | WorkspaceAction

interface StoredLayerEntry {
  id: string
  visible: boolean
  opacity: number
}

function normalizeTerm(value: string): string {
  return value
    .trim()
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
}

function readStoredLayerList(): StoredLayerEntry[] {
  try {
    const raw = localStorage.getItem(LAYER_STORAGE_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return []
    const record = parsed as Record<string, unknown>
    if (record.version !== LAYER_STORAGE_VERSION || !Array.isArray(record.layers)) return []
    return record.layers.flatMap((entry) => {
      if (!entry || typeof entry !== 'object') return []
      const item = entry as Record<string, unknown>
      if (typeof item.id !== 'string' || typeof item.visible !== 'boolean') return []
      const opacity =
        typeof item.opacity === 'number' && Number.isFinite(item.opacity)
          ? Math.min(1, Math.max(0, item.opacity))
          : 0.7
      return [{ id: item.id, visible: item.visible, opacity }]
    })
  } catch {
    return []
  }
}

function readLayerVisibilityMap(): Record<string, boolean> {
  const stored = readStoredLayerList()
  const byId = new Map(stored.map((entry) => [entry.id, entry.visible]))
  const map: Record<string, boolean> = {}
  for (const action of MAP_LAYER_ACTIONS) {
    if (byId.has(action.id)) map[action.id] = byId.get(action.id)!
    else if (action.aliasId && byId.has(action.aliasId)) map[action.id] = byId.get(action.aliasId)!
    else map[action.id] = action.defaultVisible
  }
  return map
}

function togglePersistedMapLayer(action: MapLayerAction): boolean {
  const stored = readStoredLayerList()
  const exactIndex = stored.findIndex((entry) => entry.id === action.id)
  const aliasIndex =
    exactIndex < 0 && action.aliasId
      ? stored.findIndex((entry) => entry.id === action.aliasId)
      : -1
  const matchIndex = exactIndex >= 0 ? exactIndex : aliasIndex

  const nextVisible =
    matchIndex >= 0 ? !stored[matchIndex].visible : !action.defaultVisible
  const enforceSurfaceExclusive = nextVisible && action.exclusiveGroup === 'surface'

  const baseUpdated: StoredLayerEntry[] = stored.map((entry, idx) => {
    if (idx === matchIndex) return { ...entry, visible: nextVisible }
    if (
      enforceSurfaceExclusive &&
      entry.visible &&
      SURFACE_EXCLUSIVE_IDS.has(entry.id) &&
      entry.id !== action.id &&
      entry.id !== action.aliasId
    ) {
      return { ...entry, visible: false }
    }
    return entry
  })

  const updated: StoredLayerEntry[] =
    matchIndex >= 0
      ? baseUpdated
      : [
          ...baseUpdated,
          { id: action.id, visible: nextVisible, opacity: action.defaultOpacity },
        ]

  try {
    localStorage.setItem(
      LAYER_STORAGE_KEY,
      JSON.stringify({ version: LAYER_STORAGE_VERSION, layers: updated }),
    )
  } catch {
    /* Private browsing / quota exceeded: still broadcast live event. */
  }

  const detail = { id: action.id, aliasId: action.aliasId, visible: nextVisible }
  window.dispatchEvent(new CustomEvent(MAP_LAYER_TOGGLE_EVENT, { detail }))
  return nextVisible
}

function mapsEqual(left: Map<string, number>, right: Map<string, number>): boolean {
  if (left.size !== right.size) return false
  for (const [key, value] of left) {
    if (right.get(key) !== value) return false
  }
  return true
}

function matchScore(
  entry: { label: string; hint: string; keywords: readonly string[] },
  term: string,
): number {
  const label = normalizeTerm(entry.label)
  if (label === term || label.startsWith(term)) return 4
  if (label.includes(term)) return 3
  if (entry.keywords.some((keyword) => normalizeTerm(keyword) === term)) return 2
  if (entry.keywords.some((keyword) => normalizeTerm(keyword).includes(term))) return 1
  if (normalizeTerm(entry.hint).includes(term)) return 0
  return -1
}

function rankEntries<T extends { label: string; hint: string; keywords: readonly string[] }>(
  entries: readonly T[],
  term: string,
): T[] {
  return entries
    .map((entry, index) => ({ entry, index, score: matchScore(entry, term) }))
    .filter((item) => item.score >= 0)
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((item) => item.entry)
}

function readCachedTemperatures(client: QueryClient | undefined): Map<string, number> {
  const temps = new Map<string, number>()
  if (!client) return temps

  const currentEnvelope = client.getQueryData<{ data?: StationsResponse } | StationsResponse>(
    STATIONS_KEY,
  )
  const stationList =
    currentEnvelope && 'data' in currentEnvelope
      ? currentEnvelope.data?.stations
      : currentEnvelope && 'stations' in currentEnvelope
        ? currentEnvelope.stations
        : undefined
  if (Array.isArray(stationList)) {
    for (const station of stationList) {
      if (isNum(station.temperature)) temps.set(station.city, station.temperature)
    }
  }

  const mapData = client.getQueryData<StationCollection>(MAP_STATIONS_KEY)
  if (Array.isArray(mapData?.features)) {
    for (const feature of mapData.features) {
      const { city, temperature } = feature.properties
      if (!temps.has(city) && isNum(temperature)) temps.set(city, temperature)
    }
  }

  return temps
}

export interface StationSearchProps {
  /** True when mounted in the narrow desktop `Barra compacta` (`w-16`) icon rail. */
  compact?: boolean
}

/**
 * Global Command Palette (`Cmd/Ctrl+K` or `/`): instant station jump with
 * live cached temperatures, direct MLOps & route jumps, live map layer toggles
 * (`meteoml.layers.v1` + `meteoml:layer-toggle`), theme switch, `?` shortcuts,
 * and floating window reset — zero extra network calls, zero `@/features` coupling.
 */
export function StationSearch({ compact }: StationSearchProps = {}) {
  const navigate = useNavigate()
  const location = useLocation()
  const { data: cities, isLoading } = useCities()
  const prefs = useOptionalPreferences()
  const spatial = useOptionalSpatialWorkspace()
  const units = prefs?.units ?? 'metric'
  const isCompactRail = compact ?? prefs?.navLayout === 'compact'
  const coarse = useCoarsePointer()
  const queryClient = useContext(QueryClientContext)

  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const openRef = useRef(open)
  openRef.current = open
  const [openedViaShortcut, setOpenedViaShortcut] = useState(false)
  const [highlight, setHighlight] = useState(0)
  const [cachedTemps, setCachedTemps] = useState<Map<string, number>>(() =>
    readCachedTemperatures(queryClient),
  )
  const [layerVisibility, setLayerVisibility] = useState<Record<string, boolean>>(() =>
    readLayerVisibilityMap(),
  )
  const containerRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  /* Escape closes the list and focuses the field; that focus must not be read
     as "the user just arrived here" and reopen what Escape just closed. */
  const skipFocusOpen = useRef(false)
  /* Track synchronous focus triggered by `/` or `Ctrl/Cmd+K` so the dropdown
     renders instantaneously without entrance transform lag. */
  const shortcutOpeningRef = useRef(false)

  useEffect(() => {
    if (!queryClient) return
    let active = true
    let queued = false
    setCachedTemps((current) => {
      const next = readCachedTemperatures(queryClient)
      return mapsEqual(current, next) ? current : next
    })
    const unsubscribe = queryClient.getQueryCache().subscribe((event) => {
      /* Ignore synchronous 'added'/'observerAdded' events fired while another
         route component renders, and defer state updates to a microtask. */
      if (event?.type !== 'updated') return
      const key = event.query?.queryKey
      if (!Array.isArray(key) || key[0] !== 'stations') return
      if (queued) return
      queued = true
      queueMicrotask(() => {
        queued = false
        if (!active) return
        setCachedTemps((current) => {
          const next = readCachedTemperatures(queryClient)
          return mapsEqual(current, next) ? current : next
        })
      })
    })
    return () => {
      active = false
      unsubscribe()
    }
  }, [queryClient])

  /* Keep ON/OFF badges synced if layers are toggled from the map dock or another action. */
  useEffect(() => {
    const refresh = () => setLayerVisibility(readLayerVisibilityMap())
    window.addEventListener(MAP_LAYER_TOGGLE_EVENT, refresh)
    window.addEventListener(MAP_LAYERS_SYNC_EVENT, refresh)
    window.addEventListener('storage', refresh)
    return () => {
      window.removeEventListener(MAP_LAYER_TOGGLE_EVENT, refresh)
      window.removeEventListener(MAP_LAYERS_SYNC_EVENT, refresh)
      window.removeEventListener('storage', refresh)
    }
  }, [])

  const { stationResults, navResults, layerResults, actionResults, items } = useMemo(() => {
    const term = normalizeTerm(query)
    const list = cities ?? []
    const stations = !term
      ? list.slice(0, 8)
      : list.filter((city) => normalizeTerm(city.name).includes(term)).slice(0, 8)

    const nav = !term ? QUICK_NAV.filter((entry) => entry.primary) : rankEntries(QUICK_NAV, term)

    const layers = !term ? [] : rankEntries(MAP_LAYER_ACTIONS, term)

    const actions = !term
      ? WORKSPACE_ACTIONS.filter((entry) => entry.primary)
      : rankEntries(WORKSPACE_ACTIONS, term)

    const combined: CommandItem[] = [
      ...stations.map((city): CommandItem => ({ kind: 'station', city })),
      ...nav,
      ...layers,
      ...actions,
    ]
    return {
      stationResults: stations,
      navResults: nav,
      layerResults: layers,
      actionResults: actions,
      items: combined,
    }
  }, [cities, query])

  const activeIndex = items.length > 0 ? Math.min(highlight, items.length - 1) : 0

  useEffect(() => setHighlight(0), [query])

  const nonStationCount = navResults.length + layerResults.length + actionResults.length
  const countLabel =
    stationResults.length > 0
      ? stationResults.length === 1
        ? '1 estación'
        : `${stationResults.length} estaciones`
      : nonStationCount > 0
        ? nonStationCount === 1
          ? '1 comando'
          : `${nonStationCount} comandos`
        : 'Sin coincidencias'

  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) {
        setOpen(false)
        setOpenedViaShortcut(false)
      }
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [])

  const closePalette = useCallback(() => {
    skipFocusOpen.current = false
    setOpen(false)
    setOpenedViaShortcut(false)
    inputRef.current?.blur()
    if (
      document.activeElement instanceof HTMLElement &&
      containerRef.current?.contains(document.activeElement)
    ) {
      document.activeElement.blur()
    }
  }, [])

  useEffect(() => {
    const focusFromShortcut = (selectAll: boolean) => {
      shortcutOpeningRef.current = true
      skipFocusOpen.current = false
      setLayerVisibility(readLayerVisibilityMap())
      setOpenedViaShortcut(true)
      setOpen(true)
      inputRef.current?.focus()
      if (selectAll) inputRef.current?.select()
      shortcutOpeningRef.current = false
    }

    const onKeyDown = (event: KeyboardEvent) => {
      /* ⌘K / Ctrl-K is a global command for this palette: it wins over the
       * browser's own binding, opens/focuses from anywhere, and toggles closed
       * when pressed again while already open and focused inside the palette. */
      if ((event.metaKey || event.ctrlKey) && !event.altKey && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        const isInside = Boolean(
          document.activeElement && containerRef.current?.contains(document.activeElement),
        )
        if (openRef.current && isInside) {
          closePalette()
        } else {
          focusFromShortcut(true)
        }
        return
      }
      /* Escape fallback if the palette is still open after focus tabbed out. */
      if (event.key === 'Escape' && openRef.current && !event.defaultPrevented) {
        event.preventDefault()
        closePalette()
        return
      }
      /* `/` shortcut: allow `shiftKey` because Spanish/European QWERTY layouts
       * produce `/` via `Shift+7`, while ignoring Ctrl/Meta/Alt and editable fields. */
      if (
        event.key !== '/' ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.isComposing ||
        event.defaultPrevented
      ) {
        return
      }
      const target = event.target as HTMLElement | null
      if (
        !target ||
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable ||
        Boolean(target.closest?.('[contenteditable="true"]'))
      ) {
        return
      }
      event.preventDefault()
      focusFromShortcut(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [closePalette])

  const chooseItem = useCallback(
    (item: CommandItem) => {
      setQuery('')
      setOpen(false)
      setOpenedViaShortcut(false)
      inputRef.current?.blur()
      if (
        document.activeElement instanceof HTMLElement &&
        containerRef.current?.contains(document.activeElement)
      ) {
        document.activeElement.blur()
      }

      if (item.kind === 'station') {
        /* Only `city` changes: the current surface's params (hours, range…) survive. */
        const params = new URLSearchParams(location.search)
        params.set('city', item.city.name)
        navigate({ pathname: '/estaciones', search: params.toString() })
        return
      }

      if (item.kind === 'nav') {
        navigate(item.to)
        return
      }

      if (item.kind === 'layer') {
        const nextVisible = togglePersistedMapLayer(item)
        setLayerVisibility((current) => {
          const next = { ...current, [item.id]: nextVisible }
          if (nextVisible && item.exclusiveGroup === 'surface') {
            for (const candidate of MAP_LAYER_ACTIONS) {
              if (candidate.id !== item.id && candidate.exclusiveGroup === 'surface') {
                next[candidate.id] = false
              }
            }
          }
          return next
        })
        return
      }

      if (item.id === 'toggle-theme') {
        prefs?.setTheme(prefs.isDark ? 'light' : 'dark')
      } else if (item.id === 'open-shortcuts') {
        dispatchShortcutsToggle()
      } else if (item.id === 'reset-windows') {
        if (spatial) spatial.resetAllWindows()
        else dispatchSpatialReset()
      } else if (item.id === 'layout-sidebar') {
        prefs?.setNavLayout('sidebar')
      } else if (item.id === 'layout-topbar') {
        prefs?.setNavLayout('topbar')
      } else if (item.id === 'layout-compact') {
        prefs?.setNavLayout('compact')
      }
    },
    [location.search, navigate, prefs, spatial],
  )

  /* Escape is handled on the container, so it also works from an option that
     has focus: the list closes and the input blurs so single-key shortcuts
     like `?` work immediately afterward. When already closed and unfocused,
     let Escape bubble to underlying windows/popups. */
  const onContainerKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Escape') return
    if (!open) {
      if (document.activeElement === inputRef.current) {
        event.preventDefault()
        event.stopPropagation()
        inputRef.current?.blur()
      }
      return
    }
    event.preventDefault()
    event.stopPropagation()
    closePalette()
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (!items.length) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setHighlight((index) => (index + 1) % items.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setHighlight((index) => (index - 1 + items.length) % items.length)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      chooseItem(items[activeIndex])
    }
  }

  const trimmedQuery = query.trim()
  const showListbox = open && (items.length > 0 || trimmedQuery.length > 0)
  const showShortcutHint = !query && !coarse

  const navOffset = stationResults.length
  const layerOffset = navOffset + navResults.length
  const actionOffset = layerOffset + layerResults.length

  return (
    <div
      ref={containerRef}
      data-command-palette-open={showListbox ? 'true' : undefined}
      className="group/search relative w-full max-w-full md:max-w-xs lg:max-w-none"
      onKeyDown={onContainerKeyDown}
    >
      <Search
        aria-hidden="true"
        className={cn(
          'pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-fg-3',
          isCompactRail &&
            'lg:left-1/2 lg:-translate-x-1/2 lg:group-focus-within/search:left-2.5 lg:group-focus-within/search:translate-x-0',
        )}
      />
      <input
        ref={inputRef}
        type="text"
        role="combobox"
        autoComplete="off"
        spellCheck={false}
        enterKeyHint="search"
        aria-expanded={showListbox}
        aria-controls="station-search-results"
        aria-activedescendant={
          showListbox && items.length > 0 ? `station-search-option-${activeIndex}` : undefined
        }
        aria-label="Buscar estación"
        title={`Buscar estación, capa o comando · atajos: / o ${SHORTCUT_HINT}`}
        placeholder={isLoading ? 'Cargando…' : 'Buscar o ir a…'}
        value={query}
        onChange={(event) => {
          setQuery(event.target.value)
          setOpen(true)
        }}
        onFocus={() => {
          if (skipFocusOpen.current) {
            skipFocusOpen.current = false
            return
          }
          if (!shortcutOpeningRef.current) {
            setOpenedViaShortcut(false)
          }
          setLayerVisibility(readLayerVisibilityMap())
          setOpen(true)
        }}
        onClick={() => {
          skipFocusOpen.current = false
          setOpenedViaShortcut(false)
          setLayerVisibility(readLayerVisibilityMap())
          setOpen(true)
        }}
        onKeyDown={onKeyDown}
        className={cn(
          'h-11 w-full rounded-control border border-line bg-panel pl-8 text-label text-fg focus:border-accent focus:bg-panel-2 focus:outline-none md:h-8 pointer-coarse:h-11',
          showShortcutHint ? 'pr-14' : 'pr-11',
          isCompactRail &&
            'lg:px-2 lg:placeholder:text-transparent lg:group-focus-within/search:pl-8 lg:group-focus-within/search:pr-11 lg:group-focus-within/search:placeholder:text-fg-3 lg:group-focus-within/search:shadow-window',
          'placeholder:text-fg-3',
        )}
      />
      {showShortcutHint ? (
        <span
          aria-hidden="true"
          className={cn(
            'pointer-events-none absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center text-caption font-medium whitespace-nowrap text-fg-3 pointer-coarse:hidden',
            isCompactRail && 'lg:hidden',
          )}
        >
          <kbd className="rounded-chip border border-line bg-panel-2 px-1 py-0.5 font-mono leading-none">
            {SHORTCUT_HINT}
          </kbd>
        </span>
      ) : null}
      <p role="status" aria-live="polite" className="sr-only">
        {open ? countLabel : ''}
      </p>
      {query ? (
        <button
          type="button"
          aria-label="Limpiar búsqueda"
          onClick={() => {
            setQuery('')
            inputRef.current?.focus()
          }}
          className="absolute right-0 top-1/2 inline-flex h-11 w-11 -translate-y-1/2 items-center justify-center text-fg-3 hover:text-fg md:h-8 md:w-8 pointer-coarse:h-11 pointer-coarse:w-11"
        >
          <X aria-hidden="true" className="h-3.5 w-3.5" />
        </button>
      ) : null}

      {showListbox ? (
        <ul
          id="station-search-results"
          role="listbox"
          data-instant={openedViaShortcut ? 'true' : undefined}
          className={cn(
            !openedViaShortcut && 'popover-surface motion-flat',
            'absolute left-0 right-0 top-full z-50 mt-1 max-h-80 origin-top overflow-y-auto overscroll-contain rounded-panel border border-line-strong bg-panel py-1 shadow-window lg:min-w-64',
          )}
        >
          {items.length === 0 ? (
            <li role="presentation" className="px-3 py-3 text-center text-label text-fg-3">
              Sin coincidencias para «{trimmedQuery}»
            </li>
          ) : (
            <>
              {stationResults.length > 0 ? (
                <li
                  role="presentation"
                  className="px-3 pb-1 pt-1.5 text-caption font-semibold text-fg-3"
                >
                  Estaciones
                </li>
              ) : null}
              {stationResults.map((city, index) => {
                const temp = cachedTemps.get(city.name)
                return (
                  <li
                    key={city.name}
                    id={`station-search-option-${index}`}
                    role="option"
                    aria-selected={index === activeIndex}
                  >
                    <button
                      type="button"
                      onPointerEnter={() => setHighlight(index)}
                      onClick={() => chooseItem({ kind: 'station', city })}
                      /* Instant highlight swap: arrow keys must not animate. */
                      className={cn(
                        'flex min-h-11 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-label md:min-h-8 pointer-coarse:min-h-11',
                        index === activeIndex ? 'bg-panel-2 text-fg' : 'text-fg-2',
                      )}
                    >
                      <span className="truncate">{city.name}</span>
                      {temp !== undefined ? (
                        <span className="nums shrink-0 text-caption font-medium text-fg-3">
                          {formatTemperature(temp, units)}
                        </span>
                      ) : null}
                    </button>
                  </li>
                )
              })}

              {navResults.length > 0 ? (
                <li
                  role="presentation"
                  className={cn(
                    'px-3 pb-1 pt-1.5 text-caption font-semibold text-fg-3',
                    stationResults.length > 0 && 'mt-1 border-t border-line',
                  )}
                >
                  Accesos rápidos
                </li>
              ) : null}
              {navResults.map((entry, offset) => {
                const index = navOffset + offset
                return (
                  <li
                    key={entry.id}
                    id={`station-search-option-${index}`}
                    role="option"
                    aria-selected={index === activeIndex}
                  >
                    <button
                      type="button"
                      onPointerEnter={() => setHighlight(index)}
                      onClick={() => chooseItem(entry)}
                      className={cn(
                        'flex min-h-11 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-label md:min-h-8 pointer-coarse:min-h-11',
                        index === activeIndex ? 'bg-panel-2 text-fg' : 'text-fg-2',
                      )}
                    >
                      <span className="min-w-0">
                        <span className="block truncate">{entry.label}</span>
                        <span className="block truncate text-caption text-fg-3">{entry.hint}</span>
                      </span>
                      <ArrowUpRight aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
                    </button>
                  </li>
                )
              })}

              {layerResults.length > 0 ? (
                <li
                  role="presentation"
                  className={cn(
                    'px-3 pb-1 pt-1.5 text-caption font-semibold text-fg-3',
                    (stationResults.length > 0 || navResults.length > 0) &&
                      'mt-1 border-t border-line',
                  )}
                >
                  Capas del mapa
                </li>
              ) : null}
              {layerResults.map((entry, offset) => {
                const index = layerOffset + offset
                const active = layerVisibility[entry.id] === true
                return (
                  <li
                    key={entry.id}
                    id={`station-search-option-${index}`}
                    role="option"
                    aria-selected={index === activeIndex}
                  >
                    <button
                      type="button"
                      onPointerEnter={() => setHighlight(index)}
                      onClick={() => chooseItem(entry)}
                      className={cn(
                        'flex min-h-11 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-label md:min-h-8 pointer-coarse:min-h-11',
                        index === activeIndex ? 'bg-panel-2 text-fg' : 'text-fg-2',
                      )}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <Layers aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
                        <span className="min-w-0">
                          <span className="block truncate">{entry.label}</span>
                          <span className="block truncate text-caption text-fg-3">{entry.hint}</span>
                        </span>
                      </span>
                      <span
                        className={cn(
                          'shrink-0 rounded-chip border px-1.5 py-0.5 font-mono text-caption leading-none',
                          active
                            ? 'border-accent/40 bg-accent-soft text-accent'
                            : 'border-line text-fg-3',
                        )}
                      >
                        {active ? 'ON' : 'OFF'}
                      </span>
                    </button>
                  </li>
                )
              })}

              {actionResults.length > 0 ? (
                <li
                  role="presentation"
                  className={cn(
                    'px-3 pb-1 pt-1.5 text-caption font-semibold text-fg-3',
                    (stationResults.length > 0 ||
                      navResults.length > 0 ||
                      layerResults.length > 0) &&
                      'mt-1 border-t border-line',
                  )}
                >
                  Espacio de trabajo
                </li>
              ) : null}
              {actionResults.map((entry, offset) => {
                const index = actionOffset + offset
                const dynamicHint =
                  entry.id === 'toggle-theme' && prefs
                    ? prefs.isDark
                      ? 'Cambiar a tema claro'
                      : 'Cambiar a tema oscuro'
                    : entry.hint
                const Icon =
                  entry.id === 'toggle-theme'
                    ? prefs?.isDark
                      ? Sun
                      : Moon
                    : entry.id === 'open-shortcuts'
                      ? Keyboard
                      : entry.id === 'layout-sidebar'
                        ? PanelLeft
                        : entry.id === 'layout-topbar'
                          ? PanelTop
                          : entry.id === 'layout-compact'
                            ? PanelLeftClose
                            : RotateCcw
                return (
                  <li
                    key={entry.id}
                    id={`station-search-option-${index}`}
                    role="option"
                    aria-selected={index === activeIndex}
                  >
                    <button
                      type="button"
                      onPointerEnter={() => setHighlight(index)}
                      onClick={() => chooseItem(entry)}
                      className={cn(
                        'flex min-h-11 w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-label md:min-h-8 pointer-coarse:min-h-11',
                        index === activeIndex ? 'bg-panel-2 text-fg' : 'text-fg-2',
                      )}
                    >
                      <span className="min-w-0">
                        <span className="block truncate">{entry.label}</span>
                        <span className="block truncate text-caption text-fg-3">{dynamicHint}</span>
                      </span>
                      <Icon aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
                    </button>
                  </li>
                )
              })}
            </>
          )}
        </ul>
      ) : null}
    </div>
  )
}
