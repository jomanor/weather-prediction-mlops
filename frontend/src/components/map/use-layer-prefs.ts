import { useCallback, useEffect, useRef, useState } from 'react'

import { MAP_LAYERS_SYNC_EVENT, MAP_LAYER_TOGGLE_EVENT } from '@/lib/spatial'

import {
  LAYER_CATALOG,
  LAYER_STORAGE_KEY,
  applyExclusiveVisibility,
  defaultLayerPrefs,
  layerById,
  moveLayerPref,
  moveVisibleLayerPref,
  parseStoredLayers,
  reorderLayerPref,
  resolveLayerId,
  serializeLayers,
  type LayerPref,
  type MapLayerSpec,
} from './layer-catalog'

const LEGACY_MAP_KEY = 'meteoml.map'

function readLegacyVisibility(): Record<string, boolean> | null {
  try {
    const raw = localStorage.getItem(LEGACY_MAP_KEY)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return null
    const record = parsed as Record<string, unknown>
    return { hillshade: record.hillshade === true, radar: record.radar === true }
  } catch {
    return null
  }
}

function enforceExclusiveGroups(
  prefs: readonly LayerPref[],
  catalog: readonly MapLayerSpec[],
): LayerPref[] {
  const seenGroups = new Set<string>()
  let changed = false
  const next = prefs.map((pref) => {
    if (!pref.visible) return pref
    const group = layerById(pref.id, catalog)?.exclusiveGroup
    if (!group) return pref
    if (seenGroups.has(group)) {
      changed = true
      return { ...pref, visible: false }
    }
    seenGroups.add(group)
    return pref
  })
  return changed ? next : [...prefs]
}

function readPrefs(catalog: readonly MapLayerSpec[]): LayerPref[] {
  let raw: string | null = null
  try {
    raw = localStorage.getItem(LAYER_STORAGE_KEY)
  } catch {
    raw = null
  }
  const stored = parseStoredLayers(raw, catalog)
  if (stored) return enforceExclusiveGroups(stored, catalog)

  const defaults = defaultLayerPrefs(catalog)
  const legacy = readLegacyVisibility()
  if (!legacy) return defaults
  return enforceExclusiveGroups(
    defaults.map((pref) => (pref.id in legacy ? { ...pref, visible: legacy[pref.id] } : pref)),
    catalog,
  )
}

function writePrefs(prefs: readonly LayerPref[]): void {
  try {
    localStorage.setItem(LAYER_STORAGE_KEY, serializeLayers(prefs))
  } catch {
    /* Private mode/storage full: the map keeps working with in-memory state. */
  }
}

interface LayerToggleEventDetail {
  id?: string
  layerId?: string
  aliasId?: string
  visible?: boolean
}

function extractTogglePayload(
  detail: unknown,
  catalog: readonly MapLayerSpec[],
): { id: string; visible?: boolean } | null {
  if (typeof detail === 'string' && detail.length > 0) {
    return { id: detail }
  }
  if (!detail || typeof detail !== 'object') return null
  const record = detail as LayerToggleEventDetail
  const primaryId = typeof record.id === 'string' ? record.id : record.layerId
  const aliasId = typeof record.aliasId === 'string' ? record.aliasId : undefined
  const rawId =
    primaryId && layerById(primaryId, catalog)
      ? primaryId
      : aliasId && layerById(aliasId, catalog)
        ? aliasId
        : primaryId
  if (!rawId) return null
  return {
    id: rawId,
    visible: typeof record.visible === 'boolean' ? record.visible : undefined,
  }
}

/**
 * Visibility, opacity and z-order for the 16-layer catalogue, persisted under
 * `meteoml.layers.v1`. Enforces single-select `exclusiveGroup: 'surface'` and
 * synchronises live with global `Cmd+K` Command Palette `meteoml:layer-toggle`
 * and `meteoml:layers-sync` events.
 */
const OPACITY_PERSIST_DEBOUNCE_MS = 200

function readInitialPrefs(catalog: readonly MapLayerSpec[]): {
  layers: LayerPref[]
  needsPersist: boolean
} {
  let raw: string | null = null
  try {
    raw = localStorage.getItem(LAYER_STORAGE_KEY)
  } catch {
    raw = null
  }
  const stored = parseStoredLayers(raw, catalog)
  if (stored) {
    const normalized = enforceExclusiveGroups(stored, catalog)
    return { layers: normalized, needsPersist: normalized !== stored }
  }

  const defaults = defaultLayerPrefs(catalog)
  const legacy = readLegacyVisibility()
  if (!legacy) {
    /* Repair corrupt blob if one existed, otherwise defer write until first mutation. */
    return { layers: defaults, needsPersist: raw !== null }
  }
  return {
    layers: enforceExclusiveGroups(
      defaults.map((pref) => (pref.id in legacy ? { ...pref, visible: legacy[pref.id] } : pref)),
      catalog,
    ),
    needsPersist: true,
  }
}

export function useLayerPrefs(catalog: readonly MapLayerSpec[] = LAYER_CATALOG) {
  const initialRef = useRef<{ layers: LayerPref[]; needsPersist: boolean } | null>(null)
  if (!initialRef.current) {
    initialRef.current = readInitialPrefs(catalog)
  }
  const [layers, setLayers] = useState<LayerPref[]>(initialRef.current.layers)
  const layersRef = useRef<LayerPref[]>(layers)
  layersRef.current = layers
  const persistTimerRef = useRef<number | null>(null)
  const pendingPersistRef = useRef(false)

  /* Persist once on mount ONLY when migrating legacy prefs or repairing a corrupt blob. */
  useEffect(() => {
    if (initialRef.current?.needsPersist) {
      initialRef.current.needsPersist = false
      writePrefs(layersRef.current)
    }
    return () => {
      if (persistTimerRef.current !== null) {
        window.clearTimeout(persistTimerRef.current)
        persistTimerRef.current = null
      }
      if (pendingPersistRef.current) {
        pendingPersistRef.current = false
        writePrefs(layersRef.current)
      }
    }
  }, [])

  const cancelPendingPersist = useCallback(() => {
    if (persistTimerRef.current !== null) {
      window.clearTimeout(persistTimerRef.current)
      persistTimerRef.current = null
    }
    pendingPersistRef.current = false
  }, [])

  const commitLayers = useCallback(
    (transform: (previous: LayerPref[]) => LayerPref[], debounce = false) => {
      const next = transform(layersRef.current)
      layersRef.current = next
      if (debounce && typeof window !== 'undefined') {
        if (persistTimerRef.current !== null) {
          window.clearTimeout(persistTimerRef.current)
        }
        pendingPersistRef.current = true
        persistTimerRef.current = window.setTimeout(() => {
          persistTimerRef.current = null
          pendingPersistRef.current = false
          writePrefs(layersRef.current)
        }, OPACITY_PERSIST_DEBOUNCE_MS)
      } else {
        cancelPendingPersist()
        writePrefs(next)
      }
      setLayers(next)
    },
    [cancelPendingPersist],
  )

  const setVisible = useCallback(
    (id: string, visible: boolean) => {
      commitLayers((previous) => applyExclusiveVisibility(previous, id, visible, catalog))
    },
    [catalog, commitLayers],
  )

  const toggleLayer = useCallback(
    (rawId: string, forcedVisible?: boolean) => {
      const id = resolveLayerId(rawId)
      commitLayers((previous) => {
        const current = previous.find((pref) => pref.id === id)
        if (!current) return previous
        const nextVisible = forcedVisible ?? !current.visible
        return applyExclusiveVisibility(previous, id, nextVisible, catalog)
      })
    },
    [catalog, commitLayers],
  )

  const setOpacity = useCallback(
    (id: string, opacity: number) => {
      const canonical = resolveLayerId(id)
      const clamped = Math.min(1, Math.max(0, opacity))
      commitLayers(
        (previous) =>
          previous.map((pref) => (pref.id === canonical ? { ...pref, opacity: clamped } : pref)),
        true,
      )
    },
    [commitLayers],
  )

  const move = useCallback(
    (id: string, direction: 'up' | 'down') => {
      commitLayers((previous) => moveLayerPref(previous, resolveLayerId(id), direction))
    },
    [commitLayers],
  )

  const moveVisible = useCallback(
    (id: string, direction: 'up' | 'down') => {
      commitLayers((previous) => moveVisibleLayerPref(previous, resolveLayerId(id), direction))
    },
    [commitLayers],
  )

  const reorder = useCallback(
    (id: string, beforeId: string | null) => {
      commitLayers((previous) =>
        reorderLayerPref(previous, resolveLayerId(id), beforeId ? resolveLayerId(beforeId) : null),
      )
    },
    [commitLayers],
  )

  /* Live Command Palette (`Cmd+K`) toggle & cross-surface localStorage sync. */
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onToggle = (event: Event) => {
      const payload = extractTogglePayload((event as CustomEvent).detail, catalog)
      if (!payload) return
      toggleLayer(payload.id, payload.visible)
    }
    const onSync = (event: Event) => {
      const raw = (() => {
        try {
          return localStorage.getItem(LAYER_STORAGE_KEY)
        } catch {
          return null
        }
      })()
      const parsed = parseStoredLayers(raw, catalog) ?? readPrefs(catalog)
      const payload = extractTogglePayload((event as CustomEvent).detail, catalog)
      const withExclusive =
        payload && payload.visible !== undefined
          ? applyExclusiveVisibility(parsed, payload.id, payload.visible, catalog)
          : parsed
      const normalized = enforceExclusiveGroups(withExclusive, catalog)
      layersRef.current = normalized
      writePrefs(normalized)
      setLayers(normalized)
    }
    window.addEventListener(MAP_LAYER_TOGGLE_EVENT, onToggle)
    window.addEventListener(MAP_LAYERS_SYNC_EVENT, onSync)
    return () => {
      window.removeEventListener(MAP_LAYER_TOGGLE_EVENT, onToggle)
      window.removeEventListener(MAP_LAYERS_SYNC_EVENT, onSync)
    }
  }, [catalog, toggleLayer])

  return { layers, setVisible, toggleLayer, setOpacity, move, moveVisible, reorder }
}
