import { useCallback, useEffect, useState } from 'react'

import {
  LAYER_CATALOG,
  LAYER_STORAGE_KEY,
  defaultLayerPrefs,
  moveLayerPref,
  parseStoredLayers,
  reorderLayerPref,
  serializeLayers,
  type LayerPref,
  type MapLayerSpec,
} from './layer-catalog'

/** The v0 map prefs; read once so an existing user keeps what they had. */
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

function readPrefs(catalog: readonly MapLayerSpec[]): LayerPref[] {
  let raw: string | null = null
  try {
    raw = localStorage.getItem(LAYER_STORAGE_KEY)
  } catch {
    raw = null
  }
  const stored = parseStoredLayers(raw, catalog)
  if (stored) return stored

  const defaults = defaultLayerPrefs(catalog)
  const legacy = readLegacyVisibility()
  if (!legacy) return defaults
  return defaults.map((pref) =>
    pref.id in legacy ? { ...pref, visible: legacy[pref.id] } : pref,
  )
}

function writePrefs(prefs: readonly LayerPref[]): void {
  try {
    localStorage.setItem(LAYER_STORAGE_KEY, serializeLayers(prefs))
  } catch {
    /* Private mode/storage full: the map keeps working with in-memory state. */
  }
}

/**
 * Visibility, opacity and z-order for the catalogue, persisted under
 * `meteoml.layers.v1` with the same defensive parse as the table layout:
 * corrupt JSON or a stale id falls back to the catalogue defaults; a new
 * catalogue entry is appended with its default state instead of vanishing.
 */
export function useLayerPrefs(catalog: readonly MapLayerSpec[] = LAYER_CATALOG) {
  const [layers, setLayers] = useState<LayerPref[]>(() => readPrefs(catalog))

  useEffect(() => {
    writePrefs(layers)
  }, [layers])

  const setVisible = useCallback((id: string, visible: boolean) => {
    setLayers((previous) =>
      previous.map((pref) => (pref.id === id ? { ...pref, visible } : pref)),
    )
  }, [])

  const setOpacity = useCallback((id: string, opacity: number) => {
    const clamped = Math.min(1, Math.max(0, opacity))
    setLayers((previous) =>
      previous.map((pref) => (pref.id === id ? { ...pref, opacity: clamped } : pref)),
    )
  }, [])

  const move = useCallback((id: string, direction: 'up' | 'down') => {
    setLayers((previous) => moveLayerPref(previous, id, direction))
  }, [])

  /* Pointer drags commit once on release: one array update, one persisted
     write. Kept separate from `move` because the target is a row id, not a
     direction, and Alt+↑/↓ must not go through the drag geometry. */
  const reorder = useCallback((id: string, beforeId: string | null) => {
    setLayers((previous) => reorderLayerPref(previous, id, beforeId))
  }, [])

  return { layers, setVisible, setOpacity, move, reorder }
}
