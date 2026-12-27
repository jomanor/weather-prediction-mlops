import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { LAYER_STORAGE_KEY, defaultLayerPrefs, layerById } from '@/components/map/layer-catalog'
import { useLayerPrefs } from '@/components/map/use-layer-prefs'
import { MAP_LAYERS_SYNC_EVENT, MAP_LAYER_TOGGLE_EVENT } from '@/lib/spatial'

beforeEach(() => localStorage.clear())

function stored() {
  return JSON.parse(localStorage.getItem(LAYER_STORAGE_KEY) ?? 'null') as {
    version: number
    layers: Array<{ id: string; visible: boolean; opacity: number }>
  } | null
}

describe('useLayerPrefs', () => {
  it('restores the stored order, visibility and opacity and appends new catalogue layers', async () => {
    const layers = defaultLayerPrefs()
    const radar = layers.find((p) => p.id === 'radar')!
    const reordered = [layers[0], { ...radar, visible: true, opacity: 0.4 }, layers[1]]
    localStorage.setItem(LAYER_STORAGE_KEY, JSON.stringify({ version: 1, layers: reordered }))

    const { result } = renderHook(() => useLayerPrefs())

    expect(result.current.layers.slice(0, 3).map((pref) => pref.id)).toEqual([
      'hillshade',
      'radar',
      'topo-relief',
    ])
    expect(result.current.layers[1]).toEqual({ id: 'radar', visible: true, opacity: 0.4 })
    expect(result.current.layers).toHaveLength(17)
  })

  it('migrates legacy map prefs once, then writes the versioned key', async () => {
    localStorage.setItem('meteoml.map', JSON.stringify({ hillshade: true, radar: true }))

    const { result } = renderHook(() => useLayerPrefs())

    expect(result.current.layers.find((pref) => pref.id === 'hillshade')?.visible).toBe(true)
    expect(result.current.layers.find((pref) => pref.id === 'radar')?.visible).toBe(true)
    await waitFor(() => expect(stored()?.version).toBe(1))
  })

  it('enforces single-select exclusive surface group and listens to meteoml:layer-toggle', async () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('thermal', true))
    expect(result.current.layers.find((p) => p.id === 'thermal')?.visible).toBe(true)

    act(() => result.current.setVisible('ml-rain', true))
    expect(result.current.layers.find((p) => p.id === 'ml-rain')?.visible).toBe(true)
    expect(result.current.layers.find((p) => p.id === 'thermal')?.visible).toBe(false)

    /* Global Cmd+K Command Palette toggle event with alias (`buildings-3d` -> `buildings`). */
    act(() => {
      window.dispatchEvent(
        new CustomEvent(MAP_LAYER_TOGGLE_EVENT, { detail: { id: 'buildings-3d' } }),
      )
    })
    expect(result.current.layers.find((p) => p.id === 'buildings')?.visible).toBe(true)

    /* Cross-surface localStorage sync event (`meteoml:layers-sync`). */
    const flipped = result.current.layers.map((p) =>
      p.id === 'clouds' ? { ...p, visible: true } : p,
    )
    localStorage.setItem(LAYER_STORAGE_KEY, JSON.stringify({ version: 1, layers: flipped }))
    act(() => {
      window.dispatchEvent(new CustomEvent(MAP_LAYERS_SYNC_EVENT))
    })
    expect(result.current.layers.find((p) => p.id === 'clouds')?.visible).toBe(true)
  })

  it('enforces exclusiveGroup surface and syncs localStorage on MAP_LAYER_TOGGLE_EVENT even when followed by MAP_LAYERS_SYNC_EVENT', () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('ml-skill', true))
    expect(result.current.layers.find((p) => p.id === 'ml-skill')?.visible).toBe(true)

    /* Simulate Command Palette writing raw storage with BOTH ml-skill and thermal true, then dispatching both events back-to-back. */
    const rawBothTrue = result.current.layers.map((p) =>
      p.id === 'ml-skill' || p.id === 'thermal' ? { ...p, visible: true } : p,
    )
    localStorage.setItem(LAYER_STORAGE_KEY, JSON.stringify({ version: 1, layers: rawBothTrue }))

    act(() => {
      const detail = { id: 'thermal', visible: true }
      window.dispatchEvent(new CustomEvent(MAP_LAYER_TOGGLE_EVENT, { detail }))
      window.dispatchEvent(new CustomEvent(MAP_LAYERS_SYNC_EVENT, { detail }))
    })

    expect(result.current.layers.find((p) => p.id === 'thermal')?.visible).toBe(true)
    expect(result.current.layers.find((p) => p.id === 'ml-skill')?.visible).toBe(false)

    const persisted = stored()
    expect(persisted?.layers.find((p) => p.id === 'thermal')?.visible).toBe(true)
    expect(persisted?.layers.find((p) => p.id === 'ml-skill')?.visible).toBe(false)
  })

  it('persists visibility, opacity, moveVisible and reorder changes immediately', async () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('topo-relief', true))
    act(() => result.current.setOpacity('topo-relief', 0.25))
    act(() => result.current.move('topo-relief', 'up'))

    await waitFor(() => {
      const persisted = stored()
      expect(persisted?.layers.slice(0, 3).map((pref) => pref.id)).toEqual([
        'hillshade',
        'thermal',
        'topo-relief',
      ])
      expect(persisted?.layers[2]).toEqual({
        id: 'topo-relief',
        visible: true,
        opacity: 0.25,
      })
    })

    act(() => result.current.setVisible('aircraft', true))
    act(() => result.current.reorder('wind', 'aircraft'))
    await waitFor(() => {
      const ids = stored()?.layers.map((pref) => pref.id) ?? []
      expect(ids.indexOf('wind')).toBeGreaterThan(ids.indexOf('aircraft'))
    })
  })

  it('repairs a corrupt blob with the catalogue defaults', async () => {
    localStorage.setItem(LAYER_STORAGE_KEY, '{"version":99,"layers":"nope"}')
    const { result } = renderHook(() => useLayerPrefs())
    expect(result.current.layers).toEqual(defaultLayerPrefs())
    await waitFor(() => expect(stored()?.version).toBe(1))
    expect(stored()?.layers.find((pref) => pref.id === 'topo-relief')?.opacity).toBe(
      layerById('topo-relief')!.defaultOpacity,
    )
  })
})
