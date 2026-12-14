import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { LAYER_STORAGE_KEY, defaultLayerPrefs, layerById } from '@/components/map/layer-catalog'
import { useLayerPrefs } from '@/components/map/use-layer-prefs'

beforeEach(() => localStorage.clear())

function stored() {
  return JSON.parse(localStorage.getItem(LAYER_STORAGE_KEY) ?? 'null') as {
    version: number
    layers: Array<{ id: string; visible: boolean; opacity: number }>
  } | null
}

describe('useLayerPrefs', () => {
  it('restores the stored order, visibility and opacity', async () => {
    const layers = defaultLayerPrefs()
    const reordered = [layers[0], layers[2], layers[1]].map((pref) =>
      pref.id === 'radar' ? { ...pref, visible: true, opacity: 0.4 } : pref,
    )
    localStorage.setItem(LAYER_STORAGE_KEY, JSON.stringify({ version: 1, layers: reordered }))

    const { result } = renderHook(() => useLayerPrefs())

    expect(result.current.layers.map((pref) => pref.id)).toEqual([
      'hillshade',
      'radar',
      'topo-relief',
      'buildings',
      'wind',
      'aircraft',
    ])
    expect(result.current.layers[1]).toEqual({ id: 'radar', visible: true, opacity: 0.4 })
  })

  it('migrates the old map prefs once, then writes the versioned key', async () => {
    localStorage.setItem('meteoml.map', JSON.stringify({ hillshade: true, radar: true }))

    const { result } = renderHook(() => useLayerPrefs())

    expect(result.current.layers.find((pref) => pref.id === 'hillshade')?.visible).toBe(true)
    expect(result.current.layers.find((pref) => pref.id === 'radar')?.visible).toBe(true)
    expect(result.current.layers.find((pref) => pref.id === 'topo-relief')?.visible).toBe(false)
    await waitFor(() => expect(stored()?.version).toBe(1))
  })

  it('persists a visibility, opacity or order change immediately', async () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('topo-relief', true))
    act(() => result.current.setOpacity('topo-relief', 0.25))
    act(() => result.current.move('topo-relief', 'up'))

    await waitFor(() => {
      const persisted = stored()
      expect(persisted?.layers.map((pref) => pref.id)).toEqual([
        'hillshade',
        'radar',
        'topo-relief',
        'buildings',
        'wind',
        'aircraft',
      ])
      expect(persisted?.layers[2]).toEqual({
        id: 'topo-relief',
        visible: true,
        opacity: 0.25,
      })
    })
  })

  it('reorders a dragged overlay around a visible target', async () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('aircraft', true))
    /* Display is top → bottom: aircraft, wind. Put wind above aircraft. */
    act(() => result.current.reorder('wind', 'aircraft'))

    await waitFor(() => {
      expect(stored()?.layers.map((pref) => pref.id)).toEqual([
        'hillshade',
        'topo-relief',
        'radar',
        'buildings',
        'aircraft',
        'wind',
      ])
    })
    /* Hidden entries keep their slots; the wind moved as one array write. */
    expect(result.current.layers.find((pref) => pref.id === 'wind')?.opacity).toBe(0.6)
  })

  it('drops an overlay below every visible layer with beforeId null', async () => {
    const { result } = renderHook(() => useLayerPrefs())

    act(() => result.current.setVisible('radar', true))
    act(() => result.current.reorder('wind', null))

    await waitFor(() => {
      /* Array is bottom → top: wind below the radar row. */
      const ids = stored()?.layers.map((pref) => pref.id) ?? []
      expect(ids.indexOf('wind')).toBeLessThan(ids.indexOf('radar'))
    })
  })

  it('repairs a corrupt or stale blob with the catalogue defaults', async () => {
    localStorage.setItem(LAYER_STORAGE_KEY, '{"version":99,"layers":"nope"}')

    const { result } = renderHook(() => useLayerPrefs())

    expect(result.current.layers).toEqual(defaultLayerPrefs())
    await waitFor(() => expect(stored()?.version).toBe(1))
    /* The repair writes real catalogue defaults, not the ignored blob. */
    expect(stored()?.layers.find((pref) => pref.id === 'topo-relief')?.opacity).toBe(
      layerById('topo-relief')!.defaultOpacity,
    )
  })
})
