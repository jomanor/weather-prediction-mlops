import { act, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { LAYER_CATALOG, defaultLayerPrefs } from '@/components/map/layer-catalog'
import { CITY_3D_PRESETS, type MapLayersControlProps } from '@/components/map/MapLayersControl'
import { MapStudioDock, STUDIO_UI_KEY } from '@/components/map/MapStudioDock'

function makeProps(overrides: Partial<MapLayersControlProps> = {}): MapLayersControlProps {
  const catalog = overrides.catalog ?? LAYER_CATALOG
  return {
    layers: overrides.layers ?? defaultLayerPrefs(catalog),
    catalog,
    onVisibleChange: vi.fn(),
    onOpacityChange: vi.fn(),
    onMove: vi.fn(),
    onReorder: vi.fn(),
    basemap: 'positron',
    onBasemapChange: vi.fn(),
    is3D: false,
    onToggle3D: vi.fn(),
    autoTilt: true,
    onAutoTiltChange: vi.fn(),
    urbanDeflection: true,
    onUrbanDeflectionChange: vi.fn(),
    weatherPreview: 'live',
    onWeatherPreviewChange: vi.fn(),
    onFlyToCity3D: vi.fn(),
    ...overrides,
  }
}

function dispatchPointer(
  target: EventTarget,
  type: string,
  properties: Record<string, unknown>,
): void {
  const event = new Event(type, { bubbles: true, cancelable: true })
  for (const [key, value] of Object.entries(properties)) {
    Object.defineProperty(event, key, { value, configurable: true })
  }
  act(() => {
    target.dispatchEvent(event)
  })
}

beforeEach(() => localStorage.clear())
afterEach(() => localStorage.clear())

describe('MapStudioDock', () => {
  it('starts collapsed as a sleek floating Quick-Icon Rail and expands into the 3-tab draggable Studio', async () => {
    const onVisibleChange = vi.fn()
    render(<MapStudioDock {...makeProps({ onVisibleChange })} />)

    /* Quick-Icon Rail exposes 1-click toggles for signature layers. */
    const windQuick = screen.getByRole('button', { name: 'Alternar Viento vivo 3D' })
    expect(windQuick).toHaveAttribute('aria-pressed', 'true')
    await userEvent.click(windQuick)
    expect(onVisibleChange).toHaveBeenCalledWith('wind', false)

    await userEvent.click(screen.getByRole('button', { name: 'Abrir estudio de capas' }))
    expect(screen.getByText('Estudio de capas')).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Explorar' })).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByRole('tab', { name: /Activas/ })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: 'Escena' })).toBeInTheDocument()

    /* Zero legacy "Leyenda" disclosure buttons anywhere! */
    expect(screen.queryByRole('button', { name: /leyenda/i })).toBeNull()

    /* Radar layer is labelled Radar precipitaciones in Explorar. */
    const radarBtn = screen.getByRole('button', { name: 'Radar precipitaciones' })
    await userEvent.click(radarBtn)
    expect(onVisibleChange).toHaveBeenCalledWith('radar', true)
  })

  it('drags smoothly via translate3d, persists position, minimizes on double-click, and resets home', async () => {
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    render(<MapStudioDock {...makeProps()} />)

    const dock = document.querySelector('[data-map-studio="open"]') as HTMLElement
    const handle = document.querySelector('[data-studio-drag-handle]') as HTMLElement
    expect(dock).toBeInTheDocument()

    dispatchPointer(handle, 'pointerdown', {
      pointerId: 1,
      button: 0,
      isPrimary: true,
      clientX: 100,
      clientY: 100,
    })
    dispatchPointer(handle, 'pointermove', { pointerId: 1, clientX: 240, clientY: 190 })
    dispatchPointer(handle, 'pointerup', { pointerId: 1, clientX: 240, clientY: 190 })

    expect(dock.style.transform).toContain('translate3d(140px, 90px, 0)')
    expect(JSON.parse(localStorage.getItem(STUDIO_UI_KEY) ?? '{}')).toMatchObject({
      x: 140,
      y: 90,
    })

    /* Double-click header minimizes to pill; second double-click restores. */
    fireEvent.doubleClick(handle)
    expect(dock.dataset.minimized).toBe('true')
    expect(screen.queryByRole('tablist')).toBeNull()
    fireEvent.doubleClick(handle)
    expect(dock.dataset.minimized).toBe('false')
    expect(screen.getByRole('tablist')).toBeInTheDocument()

    /* Snap-home button returns to (0, 0). */
    document.documentElement.dataset.motion = 'off'
    await userEvent.click(screen.getByRole('button', { name: 'Restablecer posición del estudio' }))
    expect(dock.style.transform).toBe('translate3d(0px, 0px, 0)')
    delete document.documentElement.dataset.motion
  })

  it('wires 3D city jumps, basemap swatches, and weather preview switcher in Escena tab', async () => {
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 0, y: 0 }),
    )
    const onFlyToCity3D = vi.fn()
    const onWeatherPreviewChange = vi.fn()
    const onSceneBasemapChange = vi.fn()

    render(
      <MapStudioDock
        {...makeProps({ onFlyToCity3D, onWeatherPreviewChange, onSceneBasemapChange })}
      />,
    )

    await userEvent.click(screen.getByRole('tab', { name: 'Escena' }))
    await userEvent.click(screen.getByRole('button', { name: 'Madrid' }))
    expect(onFlyToCity3D).toHaveBeenCalledWith(CITY_3D_PRESETS[0])

    await userEvent.click(screen.getByRole('radio', { name: 'Voyager' }))
    expect(onSceneBasemapChange).toHaveBeenCalledWith('voyager')

    await userEvent.click(screen.getByRole('radio', { name: 'Tormenta' }))
    expect(onWeatherPreviewChange).toHaveBeenCalledWith('storm')
  })

  it('re-clamps persisted offscreen coords on mount and parent resize, and sets touch-none + lostpointercapture cleanup', () => {
    const callbacks: Array<() => void> = []
    class FakeResizeObserver {
      constructor(cb: () => void) {
        callbacks.push(cb)
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    vi.stubGlobal('ResizeObserver', FakeResizeObserver)

    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({ version: 2, open: true, minimized: false, x: 1100, y: 700 }),
    )

    let parentWidth = 900
    let parentHeight = 600
    const parent = document.createElement('div')
    document.body.appendChild(parent)
    vi.spyOn(parent, 'getBoundingClientRect').mockImplementation(
      () =>
        ({
          left: 0,
          top: 0,
          right: parentWidth,
          bottom: parentHeight,
          width: parentWidth,
          height: parentHeight,
        }) as DOMRect,
    )

    const { unmount } = render(<MapStudioDock {...makeProps()} />, { container: parent })
    const dock = parent.querySelector('[data-map-studio="open"]') as HTMLElement
    const handle = parent.querySelector('[data-studio-drag-handle]') as HTMLElement

    /* Drag handle opts out of browser touch scrolling. */
    expect(handle.className).toContain('touch-none')

    vi.spyOn(dock, 'getBoundingClientRect').mockImplementation(() => {
      const m = dock.style.transform.match(/translate3d\(\s*(-?[\d.]+)px,\s*(-?[\d.]+)px/)
      const tx = m ? Number(m[1]) : 0
      const ty = m ? Number(m[2]) : 0
      return {
        left: 12 + tx,
        top: 12 + ty,
        right: 12 + tx + 312,
        bottom: 12 + ty + 320,
        width: 312,
        height: 320,
      } as DOMRect
    })

    /* Shrink viewport -> ResizeObserver + window resize clamp offscreen coords inside bounds. */
    parentWidth = 600
    parentHeight = 460
    act(() => {
      for (const cb of callbacks) cb()
      window.dispatchEvent(new Event('resize'))
    })

    /* maxX = 600 - 8 - 312 - 12 = 268, maxY = 460 - 8 - 320 - 12 = 120. */
    expect(dock.style.transform).toBe('translate3d(268px, 120px, 0)')
    expect(JSON.parse(localStorage.getItem(STUDIO_UI_KEY) ?? '{}')).toMatchObject({
      x: 268,
      y: 120,
    })

    /* lostpointercapture cleanly ends an active drag so subsequent pointermoves do nothing. */
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 9,
      button: 0,
      isPrimary: true,
      clientX: 100,
      clientY: 100,
    })
    dispatchPointer(handle, 'pointermove', { pointerId: 9, clientX: 130, clientY: 120 })
    dispatchPointer(handle, 'lostpointercapture', { pointerId: 9 })
    const afterLost = dock.style.transform
    dispatchPointer(handle, 'pointermove', { pointerId: 9, clientX: 250, clientY: 250 })
    expect(dock.style.transform).toBe(afterLost)

    unmount()
    parent.remove()
    vi.unstubAllGlobals()
  })
})
