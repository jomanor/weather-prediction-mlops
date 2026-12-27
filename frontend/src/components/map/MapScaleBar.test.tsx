import { createRef } from 'react'
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { defaultLayerPrefs } from '@/components/map/layer-catalog'
import {
  MapScaleBar,
  SCALE_BAR_STORAGE_KEY,
  type MapScaleBarHandle,
} from '@/components/map/MapScaleBar'

beforeEach(() => localStorage.clear())
afterEach(() => localStorage.clear())

describe('MapScaleBar', () => {
  it('shows the active quantitative layer scale, cycles when 2+ are active, and collapses to a swatch', async () => {
    const layers = defaultLayerPrefs().map((pref) =>
      pref.id === 'thermal' ? { ...pref, visible: true } : pref,
    )
    const ref = createRef<MapScaleBarHandle>()

    render(<MapScaleBar ref={ref} layers={layers} units="metric" isDark={false} />)

    const region = screen.getByRole('region', { name: 'Escala de color: Térmico' })
    expect(region).toBeInTheDocument()
    expect(ref.current?.getActiveScaleId()).toBe('thermal')
    expect(screen.getByText('1/2')).toBeInTheDocument()

    /* Imperative cursor pip moves purely via GPU transform (zero style.left layout writes). */
    ref.current?.setCursorValue(17.5, '17,5°')
    const pip = region.querySelector('[data-scale-pip]') as HTMLElement
    expect(pip.style.opacity).toBe('1')
    expect(pip.style.transform).toBe('translate3d(50%, 0, 0)')
    expect(pip.style.left).toBe('')
    const readout = region.querySelector('[data-scale-readout]') as HTMLElement
    expect(readout.textContent).toBe('17,5°')

    ref.current?.clear()
    expect(pip.style.opacity).toBe('0')

    /* Clicking the cycle chip switches cleanly to Wind (2/2). */
    await userEvent.click(
      screen.getByRole('button', { name: 'Cambiar escala activa (Térmico, 1 de 2)' }),
    )
    expect(ref.current?.getActiveScaleId()).toBe('wind')
    expect(screen.getByText('2/2')).toBeInTheDocument()
    expect(screen.getByText('20+ km/h')).toBeInTheDocument()

    /* Collapsing shrinks to a compact swatch button and persists to localStorage. */
    await userEvent.click(screen.getByRole('button', { name: 'Contraer escala de color' }))
    expect(screen.getByRole('button', { name: 'Mostrar escala de color' })).toBeInTheDocument()
    expect(JSON.parse(localStorage.getItem(SCALE_BAR_STORAGE_KEY) ?? '{}')).toMatchObject({
      collapsed: true,
    })

    await userEvent.click(screen.getByRole('button', { name: 'Mostrar escala de color' }))
    expect(screen.getByRole('region', { name: /Escala de color/ })).toBeInTheDocument()
  })

  it('adapts wind & temperature scale ticks to imperial units and ML rain probability', () => {
    const mlRainLayers = defaultLayerPrefs().map((pref) =>
      pref.id === 'ml-rain'
        ? { ...pref, visible: true }
        : pref.id === 'wind'
          ? { ...pref, visible: false }
          : pref,
    )
    const { rerender } = render(
      <MapScaleBar layers={mlRainLayers} units="metric" isDark={true} />,
    )
    expect(screen.getByRole('region', { name: 'Escala de color: Lluvia ML' })).toBeInTheDocument()
    expect(screen.getByText('100%')).toBeInTheDocument()

    const windOnly = defaultLayerPrefs().map((pref) => ({
      ...pref,
      visible: pref.id === 'wind',
    }))
    rerender(<MapScaleBar layers={windOnly} units="imperial" isDark={false} />)
    expect(screen.getByText('12+ mph')).toBeInTheDocument()

    /* ML MAE scale converts delta domain (-1.5..+1.5 °C -> -2.7..+2.7 °F) in imperial. */
    const mlOnly = defaultLayerPrefs().map((pref) => ({
      ...pref,
      visible: pref.id === 'ml-skill',
    }))
    rerender(<MapScaleBar layers={mlOnly} units="imperial" isDark={false} mlMode="mae" />)
    expect(screen.getByText('−2,7')).toBeInTheDocument()
    expect(screen.getByText('+2,7 °F')).toBeInTheDocument()
  })

  it('re-clamps persisted offscreen coords on parent resize and sets touch-none + lostpointercapture cleanup', () => {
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
      SCALE_BAR_STORAGE_KEY,
      JSON.stringify({ collapsed: false, dx: 950, dy: -450 }),
    )

    let parentWidth = 520
    let parentHeight = 360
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

    const { unmount } = render(
      <MapScaleBar layers={defaultLayerPrefs()} units="metric" isDark={false} />,
      { container: parent },
    )
    const bar = parent.querySelector('[data-map-scale-bar="expanded"]') as HTMLElement
    expect(bar.className).toContain('touch-none')

    vi.spyOn(bar, 'getBoundingClientRect').mockImplementation(() => {
      const m = bar.style.transform.match(/translate3d\(\s*(-?[\d.]+)px,\s*(-?[\d.]+)px/)
      const tx = m ? Number(m[1]) : 0
      const ty = m ? Number(m[2]) : 0
      const originTop = parentHeight - 36 - 32
      return {
        left: 12 + tx,
        top: originTop + ty,
        right: 12 + tx + 264,
        bottom: originTop + ty + 32,
        width: 264,
        height: 32,
      } as DOMRect
    })

    act(() => {
      for (const cb of callbacks) cb()
      window.dispatchEvent(new Event('resize'))
    })

    /* maxDx = 520 - 8 - 264 - 12 = 236, minDy = 8 - (360 - 68) = -284. */
    expect(bar.style.transform).toBe('translate3d(236px, -284px, 0)')
    expect(JSON.parse(localStorage.getItem(SCALE_BAR_STORAGE_KEY) ?? '{}')).toMatchObject({
      dx: 236,
      dy: -284,
    })

    /* lostpointercapture cleanly ends an active drag. */
    const dispatch = (type: string, props: Record<string, unknown>) => {
      const ev = new Event(type, { bubbles: true, cancelable: true })
      for (const [k, v] of Object.entries(props)) Object.defineProperty(ev, k, { value: v })
      act(() => {
        bar.dispatchEvent(ev)
      })
    }
    dispatch('pointerdown', { pointerId: 3, button: 0, isPrimary: true, clientX: 50, clientY: 50 })
    dispatch('pointermove', { pointerId: 3, clientX: 20, clientY: 70 })
    dispatch('lostpointercapture', { pointerId: 3 })
    const settled = bar.style.transform
    dispatch('pointermove', { pointerId: 3, clientX: -100, clientY: 200 })
    expect(bar.style.transform).toBe(settled)

    unmount()
    parent.remove()
    vi.unstubAllGlobals()
  })
})
