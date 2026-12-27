import { createRef } from 'react'
import { act, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { StationPopup } from '@/components/map/StationPopup'
import type { StationProperties } from '@/components/map/station-geojson'

const STATION: StationProperties = {
  city: 'Madrid',
  temperature: 8.3,
  apparent_temperature: null,
  relative_humidity: 78,
  wind_speed: 5.616,
  wind_direction: 315,
  precipitation: 0,
  weather_code: 0,
  is_day: 0,
  observed_at: '2026-12-13T06:15:00Z',
  weather_icon: 'moon',
  pressure: 1018.4,
  pressure_delta_3h: null,
  cloud_cover: 10,
  predicted_temperature: null,
  predicted_rain: null,
  temp_lower: null,
  temp_upper: null,
  prediction_delta: null,
  prediction_horizon: null,
  prediction_stale: false,
  model_name: null,
  model_version: null,
  interval_width: null,
  model_mae: null,
  aemet_mae: null,
  mae_delta: null,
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

function renderPopup(
  overrides: Partial<StationProperties> = {},
  extra: {
    units?: 'metric' | 'imperial'
    detached?: boolean
    onDetach?: () => void
    onReanchor?: () => void
  } = {},
) {
  const onClose = vi.fn()
  const onOpenStation = vi.fn()
  const containerRef = createRef<HTMLDivElement>()
  render(
    <StationPopup
      station={{ ...STATION, ...overrides }}
      units={extra.units ?? 'metric'}
      style={{ transform: 'translate3d(12px, 24px, 0)' }}
      containerRef={containerRef}
      detached={extra.detached}
      onDetach={extra.onDetach}
      onReanchor={extra.onReanchor}
      onClose={onClose}
      onOpenStation={onOpenStation}
    />,
  )
  return { onClose, onOpenStation, containerRef }
}

describe('StationPopup', () => {
  it('shows the station state, pressure, temperature, wind and precipitation with plain Spanish copy', () => {
    renderPopup()

    expect(screen.getByRole('dialog', { name: 'Madrid' })).toBeInTheDocument()
    expect(screen.getByText('Cielo despejado (noche)')).toBeInTheDocument()
    expect(screen.getByText('8,3°')).toBeInTheDocument()
    expect(screen.getByText('5,6 km/h NO')).toBeInTheDocument()
    expect(screen.getByText('0,0 mm')).toBeInTheDocument()
    expect(screen.getByText('Último dato')).toBeInTheDocument()
    expect(screen.getByText(/1018,4 hPa/)).toBeInTheDocument()
  })

  it('renders BOTH Temp ML forecast (+80 % CI & MAE) AND Rain ML probability (%)', () => {
    renderPopup({
      predicted_temperature: 9.7,
      predicted_rain: 0.74,
      prediction_delta: 1.4,
      temp_lower: 7.9,
      temp_upper: 11.5,
      prediction_horizon: 3,
      model_name: 'temp_prediction_3h_ElasticNet',
      model_mae: 0.68,
      aemet_mae: 0.94,
    })

    expect(screen.getByText('Pronóstico +3h')).toBeInTheDocument()
    expect(screen.getByText('ElasticNet')).toBeInTheDocument()
    expect(screen.getByText('9,7°')).toBeInTheDocument()
    expect(screen.getByText(/Δ \+1,40 °C/)).toBeInTheDocument()
    expect(screen.getByText('IC 80 %')).toBeInTheDocument()
    expect(screen.getByText('7,9°–11,5°')).toBeInTheDocument()
    expect(screen.getByText('Prob. lluvia')).toBeInTheDocument()
    expect(screen.getByText('74%')).toBeInTheDocument()
    expect(screen.getByText('Alta')).toBeInTheDocument()
    expect(screen.getByText(/MAE 0,68 vs AEMET 0,94 °C/)).toBeInTheDocument()
  })

  it('converts MAE benchmark deltas (* 1.8) and unit to °F under imperial units', () => {
    renderPopup(
      {
        predicted_temperature: 9.7,
        prediction_delta: 1.0,
        prediction_horizon: 1,
        model_mae: 0.68,
        aemet_mae: 0.94,
      },
      { units: 'imperial' },
    )

    /* 0.68 * 1.8 = 1.224 -> 1,22; 0.94 * 1.8 = 1.692 -> 1,69 °F. */
    expect(screen.getByText(/MAE 1,22 vs AEMET 1,69 °F/)).toBeInTheDocument()
  })

  it('detaches smoothly when dragged > 5 px by its grip header and shows the Anclar button', async () => {
    const onDetach = vi.fn()
    const onReanchor = vi.fn()
    const { containerRef } = renderPopup({}, { detached: false, onDetach, onReanchor })

    const handle = document.querySelector('[data-popup-drag-handle]') as HTMLElement
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 4,
      button: 0,
      isPrimary: true,
      clientX: 40,
      clientY: 40,
    })
    /* Sub-threshold jitter (3 px) does not detach. */
    dispatchPointer(handle, 'pointermove', { pointerId: 4, clientX: 43, clientY: 40 })
    expect(onDetach).not.toHaveBeenCalled()

    /* Crossing > 5 px detaches and writes GPU translate3d directly. */
    dispatchPointer(handle, 'pointermove', { pointerId: 4, clientX: 110, clientY: 90 })
    dispatchPointer(handle, 'pointerup', { pointerId: 4, clientX: 110, clientY: 90 })
    expect(onDetach).toHaveBeenCalledTimes(1)
    expect(containerRef.current?.style.transform).toContain('translate3d(82px, 74px, 0)')

    /* Detached state surfaces the 1-click Anclar button. */
    renderPopup({}, { detached: true, onDetach, onReanchor })
    const anchorBtn = screen.getByRole('button', { name: 'Anclar a la estación' })
    await userEvent.click(anchorBtn)
    expect(onReanchor).toHaveBeenCalledTimes(1)
  })

  it('closes on Escape in bubble phase only when topmost (never hijacking modals or Command Palette)', async () => {
    const { onClose } = renderPopup()

    /* Modal dialog open above popup -> popup ignores Escape. */
    const modal = document.createElement('div')
    modal.setAttribute('role', 'dialog')
    modal.setAttribute('aria-modal', 'true')
    document.body.appendChild(modal)
    await userEvent.keyboard('{Escape}')
    expect(onClose).not.toHaveBeenCalled()
    modal.remove()

    /* Command Palette open above popup -> popup ignores Escape. */
    const palette = document.createElement('div')
    palette.setAttribute('data-command-palette-open', 'true')
    document.body.appendChild(palette)
    await userEvent.keyboard('{Escape}')
    expect(onClose).not.toHaveBeenCalled()
    palette.remove()

    /* Already handled (defaultPrevented) Escape -> popup ignores Escape without capture hijack. */
    const preventHigher = (event: KeyboardEvent) => {
      if (event.key === 'Escape') event.preventDefault()
    }
    window.addEventListener('keydown', preventHigher, true)
    await userEvent.keyboard('{Escape}')
    expect(onClose).not.toHaveBeenCalled()
    window.removeEventListener('keydown', preventHigher, true)

    /* When popup is the topmost surface, Escape closes it cleanly. */
    await userEvent.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('re-clamps detached popup on parent resize and adds touch-none + lostpointercapture cleanup', () => {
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

    let parentWidth = 900
    let parentHeight = 600
    const parent = document.createElement('div')
    document.body.appendChild(parent)
    Object.defineProperty(parent, 'clientWidth', { configurable: true, get: () => parentWidth })
    Object.defineProperty(parent, 'clientHeight', { configurable: true, get: () => parentHeight })

    const containerRef = createRef<HTMLDivElement>()
    const { unmount } = render(
      <StationPopup
        station={STATION}
        units="metric"
        style={{ transform: 'translate3d(700px, 420px, 0)' }}
        containerRef={containerRef}
        detached
        onClose={vi.fn()}
        onOpenStation={vi.fn()}
      />,
      { container: parent },
    )

    const popup = containerRef.current!
    Object.defineProperty(popup, 'offsetWidth', { configurable: true, get: () => 288 })
    Object.defineProperty(popup, 'offsetHeight', { configurable: true, get: () => 260 })
    const handle = popup.querySelector('[data-popup-drag-handle]') as HTMLElement
    expect(handle.className).toContain('touch-none')

    /* Resize viewport smaller -> detached popup clamps cleanly inside parent. */
    parentWidth = 500
    parentHeight = 380
    act(() => {
      for (const cb of callbacks) cb()
      window.dispatchEvent(new Event('resize'))
    })
    /* maxX = 500 - 288 - 8 = 204, maxY = 380 - 260 - 8 = 112. */
    expect(popup.style.transform).toBe('translate3d(204px, 112px, 0)')

    /* lostpointercapture cleanly ends drag so later pointermoves do nothing. */
    dispatchPointer(handle, 'pointerdown', {
      pointerId: 7,
      button: 0,
      isPrimary: true,
      clientX: 100,
      clientY: 100,
    })
    dispatchPointer(handle, 'pointermove', { pointerId: 7, clientX: 80, clientY: 90 })
    dispatchPointer(handle, 'lostpointercapture', { pointerId: 7 })
    const settled = popup.style.transform
    dispatchPointer(handle, 'pointermove', { pointerId: 7, clientX: 20, clientY: 20 })
    expect(popup.style.transform).toBe(settled)

    unmount()
    parent.remove()
    vi.unstubAllGlobals()
  })

  it('only leaves the map through the 44 px "Abrir estación" button', async () => {
    const { onOpenStation, onClose } = renderPopup()
    const cta = screen.getByRole('button', { name: 'Abrir estación' })
    expect(cta.className).toContain('min-h-11')

    await userEvent.click(cta)

    expect(onOpenStation).toHaveBeenCalledWith('Madrid')
    expect(onClose).not.toHaveBeenCalled()
  })

  it('renders a placeholder when the station has no value', () => {
    renderPopup({
      temperature: null,
      wind_speed: null,
      wind_direction: null,
      precipitation: null,
      pressure: null,
    })

    expect(screen.getAllByText('—').length).toBeGreaterThanOrEqual(3)
  })
})
