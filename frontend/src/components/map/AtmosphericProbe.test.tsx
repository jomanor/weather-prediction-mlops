import { createRef } from 'react'
import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import {
  AtmosphericProbe,
  formatSpanishCoords,
  type AtmosphericProbeHandle,
} from '@/components/map/AtmosphericProbe'

describe('formatSpanishCoords', () => {
  it('formats Spanish hemispheres (N/S, E/O) with comma decimals and no negative signs', () => {
    expect(formatSpanishCoords(40.42, -3.7)).toBe('40,42° N · 3,70° O')
    expect(formatSpanishCoords(41.38, 2.17)).toBe('41,38° N · 2,17° E')
  })
})

describe('AtmosphericProbe', () => {
  it('updates DOM telemetry directly through its ref without React state commits', () => {
    const ref = createRef<AtmosphericProbeHandle>()
    const { container } = render(<AtmosphericProbe ref={ref} />)
    const probe = container.querySelector('[data-atmospheric-probe]') as HTMLElement

    expect(probe.dataset.active).toBe('false')
    expect(probe.style.opacity).toBe('0')

    ref.current?.update({
      lat: 40.42,
      lon: -3.7,
      temperature: 21.4,
      windSpeed: 11.8,
      windFromDeg: 210,
      pressure: 1017.2,
      mlDelta: 0.34,
      units: 'metric',
    })

    expect(probe.dataset.active).toBe('true')
    expect(probe.style.opacity).toBe('1')
    expect(probe.textContent).toContain('40,42° N · 3,70° O')
    expect(probe.textContent).toContain('21,4 °C')
    expect(probe.textContent).toContain('11,8 km/h SSO')
    expect(probe.textContent).toContain('1017,2 hPa')
    expect(probe.textContent).toContain('ΔT +0,34 °C')

    /* Optional humidity + dew point surface readout updates with zero re-renders. */
    ref.current?.update({
      lat: 43.26,
      lon: -2.93,
      temperature: 14.0,
      windSpeed: 10.0,
      windFromDeg: 315,
      pressure: 1012.0,
      humidity: 88,
      dewPoint: 12.0,
      mlDelta: null,
      units: 'metric',
    })
    expect(probe.textContent).toContain('HR 88%')
    expect(probe.textContent).toContain('Rocío 12,0°')

    ref.current?.clear()
    expect(probe.dataset.active).toBe('false')
    expect(probe.style.opacity).toBe('0')
  })
})
