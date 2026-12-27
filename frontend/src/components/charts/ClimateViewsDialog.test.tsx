import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import { SpatialWorkspaceProvider } from '@/components/spatial'
import { readDashboard } from '@/lib/dashboard-layout'

import { ClimateViewsDialog } from './ClimateViewsDialog'

const mocks = vi.hoisted(() => ({
  paths: [] as string[],
}))

const NOW = Date.UTC(2026, 5, 14, 12, 0, 0)

function makePoint(city: string, hoursAgo: number) {
  return {
    city,
    latitude: 40.42,
    longitude: -3.7,
    temperature: 20 - hoursAgo * 0.5,
    apparent_temperature: 19.5 - hoursAgo * 0.5,
    humidity: 55,
    pressure: 1016 - hoursAgo * 0.2,
    wind_speed: 18,
    wind_direction: 315,
    precipitation: hoursAgo === 0 ? 0.4 : 0,
    cloud_cover: 35,
    weather_code: 1,
    is_day: 1,
    observed_at: new Date(NOW - hoursAgo * 3_600_000).toISOString(),
  }
}

function payloadFor(path: string) {
  if (path === '/cities') {
    return [
      { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
      { name: 'Bilbao', latitude: 43.26, longitude: -2.93 },
      { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
    ]
  }
  if (path.startsWith('/weather/series')) {
    const rawCities = new URLSearchParams(path.split('?')[1]).get('cities') ?? 'Madrid'
    const names = rawCities.split(',')
    return {
      hours: 48,
      count: names.length * 4,
      cities: names.map((name) => {
        const pts = [makePoint(name, 6), makePoint(name, 3), makePoint(name, 1), makePoint(name, 0)]
        return {
          city: name,
          count: pts.length,
          latest_timestamp: pts[pts.length - 1].observed_at,
          points: pts,
        }
      }),
    }
  }
  if (path.startsWith('/predictions/')) {
    return [
      {
        city: 'Madrid',
        source_timestamp: makePoint('Madrid', 0).observed_at,
        prediction_timestamp: makePoint('Madrid', 0).observed_at,
        horizon_hours: 3,
        predicted_temperature: 22.4,
        predicted_rain: 0.35,
        observed_temperature: null,
        temp_lower: 21.0,
        temp_upper: 23.8,
        interval_level: 0.8,
        temp_model_name: 'temp_h3',
        temp_model_version: 'v1',
        rain_model_name: 'rain_h3',
        rain_model_version: 'v1',
        source_age_hours: 0.1,
        stale: false,
      },
    ]
  }
  if (path.startsWith('/analytics/diurnal')) {
    return {
      days: 14,
      generated_at: null,
      cells: [
        { city: 'Madrid', hour: 6, tmean: 11.2, n: 14 },
        { city: 'Madrid', hour: 15, tmean: 24.8, n: 14 },
        { city: 'Bilbao', hour: 6, tmean: 10.0, n: 14 },
        { city: 'Bilbao', hour: 15, tmean: 18.0, n: 14 },
      ],
    }
  }
  if (path.startsWith('/analytics/wind-rose')) {
    return {
      city: 'Madrid',
      days: 30,
      generated_at: null,
      sectors: [{ sector: 0, count: 40, mean_speed: 22 }],
    }
  }
  if (path.startsWith('/map/stations')) {
    return { type: 'FeatureCollection', features: [] }
  }
  if (path.startsWith('/models/verification')) {
    return {
      generated_at: null,
      days: 30,
      overall: { n: 200, mae: 0.85, skill: 0.35, coverage: 0.81, rain_brier: 0.08, rain_skill: 0.25 },
      horizons: [{ horizon_hours: 1, n: 100, mae: 0.6, persistence_mae: 1.0, skill: 0.4, coverage: 0.82, rain_brier: 0.06, rain_skill: 0.3 }],
    }
  }
  throw new Error(`unexpected request: ${path}`)
}

vi.mock('@/api/client', () => ({
  apiGet: vi.fn(async (path: string) => {
    mocks.paths.push(path.split('?')[0])
    return payloadFor(path)
  }),
  apiGetWithDataAge: vi.fn(),
  apiSend: vi.fn(),
}))

beforeEach(() => {
  localStorage.clear()
  mocks.paths.length = 0
  document.body.style.overflow = ''
})

function renderDialog() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <SpatialWorkspaceProvider>
        <PreferencesProvider>
          <ClimateViewsDialog city="Madrid" />
        </PreferencesProvider>
      </SpatialWorkspaceProvider>
    </QueryClientProvider>,
  )
}

const trigger = () => screen.getByRole('button', { name: 'Clima' })
const dialog = () => screen.getByRole('dialog', { name: 'Clima de la estación' })

describe('ClimateViewsDialog closed', () => {
  it('renders the trigger only, and fetches nothing while closed', () => {
    renderDialog()

    expect(trigger()).toHaveAttribute('aria-expanded', 'false')
    expect(trigger()).toHaveAttribute('aria-haspopup', 'dialog')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(mocks.paths).toEqual([])
  })
})

describe('ClimateViewsDialog draggable 8-view hub', () => {
  it('opens a draggable labelled modal on Meteograma, mounts queries lazily, and pins to Mi panel', async () => {
    renderDialog()
    await userEvent.click(trigger())

    const modal = dialog()
    expect(modal).toHaveAttribute('aria-modal', 'true')
    expect(modal.className).toContain('dialog-enter')
    expect(modal.className).not.toContain('transition-all')
    expect(screen.getByRole('button', { name: 'Cerrar clima' })).toHaveFocus()

    const backdrop = screen.getByTestId('climate-dialog-backdrop')
    expect(backdrop.className).toContain('bg-black/55')

    /* All 8 view tabs are offered. */
    const tabs = within(modal).getAllByRole('tab')
    expect(tabs).toHaveLength(8)

    /* Default Meteograma renders and does NOT fire /analytics/diurnal or /models/verification. */
    expect(await within(modal).findByRole('img', { name: /Meteograma sincronizado/ })).toBeInTheDocument()
    expect(mocks.paths).not.toContain('/analytics/diurnal')
    expect(mocks.paths).not.toContain('/models/verification')

    /* Pin active view directly into Mi panel localStorage. */
    await userEvent.click(within(modal).getByRole('button', { name: /Añadir a Mi panel/ }))
    expect(within(modal).getByText('Añadida al panel')).toBeInTheDocument()
    expect(readDashboard()).toHaveLength(1)
    expect(readDashboard()[0].type).toBe('meteogram')
    expect(readDashboard()[0].city).toBe('Madrid')
  })

  it('lazily switches across Rosa de vientos, Ciclo diurno, Reloj solar, and Acierto ML', async () => {
    renderDialog()
    await userEvent.click(trigger())

    await userEvent.click(screen.getByRole('tab', { name: 'Rosa de vientos' }))
    expect(await screen.findByRole('img', { name: /Rosa de los vientos/ })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('tab', { name: 'Ciclo diurno' }))
    expect(await screen.findByRole('region', { name: /Tabla de ciclo diurno/ })).toBeInTheDocument()
    expect(mocks.paths).toContain('/analytics/diurnal')

    await userEvent.click(screen.getByRole('tab', { name: 'Reloj solar' }))
    expect(await screen.findByRole('img', { name: /Reloj solar de Madrid/ })).toBeInTheDocument()

    await userEvent.click(screen.getByRole('tab', { name: 'Acierto ML' }))
    expect(await screen.findByTestId('ml-accuracy-ladder')).toBeInTheDocument()
    expect(mocks.paths).toContain('/models/verification')
  })

  it('closes on Escape, close button, and backdrop pointerDown, restoring focus and scroll', async () => {
    document.body.style.overflow = 'auto'
    renderDialog()

    await userEvent.click(trigger())
    expect(document.body.style.overflow).toBe('hidden')
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger()).toHaveFocus()
    expect(document.body.style.overflow).toBe('auto')

    await userEvent.click(trigger())
    await userEvent.click(screen.getByRole('button', { name: 'Cerrar clima' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger()).toHaveFocus()

    await userEvent.click(trigger())
    fireEvent.pointerDown(screen.getByTestId('climate-dialog-backdrop'))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('keeps Tab trapped inside the dialog', async () => {
    renderDialog()
    await userEvent.click(trigger())

    const modal = dialog()
    const tabbable = Array.from(
      modal.querySelectorAll<HTMLElement>(
        'button:not([tabindex="-1"]), [href]:not([tabindex="-1"]), input:not([tabindex="-1"]), select:not([tabindex="-1"]), textarea:not([tabindex="-1"]), [tabindex]:not([tabindex="-1"])',
      ),
    ).filter((node) => !node.hasAttribute('disabled') && node.tabIndex >= 0)
    const first = tabbable[0]
    const last = tabbable.at(-1)!
    act(() => {
      last.focus()
    })
    await userEvent.keyboard('{Tab}')
    expect(first).toHaveFocus()

    await userEvent.keyboard('{Shift>}{Tab}{/Shift}')
    expect(last).toHaveFocus()
  })

  it('supports ArrowRight, ArrowLeft, Home, and End keyboard navigation on the view tablist', async () => {
    renderDialog()
    await userEvent.click(trigger())

    const meteogramTab = screen.getByRole('tab', { name: 'Meteograma' })
    const windTab = screen.getByRole('tab', { name: 'Rosa de vientos' })
    const mlTab = screen.getByRole('tab', { name: 'Acierto ML' })

    act(() => {
      meteogramTab.focus()
    })
    fireEvent.keyDown(meteogramTab, { key: 'ArrowRight' })
    expect(windTab).toHaveAttribute('aria-selected', 'true')
    expect(windTab).toHaveFocus()

    fireEvent.keyDown(windTab, { key: 'End' })
    expect(mlTab).toHaveAttribute('aria-selected', 'true')
    expect(mlTab).toHaveFocus()

    /* ArrowRight wraps from last tab back to first tab. */
    fireEvent.keyDown(mlTab, { key: 'ArrowRight' })
    expect(meteogramTab).toHaveAttribute('aria-selected', 'true')
    expect(meteogramTab).toHaveFocus()

    /* ArrowLeft wraps from first tab to last tab, and Home returns to first. */
    fireEvent.keyDown(meteogramTab, { key: 'ArrowLeft' })
    expect(mlTab).toHaveAttribute('aria-selected', 'true')
    expect(mlTab).toHaveFocus()

    fireEvent.keyDown(mlTab, { key: 'Home' })
    expect(meteogramTab).toHaveAttribute('aria-selected', 'true')
    expect(meteogramTab).toHaveFocus()
  })
})
