import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { NAV_LAYOUT_KEY, PreferencesProvider } from '@/app/preferences'
import { SettingsPage } from '@/features/settings/SettingsPage'
import { SETTINGS_TABLES } from '@/features/settings/table-catalog'
import { readDashboard } from '@/lib/dashboard-layout'
import {
  MAP_SCALEBAR_STORAGE_KEY,
  MAP_STUDIO_STORAGE_KEY,
  SPATIAL_RESET_EVENT,
  SPATIAL_STORAGE_KEY,
  writeWindowState,
} from '@/lib/spatial'

function renderSettings() {
  return render(
    <PreferencesProvider>
      <MemoryRouter>
        <SettingsPage />
      </MemoryRouter>
    </PreferencesProvider>,
  )
}

beforeEach(() => localStorage.clear())
afterEach(() => localStorage.clear())

const GROUP_TITLES = [
  'Apariencia',
  'Unidades',
  'Movimiento',
  'Mapa',
  'Gráficas',
  'Tablas',
  'Panel personal',
] as const

describe('SettingsPage', () => {
  it('renders every preference group inside a flush panel without double-indenting PanelHeader', () => {
    renderSettings()

    for (const title of GROUP_TITLES) {
      const heading = screen.getByRole('heading', { level: 2, name: title })
      expect(heading).toBeInTheDocument()
      const section = heading.closest('section')
      expect(section).not.toBeNull()
      /* Flush panels never pad around `<PanelHeader>`; density padding lives on the body. */
      expect(section!.className).not.toContain('density-panel')
      expect(section!.querySelector('.density-panel')).not.toBeNull()
    }
    /* The shell's quick controls and Ajustes write the same keys. */
    expect(screen.getByRole('radiogroup', { name: 'Tema' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Densidad' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Distribución de navegación' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Unidades' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Movimiento' })).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'Capas del mapa' })).toBeInTheDocument()
  })

  it('keeps the checked Switch checkmark on the left coloured track instead of overlapping the right thumb', async () => {
    renderSettings()

    const intervalSwitch = screen.getByRole('switch', { name: 'Intervalo del modelo' })
    expect(intervalSwitch).toHaveAttribute('aria-checked', 'true')
    expect(intervalSwitch).toHaveAttribute('data-state', 'on')

    const checkIcon = within(intervalSwitch).getByTestId('switch-check')
    expect(checkIcon.getAttribute('class')).toContain('left-1.5')
    expect(checkIcon.getAttribute('class')).not.toContain('right-1.5')

    await userEvent.click(intervalSwitch)
    expect(intervalSwitch).toHaveAttribute('aria-checked', 'false')
    expect(intervalSwitch).toHaveAttribute('data-state', 'off')
    expect(within(intervalSwitch).queryByTestId('switch-check')).toBeNull()
  })

  it('disables layer reordering at the visible boundaries', () => {
    renderSettings()

    const list = screen.getByRole('list', { name: 'Capas del mapa' })
    const items = within(list).getAllByRole('listitem')
    expect(within(items[0]).getByRole('button', { name: /hacia arriba/ })).toBeDisabled()
    expect(within(items[0]).getByRole('button', { name: /hacia abajo/ })).toBeEnabled()
    expect(within(items.at(-1)!).getByRole('button', { name: /hacia arriba/ })).toBeEnabled()
    expect(within(items.at(-1)!).getByRole('button', { name: /hacia abajo/ })).toBeDisabled()
  })

  it('persists density, navLayout, accent, and units immediately under their exact keys', async () => {
    renderSettings()

    const densityGroup = screen.getByRole('radiogroup', { name: 'Densidad' })
    await userEvent.click(within(densityGroup).getByRole('radio', { name: 'Compacta' }))
    expect(localStorage.getItem('meteoml.density')).toBe('compact')

    const navGroup = screen.getByRole('radiogroup', { name: 'Distribución de navegación' })
    await userEvent.click(within(navGroup).getByRole('radio', { name: 'Barra superior' }))
    expect(localStorage.getItem(NAV_LAYOUT_KEY)).toBe('topbar')
    expect(document.documentElement.dataset.navLayout).toBe('topbar')

    await userEvent.click(within(navGroup).getByRole('radio', { name: 'Barra compacta' }))
    expect(localStorage.getItem(NAV_LAYOUT_KEY)).toBe('compact')
    expect(document.documentElement.dataset.navLayout).toBe('compact')

    /* No duplicate "Compacta" accessible radio name across Densidad and Distribución. */
    expect(screen.getAllByRole('radio', { name: 'Compacta' })).toHaveLength(1)

    await userEvent.click(screen.getByRole('button', { name: /Voyager/ }))
    expect(localStorage.getItem('meteoml.basemap')).toBe('voyager')

    await userEvent.click(screen.getByRole('button', { name: /Teja/ }))
    expect(localStorage.getItem('meteoml.accent')).toBe('teja')

    await userEvent.click(screen.getByRole('radio', { name: /Imperial/ }))
    expect(localStorage.getItem('meteoml.units')).toBe('imperial')
  })

  it('restores floating windows in one click via dispatchSpatialReset()', async () => {
    writeWindowState('map-inspector', { x: 180, y: 90, minimized: true })
    localStorage.setItem(MAP_STUDIO_STORAGE_KEY, JSON.stringify({ version: 2, x: 180, y: 62 }))
    localStorage.setItem(MAP_SCALEBAR_STORAGE_KEY, JSON.stringify({ version: 1, x: 24, y: 44 }))
    expect(localStorage.getItem(SPATIAL_STORAGE_KEY)).not.toBeNull()

    const listener = vi.fn()
    window.addEventListener(SPATIAL_RESET_EVENT, listener)
    try {
      renderSettings()
      await userEvent.click(screen.getByRole('button', { name: 'Restaurar ventanas flotantes' }))
      expect(localStorage.getItem(SPATIAL_STORAGE_KEY)).toBeNull()
      expect(localStorage.getItem(MAP_STUDIO_STORAGE_KEY)).toBeNull()
      expect(localStorage.getItem(MAP_SCALEBAR_STORAGE_KEY)).toBeNull()
      expect(listener).toHaveBeenCalledTimes(1)
      expect(screen.getByRole('status')).toHaveTextContent('Ventanas flotantes restauradas')
    } finally {
      window.removeEventListener(SPATIAL_RESET_EVENT, listener)
    }
  })

  it('uses canonical widget titles in Panel personal and persists added views', async () => {
    renderSettings()

    const personalHeading = screen.getByRole('heading', { level: 2, name: 'Panel personal' })
    const panel = personalHeading.closest('section')!

    for (const label of ['Ciclo diurno', 'Rosa de los vientos', 'Serie de la estación']) {
      expect(within(panel).getByRole('button', { name: label })).toBeInTheDocument()
    }

    await userEvent.click(within(panel).getByRole('button', { name: 'Ciclo diurno' }))
    await userEvent.click(within(panel).getByRole('button', { name: 'Serie de la estación' }))
    expect(readDashboard().map((widget) => widget.type)).toEqual(['diurnal', 'series'])
  })

  it('keeps plain Spanish copy free of frescura, SLO, completitud, leyenda, and retired what-if jargon', () => {
    const { container } = renderSettings()
    const text = container.textContent ?? ''
    expect(text).not.toMatch(/frescura|\bSLO\b|completitud|whatif|qué pasaría|la leyenda/i)
    expect(text).toContain('la escala de color')

    const estaciones = SETTINGS_TABLES.find((entry) => entry.id === 'estaciones')
    expect(estaciones?.columns.map((col) => col.id)).toEqual([
      'name',
      'temperature',
      'rain',
      'wind',
      'age',
    ])
    expect(estaciones?.columns.find((col) => col.id === 'rain')?.label).toBe('Lluvia prev.')
  })

  it('resets one group through inline confirmation and one toast', async () => {
    renderSettings()

    const densityGroup = screen.getByRole('radiogroup', { name: 'Densidad' })
    await userEvent.click(within(densityGroup).getByRole('radio', { name: 'Compacta' }))
    expect(localStorage.getItem('meteoml.density')).toBe('compact')

    const navGroup = screen.getByRole('radiogroup', { name: 'Distribución de navegación' })
    await userEvent.click(within(navGroup).getByRole('radio', { name: 'Barra superior' }))
    expect(localStorage.getItem(NAV_LAYOUT_KEY)).toBe('topbar')

    const appearance = screen.getByRole('heading', { level: 2, name: 'Apariencia' })
    const panel = appearance.closest('section')
    expect(panel).not.toBeNull()
    await userEvent.click(within(panel!).getByRole('button', { name: 'Restablecer grupo' }))
    await userEvent.click(screen.getByRole('button', { name: 'Sí, restablecer' }))

    expect(localStorage.getItem('meteoml.density')).toBe('comfortable')
    expect(localStorage.getItem(NAV_LAYOUT_KEY)).toBe('sidebar')
    expect(screen.getByRole('status')).toHaveTextContent('Preferencias restablecidas')
  })
})
