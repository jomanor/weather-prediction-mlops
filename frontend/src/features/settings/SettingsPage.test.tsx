import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import { SettingsPage } from '@/features/settings/SettingsPage'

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

describe('SettingsPage', () => {
  it('renders every preference group', () => {
    renderSettings()

    for (const title of [
      'Apariencia',
      'Unidades',
      'Movimiento',
      'Mapa',
      'Gráficas',
      'Tablas',
      'Panel personal',
    ]) {
      expect(screen.getByRole('heading', { level: 2, name: title })).toBeInTheDocument()
    }
    /* The shell's quick controls and Ajustes write the same keys. */
    expect(screen.getByRole('radiogroup', { name: 'Tema' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Densidad' })).toBeInTheDocument()
    expect(screen.getByRole('radiogroup', { name: 'Movimiento' })).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'Capas del mapa' })).toBeInTheDocument()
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

  it('persists a change immediately under the exact key', async () => {
    renderSettings()

    await userEvent.click(screen.getByRole('radio', { name: 'Compacta' }))
    expect(localStorage.getItem('meteoml.density')).toBe('compact')

    await userEvent.click(screen.getByRole('button', { name: /Teja/ }))
    expect(localStorage.getItem('meteoml.accent')).toBe('teja')

    await userEvent.click(screen.getByRole('radio', { name: 'Imperial' }))
    expect(localStorage.getItem('meteoml.units')).toBe('imperial')
  })

  it('resets one group through inline confirmation and one toast', async () => {
    renderSettings()

    await userEvent.click(screen.getByRole('radio', { name: 'Compacta' }))
    expect(localStorage.getItem('meteoml.density')).toBe('compact')

    const appearance = screen.getByRole('heading', { level: 2, name: 'Apariencia' })
    const panel = appearance.closest('section')
    expect(panel).not.toBeNull()
    await userEvent.click(within(panel!).getByRole('button', { name: 'Restablecer grupo' }))
    await userEvent.click(screen.getByRole('button', { name: 'Sí, restablecer' }))

    expect(localStorage.getItem('meteoml.density')).toBe('comfortable')
    expect(screen.getByRole('status')).toHaveTextContent('Preferencias restablecidas')
  })
})
