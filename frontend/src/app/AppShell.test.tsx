import { readFileSync } from 'node:fs'
import path from 'node:path'

import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { AppShell } from '@/app/AppShell'
import { PreferencesProvider } from '@/app/preferences'
import { SettingsPage } from '@/features/settings/SettingsPage'

vi.mock('@/api/queries', () => ({
  useCities: () => ({ data: [{ name: 'Madrid' }], isLoading: false }),
}))

function renderShell(child: React.ReactNode = <p>contenido</p>, initialPath = '/') {
  return render(
    <PreferencesProvider>
      <MemoryRouter initialEntries={[initialPath]}>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={child} />
            <Route path="ajustes" element={<SettingsPage />} />
          </Route>
        </Routes>
      </MemoryRouter>
    </PreferencesProvider>,
  )
}

afterEach(() => {
  localStorage.clear()
})

/**
 * Finding 19: the shell mounted `StationSearch` twice — once for the phone row
 * and once for the desktop bar — so the results list id was duplicated and two
 * global `/` listeners were live. One mount, and CSS decides where it sits.
 */
describe('AppShell', () => {
  it('mounts the station search exactly once', () => {
    const { container } = renderShell()

    expect(screen.getAllByRole('combobox', { name: 'Buscar estación' })).toHaveLength(1)
    expect(container.querySelectorAll('[aria-controls="station-search-results"]')).toHaveLength(1)
    /* One theme group in the shell; unit configuration lives solely in /ajustes. */
    expect(screen.getAllByRole('radiogroup', { name: 'Tema' })).toHaveLength(1)
    expect(screen.queryByRole('radiogroup', { name: 'Unidades' })).toBeNull()
  })

  it('mounts the draggable ? keyboard shortcuts cheatsheet from the shell', () => {
    renderShell()
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Atajos de teclado' }))
    expect(screen.getByRole('dialog', { name: 'Atajos de teclado' })).toBeInTheDocument()

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()
  })

  it('keeps the five top-level destinations including Mi panel and the content', () => {
    renderShell()

    const nav = screen.getByRole('navigation', { name: 'Secciones' })
    expect(nav).toBeInTheDocument()
    expect(screen.getByText('contenido')).toBeInTheDocument()
    for (const label of ['Resumen', 'Estación', 'Sistema', 'Mi panel', 'Ajustes']) {
      expect(screen.getAllByRole('link', { name: label })).toHaveLength(1)
    }
  })

  it('keeps the brand area pure and groups desktop navigation distribution with ThemeToggle in the utility zone', () => {
    const { container } = renderShell()
    const aside = container.querySelector('aside') as HTMLElement
    const brandLink = within(aside).getByRole('link', { name: 'MeteoML, inicio' })
    const brandWrap = brandLink.parentElement as HTMLElement

    /* Brand slot stays 100% pure: only the brand NavLink, never layout buttons or dividers. */
    expect(brandWrap.children).toHaveLength(1)
    expect(within(brandWrap).queryByRole('button')).toBeNull()

    expect(aside.dataset.navLayout).toBe('sidebar')
    expect(aside.className).toContain('lg:w-60')

    /* In sidebar mode, the 3-icon layout Segmented sits in the utility footer alongside ThemeToggle. */
    const shellLayoutGroup = within(aside).getByRole('radiogroup', {
      name: 'Distribución del menú',
    })
    const themeGroup = within(aside).getByRole('radiogroup', { name: 'Tema' })
    expect(shellLayoutGroup.parentElement).toBe(themeGroup.parentElement)
    expect(shellLayoutGroup.dataset.navLayoutToggle).toBe('true')
    expect(shellLayoutGroup.className).toContain('hidden')
    expect(shellLayoutGroup.className).toContain('lg:inline-flex')

    /* Direct 1-click switch from Barra lateral -> Barra superior. */
    fireEvent.click(within(shellLayoutGroup).getByRole('radio', { name: 'Distribución: Barra superior' }))
    expect(aside.dataset.navLayout).toBe('topbar')
    expect(aside.className).toContain('lg:sticky')
    expect(aside.className).toContain('lg:h-14')
    expect(localStorage.getItem('meteoml.navLayout')).toBe('topbar')
    expect(document.documentElement.dataset.navLayout).toBe('topbar')
    expect(brandWrap.children).toHaveLength(1)

    /* Direct 1-click switch from Barra superior -> Barra lateral (no 2-click cycle required). */
    fireEvent.click(within(shellLayoutGroup).getByRole('radio', { name: 'Distribución: Barra lateral' }))
    expect(aside.dataset.navLayout).toBe('sidebar')
    expect(localStorage.getItem('meteoml.navLayout')).toBe('sidebar')

    /* Direct 1-click switch to Barra compacta. */
    fireEvent.click(within(shellLayoutGroup).getByRole('radio', { name: 'Distribución: Barra compacta' }))
    expect(aside.dataset.navLayout).toBe('compact')
    expect(aside.className).toContain('lg:w-16')
    expect(localStorage.getItem('meteoml.navLayout')).toBe('compact')
    expect(document.documentElement.dataset.navLayout).toBe('compact')
    expect(brandWrap.children).toHaveLength(1)

    /* In desktop Barra compacta (w-16), the Ctrl K / ⌘K hint hides at lg so it never collides with <Search />,
       and the utility footer stacks the compact expand button above the vertical ThemeToggle. */
    const kbdWrap = aside.querySelector('kbd')?.parentElement
    expect(kbdWrap?.className).toContain('lg:hidden')
    expect(within(aside).getByRole('radiogroup', { name: 'Tema' }).className).toContain('lg:flex-col')

    const expandBtn = within(aside).getByRole('button', {
      name: /Distribución: Barra compacta\. Cambiar a Barra lateral/,
    })
    expect(expandBtn.dataset.navLayoutToggle).toBe('true')
    expect(expandBtn.parentElement).toBe(themeGroup.parentElement)
    fireEvent.click(expandBtn)
    expect(aside.dataset.navLayout).toBe('sidebar')
    expect(localStorage.getItem('meteoml.navLayout')).toBe('sidebar')
    expect(document.documentElement.dataset.navLayout).toBe('sidebar')
    expect(within(aside).getByRole('radiogroup', { name: 'Tema' }).className).not.toContain(
      'lg:flex-col',
    )
  })

  it('places tablet controls in column 3 (md:col-start-3) so ThemeToggle never overlaps StationSearch', () => {
    const { container } = renderShell()
    const aside = container.querySelector('aside') as HTMLElement
    const themeGroup = within(aside).getByRole('radiogroup', { name: 'Tema' })
    const controlsWrap = themeGroup.parentElement as HTMLElement
    const searchInput = within(aside).getByRole('combobox', { name: 'Buscar estación' })
    const searchWrap = searchInput.closest('aside > div') as HTMLElement

    expect(controlsWrap.className).toContain('md:col-start-3')
    expect(searchWrap.className).toContain('md:col-start-2')
  })

  it('keeps the shell layout toggle, /ajustes segmented control, and Cmd+K commands 100% synced', () => {
    const { container } = renderShell(<p>contenido</p>, '/ajustes')
    const aside = container.querySelector('aside') as HTMLElement
    const navGroup = screen.getByRole('radiogroup', { name: 'Distribución de navegación' })

    /* Switch from /ajustes -> shell segmented control updates immediately. */
    fireEvent.click(within(navGroup).getByRole('radio', { name: 'Barra superior' }))
    expect(aside.dataset.navLayout).toBe('topbar')
    const shellLayoutGroup = within(aside).getByRole('radiogroup', {
      name: 'Distribución del menú',
    })
    expect(
      within(shellLayoutGroup).getByRole('radio', { name: 'Distribución: Barra superior' }),
    ).toHaveAttribute('aria-checked', 'true')

    /* Switch from shell segmented control -> /ajustes radio selection updates immediately. */
    fireEvent.click(
      within(shellLayoutGroup).getByRole('radio', { name: 'Distribución: Barra compacta' }),
    )
    expect(aside.dataset.navLayout).toBe('compact')
    expect(within(navGroup).getByRole('radio', { name: 'Barra compacta' })).toHaveAttribute(
      'aria-checked',
      'true',
    )

    /* Switch from StationSearch command palette -> both shell and /ajustes sync back to sidebar. */
    const input = within(aside).getByRole('combobox', { name: 'Buscar estación' })
    fireEvent.click(input)
    fireEvent.change(input, { target: { value: 'barra lateral' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(aside.dataset.navLayout).toBe('sidebar')
    expect(within(navGroup).getByRole('radio', { name: 'Barra lateral' })).toHaveAttribute(
      'aria-checked',
      'true',
    )
  })

  it('marks the current destination with aria-current=page', () => {
    renderShell()

    expect(screen.getByRole('link', { name: 'Resumen' })).toHaveAttribute(
      'aria-current',
      'page',
    )
    expect(screen.getByRole('link', { name: 'Ajustes' })).not.toHaveAttribute('aria-current')
  })

  it('uses min-h-dvh, w-60 desktop rail, aligned footer and isolates route errors', () => {
    const consoleSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
    function CrashingRoute(): React.ReactNode {
      throw new Error('render crash')
    }

    try {
      const { container } = renderShell(<CrashingRoute />)
      expect(container.querySelector('.min-h-screen')).toBeNull()
      expect(container.querySelector('.min-h-dvh')).not.toBeNull()
      expect(container.querySelector('aside')?.className).toContain('lg:w-60')
      expect(container.querySelector('footer > div')?.className).toContain('max-w-[90rem]')
      expect(screen.getByText('Error al mostrar esta vista')).toBeInTheDocument()
      /* Navigation shell stays operable even when the active route crashes. */
      expect(screen.getByRole('navigation', { name: 'Secciones' })).toBeInTheDocument()
    } finally {
      consoleSpy.mockRestore()
    }
  })

  it('keeps .map-workspace full-bleed, .route-enter without persistent transform fill, and desktop topbar/rail nav indicators intact', () => {
    const css = readFileSync(path.join(process.cwd(), 'src/styles/index.css'), 'utf8')
    expect(css).not.toContain('--map-layers-w')
    expect(css).toMatch(/\.map-workspace\s*\{[^}]*display:\s*block;/)
    expect(css).toMatch(/\.route-enter\s*\{[^}]*animation:\s*route-in[^;]*backwards;/)
    expect(css).not.toMatch(/\.route-enter\s*\{[^}]*both;/)
    /* Topbar active bottom underline must apply at desktop widths (never gated behind max-width: 1279px),
       and vertical rail indicator activates at lg (1024px) with right: auto. */
    expect(css).not.toMatch(/@media\s*\(max-width:\s*1279px\)/)
    expect(css).toMatch(/@media\s*\(min-width:\s*1024px\)\s*\{\s*\.nav-indicator--rail::after\s*\{[^}]*right:\s*auto;/)
  })
})
