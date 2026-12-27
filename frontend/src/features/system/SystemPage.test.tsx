import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import { AppRoutes } from '@/app/routes'
import { SystemPage } from '@/features/system/SystemPage'
import { StationSelectionProvider } from '@/hooks/useStationSelection'

vi.mock('@/features/system/components/ModelsPanel', () => ({
  ModelsPanel: ({ autoCompare }: { autoCompare?: boolean }) => (
    <p>panel modelos{autoCompare ? ' (compare)' : ''}</p>
  ),
}))
vi.mock('@/features/system/components/ObservabilityPanel', () => ({
  ObservabilityPanel: () => <p>panel observabilidad</p>,
}))
vi.mock('@/features/system/components/BenchmarkPanel', () => ({
  BenchmarkPanel: () => <p>panel benchmark</p>,
}))
vi.mock('@/api/queries', () => ({
  useCities: () => ({ data: [] }),
}))

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{location.pathname + location.search}</output>
}

function renderSystem(entry = '/sistema') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <PreferencesProvider>
        <StationSelectionProvider>
          <SystemPage />
          <LocationProbe />
        </StationSelectionProvider>
      </PreferencesProvider>
    </MemoryRouter>,
  )
}

describe('SystemPage 3-tab workbench', () => {
  it('defaults to Modelos and keeps the URL clean', () => {
    renderSystem()
    expect(screen.getByRole('heading', { name: 'Sistema' })).toBeInTheDocument()
    expect(screen.getByText('panel modelos')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Modelos' })).toBeChecked()
    expect(screen.getByTestId('location')).toHaveTextContent('/sistema')
  })

  it('offers exactly three tabs: Modelos, Observabilidad, Benchmark (no Qué pasaría)', () => {
    renderSystem()
    expect(screen.getAllByRole('radio').map((radio) => radio.textContent)).toEqual([
      'Modelos',
      'Observabilidad',
      'Benchmark',
    ])
    expect(screen.queryByRole('radio', { name: 'Qué pasaría' })).toBeNull()
    expect(screen.queryByRole('radio', { name: 'Analítica' })).toBeNull()
  })

  it('reads and lazily resolves Observabilidad and Benchmark from the URL', async () => {
    const { unmount } = renderSystem('/sistema?tab=observabilidad')
    expect(await screen.findByText('panel observabilidad')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Observabilidad' })).toBeChecked()
    unmount()

    renderSystem('/sistema?tab=benchmark')
    expect(await screen.findByText('panel benchmark')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Benchmark' })).toBeChecked()
  })

  it('aliases legacy ?tab=calidad to Observabilidad and ?tab=simulador to Modelos', async () => {
    const { unmount } = renderSystem('/sistema?tab=calidad')
    expect(await screen.findByText('panel observabilidad')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Observabilidad' })).toBeChecked()
    unmount()

    renderSystem('/sistema?tab=simulador')
    expect(screen.getByText('panel modelos')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Modelos' })).toBeChecked()
  })

  it('forwards ?compare=auto to ModelsPanel', () => {
    renderSystem('/sistema?tab=modelos&compare=auto')
    expect(screen.getByText('panel modelos (compare)')).toBeInTheDocument()
  })

  it('switches panel and URL together across eager and lazy tabs', async () => {
    renderSystem()
    await userEvent.click(screen.getByRole('radio', { name: 'Observabilidad' }))
    expect(await screen.findByText('panel observabilidad')).toBeInTheDocument()
    expect(screen.queryByText('panel modelos')).not.toBeInTheDocument()
    expect(screen.getByTestId('location')).toHaveTextContent('/sistema?tab=observabilidad')

    await userEvent.click(screen.getByRole('radio', { name: 'Benchmark' }))
    expect(await screen.findByText('panel benchmark')).toBeInTheDocument()
    expect(screen.getByTestId('location')).toHaveTextContent('/sistema?tab=benchmark')
  })

  it('falls back to Modelos for unknown or retired tabs', () => {
    renderSystem('/sistema?tab=analitica')
    expect(screen.getByText('panel modelos')).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: 'Modelos' })).toBeChecked()
  })

  it('is reachable from the keyboard', async () => {
    renderSystem()
    const modelos = screen.getByRole('radio', { name: 'Modelos' })
    modelos.focus()
    await userEvent.keyboard('{ArrowRight}')
    expect(await screen.findByText('panel observabilidad')).toBeInTheDocument()
    expect(screen.getByTestId('location')).toHaveTextContent('/sistema?tab=observabilidad')
  })
})

describe('legacy paths redirect into Sistema', () => {
  const CASES = [
    ['/benchmark', '/sistema?tab=benchmark', 'panel benchmark'],
    ['/models', '/sistema?tab=modelos', 'panel modelos'],
  ] as const

  for (const [from, to, panel] of CASES) {
    it(`redirects ${from} to ${to}`, async () => {
      render(
        <MemoryRouter initialEntries={[from]}>
          <PreferencesProvider>
            <StationSelectionProvider>
              <AppRoutes />
              <LocationProbe />
            </StationSelectionProvider>
          </PreferencesProvider>
        </MemoryRouter>,
      )
      expect(await screen.findByText(panel)).toBeInTheDocument()
      expect(screen.getByTestId('location')).toHaveTextContent(to)
    })
  }
})
