import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'

import type { City, DiurnalCell } from '@/api/schemas'
import { PreferencesProvider } from '@/app/preferences'
import { DiurnalHeatmap } from '@/components/charts/DiurnalHeatmap'

const CELLS: DiurnalCell[] = [
  { city: 'Madrid', hour: 0, tmean: 10.0, n: 45 },
  { city: 'Madrid', hour: 15, tmean: 25.0, n: 48 },
  { city: 'Madrid', hour: 23, tmean: 14.5, n: 42 },
  { city: 'Bilbao', hour: 0, tmean: 8.0, n: 30 },
  { city: 'Bilbao', hour: 23, tmean: 11.2, n: 29 },
]

const REGISTRY: City[] = [
  { name: 'Madrid', latitude: 40.42, longitude: -3.7 },
  { name: 'Bilbao', latitude: 43.26, longitude: -2.93 },
  { name: 'Barcelona', latitude: 41.39, longitude: 2.17 },
  { name: 'Sevilla', latitude: 37.39, longitude: -5.98 },
]

function renderHeatmap(cells: readonly DiurnalCell[] = CELLS) {
  return render(
    <PreferencesProvider>
      <DiurnalHeatmap cells={cells} />
    </PreferencesProvider>,
  )
}

function InteractiveHeatmap({ cells }: { cells: readonly DiurnalCell[] }) {
  const [selected, setSelected] = useState<string[]>(['Madrid', 'Bilbao'])
  return (
    <PreferencesProvider>
      <DiurnalHeatmap
        cells={cells}
        selectedCities={selected}
        onSelectedCitiesChange={setSelected}
        cityRegistry={REGISTRY}
      />
    </PreferencesProvider>
  )
}

beforeEach(() => {
  localStorage.clear()
})

describe('DiurnalHeatmap', () => {
  it('renders all 24 hours inside a bounded min-w-0 scrollable region without clipping hours 21-23', () => {
    const { container } = renderHeatmap()

    expect(container.firstElementChild?.className).toContain('min-w-0')
    const region = screen.getByRole('region', { name: /Tabla de ciclo diurno/ })
    expect(region.className).toContain('overflow-x-auto')
    expect(region.className).toContain('min-w-0')
    const table = region.querySelector('table')
    expect(table?.className).toContain('w-full')
    expect(table?.className).toContain('table-fixed')
    expect(table?.className).not.toContain('min-w-[')

    /* All 24 local hours exist as labelled columns, including 21:00..23:00. */
    for (const hour of ['00:00', '15:00', '21:00', '22:00', '23:00']) {
      expect(screen.getByRole('columnheader', { name: hour })).toBeInTheDocument()
    }
    expect(screen.getAllByRole('rowheader').map((el) => el.textContent)).toEqual([
      'Madrid',
      'Bilbao',
    ])
    /* Diurnal amplitude Δ día/noche badges render per row (25 - 10 = 15,0°). */
    expect(screen.getByText('Δ 15,0°')).toBeInTheDocument()
    expect(screen.getByText('Δ 3,2°')).toBeInTheDocument()
  })

  it('converts legend range, active cell readout, and Δ amplitude to °F under imperial units (no hardcoded °C)', async () => {
    localStorage.setItem('meteoml.units', 'imperial')
    renderHeatmap()

    /* 8.0 °C = 46.4 °F, 25.0 °C = 77.0 °F; Δ 15.0 °C = 27.0 °F (never +32!) */
    expect(screen.getByText(/rango 46,4 a 77,0 °F/)).toBeInTheDocument()
    expect(screen.getByText('Δ 27,0°')).toBeInTheDocument()
    expect(screen.queryByText(/°C/)).not.toBeInTheDocument()

    const cell = screen.getByRole('button', { name: 'Madrid 15:00, 77,0 °F' })
    await userEvent.click(cell)

    const readout = screen.getByTestId('diurnal-readout')
    expect(within(readout).getByText('Madrid')).toBeInTheDocument()
    expect(within(readout).getByText('15:00')).toBeInTheDocument()
    expect(within(readout).getByText('77,0 °F')).toBeInTheDocument()
    expect(within(readout).getByText('n = 48')).toBeInTheDocument()
  })

  it('updates the interactive readout on tap and supports keyboard arrow navigation with one tab stop', async () => {
    renderHeatmap()

    const firstCell = screen.getByRole('button', { name: 'Madrid 00:00, 10,0 °C' })
    const secondCell = screen.getByRole('button', { name: 'Madrid 01:00, sin datos' })
    const bilbaoFirst = screen.getByRole('button', { name: 'Bilbao 00:00, 8,0 °C' })

    expect(firstCell).toHaveAttribute('tabindex', '0')
    expect(secondCell).toHaveAttribute('tabindex', '-1')

    await userEvent.tab()
    expect(firstCell).toHaveFocus()
    expect(screen.getByTestId('diurnal-readout')).toHaveTextContent('Madrid')
    expect(screen.getByTestId('diurnal-readout')).toHaveTextContent('10,0 °C')

    await userEvent.keyboard('{ArrowRight}')
    expect(secondCell).toHaveFocus()
    expect(screen.getByTestId('diurnal-readout')).toHaveTextContent('Sin datos')

    await userEvent.keyboard('{ArrowLeft}{ArrowDown}')
    expect(bilbaoFirst).toHaveFocus()
    expect(screen.getByTestId('diurnal-readout')).toHaveTextContent('Bilbao')
    expect(screen.getByTestId('diurnal-readout')).toHaveTextContent('8,0 °C')

    /* Clicking pins the cell so touch users keep reading after lifting their finger. */
    await userEvent.click(bilbaoFirst)
    expect(bilbaoFirst).toHaveAttribute('aria-pressed', 'true')
  })

  it('supports Spanish geographic presets, city chip toggles, sort modes, and empty-region guard', async () => {
    const richCells: DiurnalCell[] = [
      ...CELLS,
      { city: 'Barcelona', hour: 6, tmean: 16.0, n: 20 },
      { city: 'Barcelona', hour: 15, tmean: 22.0, n: 20 },
      { city: 'Sevilla', hour: 6, tmean: 12.0, n: 20 },
      { city: 'Sevilla', hour: 16, tmean: 31.0, n: 20 },
    ]
    render(<InteractiveHeatmap cells={richCells} />)

    /* Empty Canarias preset is disabled so clicking it never wipes the heatmap. */
    expect(screen.getByRole('button', { name: 'Canarias (0)' })).toBeDisabled()

    /* Click Sur preset -> filters table strictly to Sevilla. */
    await userEvent.click(screen.getByRole('button', { name: 'Sur' }))
    expect(screen.getAllByRole('rowheader').map((el) => el.textContent)).toEqual(['Sevilla'])

    /* Click Todas -> shows all 4 cities and sort by Δ día/noche puts Sevilla (Δ 19°) first. */
    await userEvent.click(screen.getByRole('button', { name: 'Todas' }))
    expect(screen.getAllByRole('rowheader')).toHaveLength(4)

    await userEvent.click(screen.getByRole('button', { name: 'Δ día/noche' }))
    expect(screen.getAllByRole('rowheader').map((el) => el.textContent)).toEqual([
      'Sevilla',
      'Madrid',
      'Barcelona',
      'Bilbao',
    ])

    /* Expand individual city chips and toggle Barcelona off. */
    await userEvent.click(screen.getByRole('button', { name: /Elegir ciudades/ }))
    await userEvent.click(screen.getByRole('button', { name: 'Barcelona' }))
    expect(screen.getAllByRole('rowheader').map((el) => el.textContent)).not.toContain('Barcelona')
  })

  it('returns null when there are no cells', () => {
    const { container } = renderHeatmap([])
    expect(container).toBeEmptyDOMElement()
  })
})
