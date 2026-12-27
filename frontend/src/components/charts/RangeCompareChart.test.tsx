import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'

import { PreferencesProvider } from '@/app/preferences'
import {
  RangeCompareChart,
  type RangeCompareRowInput,
} from '@/components/charts/RangeCompareChart'

const ROWS: RangeCompareRowInput[] = [
  {
    city: 'Madrid',
    minTemp: 8.2,
    currentTemp: 19.4,
    maxTemp: 22.1,
    windSpeed: 12.0,
    precipitation: 0,
    rainProbability: 0.05,
    weatherCode: 1,
    isDay: 1,
  },
  {
    city: 'Sevilla',
    minTemp: 11.4,
    currentTemp: 23.2,
    maxTemp: 26.8,
    windSpeed: 9.5,
    precipitation: 0,
    rainProbability: 0.15,
    weatherCode: 0,
    isDay: 1,
  },
  {
    city: 'Bilbao',
    minTemp: 9.8,
    currentTemp: 15.1,
    maxTemp: 17.4,
    windSpeed: 21.0,
    precipitation: 1.2,
    rainProbability: 0.62,
    weatherCode: 61,
    isDay: 1,
  },
]

function InteractiveCompare() {
  const [selected, setSelected] = useState(['Madrid', 'Sevilla', 'Bilbao'])
  const allCities = ['Madrid', 'Sevilla', 'Bilbao', 'Barcelona', 'Valencia']
  const visibleRows = ROWS.filter((row) => selected.includes(row.city))
  return (
    <PreferencesProvider>
      <RangeCompareChart
        rows={visibleRows}
        availableCities={allCities}
        selectedCities={selected}
        onSelectedCitiesChange={setSelected}
      />
    </PreferencesProvider>
  )
}

beforeEach(() => {
  localStorage.clear()
})

describe('RangeCompareChart', () => {
  it('renders aligned shared-scale temperature bars, live rain %, wind, sort toggle, and station picker', async () => {
    render(<InteractiveCompare />)

    const list = screen.getByRole('list', { name: 'Rangos térmicos comparativos' })
    const buttons = within(list).getAllByRole('button')
    /* Default sort is Actual descending: Sevilla (23.2), Madrid (19.4), Bilbao (15.1). */
    expect(buttons.map((b) => b.textContent)).toEqual([
      expect.stringContaining('Sevilla'),
      expect.stringContaining('Madrid'),
      expect.stringContaining('Bilbao'),
    ])
    expect(within(list).getByText('62%')).toBeInTheDocument()

    /* Click Bilbao row -> updates interactive readout bar. */
    await userEvent.click(buttons[2])
    const readout = screen.getByTestId('range-bars-readout')
    expect(readout).toHaveTextContent('Bilbao')
    expect(readout).toHaveTextContent('Prob. lluvia 62%')
    expect(readout).toHaveTextContent('21,0 km/h')

    /* Sort by Mínima -> Madrid (8.2) rises to the top. */
    await userEvent.click(screen.getByRole('button', { name: 'Mínima' }))
    const afterSort = within(list).getAllByRole('button')
    expect(afterSort[0].textContent).toContain('Madrid')

    /* Picker enforces >= 2 cities guard. */
    await userEvent.click(screen.getByRole('button', { name: /Elegir estaciones/ }))
    await userEvent.click(screen.getByRole('button', { name: 'Bilbao' }))
    await userEvent.click(screen.getByRole('button', { name: 'Madrid' }))
    expect(screen.getByText(/Elige al menos 2 estaciones/)).toBeInTheDocument()
  })

  it('converts range bars and wind badges to °F / mph under imperial units', () => {
    localStorage.setItem('meteoml.units', 'imperial')
    render(
      <PreferencesProvider>
        <RangeCompareChart rows={ROWS} />
      </PreferencesProvider>,
    )

    expect(screen.getByText(/Escala compartida \(°F\)/)).toBeInTheDocument()
    const readout = screen.getByTestId('range-bars-readout')
    expect(readout.textContent).toContain('mph')
    expect(readout.textContent).not.toContain('km/h')
  })

  it('gives the Viento column w-20 and whitespace-nowrap so wind speeds never wrap onto two lines', () => {
    render(
      <PreferencesProvider>
        <RangeCompareChart rows={ROWS} />
      </PreferencesProvider>,
    )

    const windHeader = screen.getByText('Viento')
    expect(windHeader.className).toContain('w-20')
    expect(windHeader.className).toContain('whitespace-nowrap')

    const list = screen.getByRole('list', { name: 'Rangos térmicos comparativos' })
    const windCell = within(list).getByText('21,0 km/h')
    expect(windCell.className).toContain('w-20')
    expect(windCell.className).toContain('whitespace-nowrap')
  })
})
