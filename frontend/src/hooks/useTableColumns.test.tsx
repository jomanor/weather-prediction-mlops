import { act, render } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { useTableColumns, type TableColumns } from '@/hooks/useTableColumns'
import type { ColumnSpec } from '@/lib/table-columns'

interface Row {
  temperature: number
}

function column(id: string, label: string, unit: string): ColumnSpec<Row> {
  return { id, label, width: 96, value: (row) => `${row.temperature} ${unit}` }
}

/* A unit switch rebuilds every spec, including the filter's value formatter. */
const METRIC: readonly ColumnSpec<Row>[] = [
  column('name', 'Estación', '°C'),
  column('temperature', 'Temp', '°C'),
]
const IMPERIAL: readonly ColumnSpec<Row>[] = [
  column('name', 'Estación', '°F'),
  column('temperature', 'Temp', '°F'),
]

let captured: TableColumns<Row> | null = null

function Probe({ specs }: { specs: readonly ColumnSpec<Row>[] }) {
  captured = useTableColumns('probe', specs)
  return null
}

describe('useTableColumns', () => {
  /* The hook persists a custom layout under one key for the whole suite; without
     this reset a test inherits another test's hidden columns. */
  beforeEach(() => localStorage.clear())

  it('keeps a saved layout but refreshes its value formatters when specs change', () => {
    const { rerender } = render(<Probe specs={METRIC} />)
    act(() => captured!.toggle('name'))
    expect(captured!.isVisible('name')).toBe(false)

    rerender(<Probe specs={IMPERIAL} />)

    const temperature = captured!.columns.find((item) => item.id === 'temperature')!
    expect(temperature.value({ temperature: 70 })).toBe('70 °F')
    /* The user's choice survives the refresh. */
    expect(captured!.isVisible('name')).toBe(false)
    expect(captured!.columns.map((item) => item.id)).toEqual(['name', 'temperature'])
  })

  it('reports no active filter once the only filtered column is hidden', () => {
    render(<Probe specs={METRIC} />)

    act(() => captured!.setFilter('temperature', '21'))
    expect(captured!.filtersActive).toBe(true)

    /* `filterRows` skips a hidden column's filter, so the table shows every row
       again; the indicator must agree with the rows, not with the stored map. */
    act(() => captured!.toggle('temperature'))
    expect(captured!.filtersActive).toBe(false)
  })

  it('keeps reporting an active filter while its column stays visible', () => {
    render(<Probe specs={METRIC} />)

    act(() => captured!.setFilter('name', 'Madrid'))
    expect(captured!.filtersActive).toBe(true)

    act(() => captured!.toggle('temperature'))
    expect(captured!.filtersActive).toBe(true)
  })

  it('drops a column the new spec set no longer renders', () => {
    const { rerender } = render(<Probe specs={METRIC} />)
    act(() => captured!.toggle('temperature'))

    rerender(<Probe specs={[METRIC[0]]} />)

    expect(captured!.columns.map((item) => item.id)).toEqual(['name'])
  })
})
