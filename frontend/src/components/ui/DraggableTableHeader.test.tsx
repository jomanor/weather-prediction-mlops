import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useRef, useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { DraggableColGroup, DraggableTableHeader } from '@/components/ui/DraggableTableHeader'
import { useTableColumns } from '@/hooks/useTableColumns'
import type { ColumnSpec } from '@/lib/table-columns'

interface Row {
  name: string
  score: number
}

const SPECS: readonly ColumnSpec<Row>[] = [
  { id: 'name', label: 'Modelo', width: 150, min: 100, max: 280, value: (row) => row.name },
  {
    id: 'score',
    label: 'Skill',
    width: 90,
    min: 64,
    max: 180,
    align: 'right',
    value: (row) => String(row.score),
  },
]

function TableHarness() {
  const tableRef = useRef<HTMLTableElement>(null)
  const table = useTableColumns('header-component-test', SPECS)
  const [sortedBy, setSortedBy] = useState<string>('none')

  return (
    <div>
      <output data-testid="sorted">{sortedBy}</output>
      <table ref={tableRef}>
        <DraggableColGroup columns={table.visible} />
        <thead>
          <DraggableTableHeader
            table={table}
            tableRef={tableRef}
            renderHeader={(column) => (
              <button type="button" onClick={() => setSortedBy(column.id)}>
                {column.label}
              </button>
            )}
          />
        </thead>
        <tbody>
          <tr>
            {table.visible.map((col) => (
              <td key={col.id}>{col.value({ name: 'HistGradientBoosting', score: 0.54 })}</td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  )
}

afterEach(() => {
  localStorage.clear()
  document.documentElement.dataset.motion = 'off'
})

describe('DraggableTableHeader', () => {
  it('renders valid <th> cells, preserves sort clicks, keyboard resizes, and offers right-click context actions', async () => {
    const { container } = render(<TableHarness />)

    /* Click-to-sort passes through untouched. */
    await userEvent.click(screen.getByRole('button', { name: 'Skill' }))
    expect(screen.getByTestId('sorted')).toHaveTextContent('score')

    /* Keyboard ArrowRight on separator widens column by 10 px. */
    const separator = screen.getByRole('separator', { name: 'Cambiar ancho de Skill' })
    separator.focus()
    fireEvent.keyDown(separator, { key: 'ArrowRight' })
    expect(separator).toHaveAttribute('aria-valuenow', '100')

    /* Alt+ArrowLeft reorders Skill before Modelo. */
    const skillTh = screen.getByRole('button', { name: 'Skill' }).closest('th') as HTMLTableCellElement
    fireEvent.keyDown(skillTh, { key: 'ArrowLeft', altKey: true })
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'score',
      'name',
    ])

    /* Right-clicking a header offers Hide & Reset inline without leaving the table. */
    fireEvent.contextMenu(skillTh, { clientX: 80, clientY: 40 })
    const hideItem = screen.getByRole('menuitem', { name: 'Ocultar columna' })
    await userEvent.click(hideItem)
    expect(container.querySelectorAll<HTMLTableCellElement>('thead th')).toHaveLength(1)

    const remainingTh = container.querySelector('thead th') as HTMLTableCellElement
    fireEvent.contextMenu(remainingTh, { clientX: 80, clientY: 40 })
    await userEvent.click(screen.getByRole('menuitem', { name: 'Restablecer columnas' }))
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'name',
      'score',
    ])

    /* Last column resize handle sits flush at right-0 (never -right-[5px]) so tables never spawn a 5px horizontal scrollbar. */
    const separators = screen.getAllByRole('separator')
    expect(separators[0].className).toContain('-right-[5px]')
    expect(separators.at(-1)!.className).toContain('right-0')
    expect(separators.at(-1)!.className).not.toContain('-right-[5px]')
  })

  it('distributes leading, data, and trailing widths as percentages summing to 100% in percent mode', () => {
    const columns = SPECS.map((spec) => ({ ...spec, visible: true }))
    const { container } = render(
      <table>
        <DraggableColGroup
          columns={columns}
          leadingWidths={[32]}
          trailingWidths={[28]}
          mode="percent"
        />
      </table>,
    )

    const cols = Array.from(container.querySelectorAll<HTMLTableColElement>('colgroup col'))
    expect(cols).toHaveLength(4)

    /* Every <col> uses % (never mixed px + 100% that overflows by 32 px). */
    const widths = cols.map((col) => {
      expect(col.style.width).toMatch(/%$/)
      return Number.parseFloat(col.style.width)
    })
    const totalPct = widths.reduce((sum, value) => sum + value, 0)
    expect(totalPct).toBeCloseTo(100, 5)
    expect(widths[0]).toBeCloseTo((32 / 300) * 100, 4)
    expect(widths[1]).toBeCloseTo((150 / 300) * 100, 4)
    expect(widths[2]).toBeCloseTo((90 / 300) * 100, 4)
    expect(widths[3]).toBeCloseTo((28 / 300) * 100, 4)
  })
})
