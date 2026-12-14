import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ChartTooltip } from '@/components/charts/ChartTooltip'

const PAYLOAD = [
  { name: 'Temperatura', value: 21.4, color: '#8899aa', dataKey: 'temperature' },
  { name: 'Lluvia', value: 0.2, color: '#334455', dataKey: 'precipitation' },
]

function renderTooltip(active = true) {
  return render(
    <ChartTooltip
      active={active}
      label={1_790_000_000_000}
      title={() => '14:00'}
      payload={PAYLOAD}
      format={(entry) => `${entry.value} ${entry.dataKey === 'precipitation' ? 'mm' : '°C'}`}
    />,
  )
}

describe('ChartTooltip', () => {
  it('renders nothing while inactive', () => {
    const { container } = renderTooltip(false)
    expect(container).toBeEmptyDOMElement()
  })

  it('keeps a fixed column order: hour, then series, then value + unit', () => {
    renderTooltip()

    const tooltip = screen.getByTestId('chart-tooltip')
    expect(tooltip.firstElementChild).toHaveTextContent('14:00')

    const rows = within(tooltip).getAllByRole('listitem')
    expect(rows).toHaveLength(2)
    for (const row of rows) {
      expect(row.className).toContain('grid-cols-[minmax(0,1fr)_auto]')
    }
    expect(rows[0].children[0]).toHaveTextContent('Temperatura')
    expect(rows[0].children[1]).toHaveTextContent('21.4 °C')
    expect(rows[1].children[0]).toHaveTextContent('Lluvia')
    expect(rows[1].children[1]).toHaveTextContent('0.2 mm')
  })

  it('aligns every value with tabular numerals in the same right column', () => {
    renderTooltip()

    const values = screen.getAllByTestId('chart-tooltip-value')
    expect(values).toHaveLength(2)
    for (const value of values) {
      expect(value.className).toContain('nums')
      expect(value.className).toContain('tabular-nums')
      expect(value.className).toContain('text-right')
    }
  })

  it('appears in place with opacity only, never by chasing the pointer', () => {
    renderTooltip()
    const tooltip = screen.getByTestId('chart-tooltip')

    expect(tooltip.className).toContain('transition-opacity')
    expect(tooltip.className).toContain('duration-[var(--motion-fast)]')
    expect(tooltip.className).toContain('starting:opacity-0')
    expect(tooltip.className).not.toMatch(/translate|duration-\[var\(--motion-chart|transition-all/)
  })
})
