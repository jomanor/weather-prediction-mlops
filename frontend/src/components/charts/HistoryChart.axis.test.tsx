import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { EdgeAwareTick } from '@/components/charts/EdgeAwareTick'
import { readChartPalette } from '@/lib/chart-theme'

const TS = new Date('2026-12-13T03:00:00Z').getTime()
const PALETTE = readChartPalette(true)

function anchor(index: number, visibleTicksCount: number): string | null {
  const { container } = render(
    <svg>
      <EdgeAwareTick
        x={100}
        y={0}
        payload={{ value: TS }}
        index={index}
        visibleTicksCount={visibleTicksCount}
        palette={PALETTE}
      />
    </svg>,
  )
  return container.querySelector('text')?.getAttribute('text-anchor') ?? null
}

describe('EdgeAwareTick', () => {
  it('anchors the first and last labels so neither is clipped', () => {
    /* Recharts centres ticks; the last label of a 48 h window overflowed the SVG. */
    expect(anchor(0, 3)).toBe('start')
    expect(anchor(1, 3)).toBe('middle')
    expect(anchor(2, 3)).toBe('end')
  })

  it('uses the tick formatter of the chart', () => {
    const { container } = render(
      <svg>
        <EdgeAwareTick
          x={100}
          y={0}
          payload={{ value: TS }}
          index={1}
          visibleTicksCount={3}
          palette={PALETTE}
        />
      </svg>,
    )
    /* Local time: the chart reads in the viewer's zone like every other date. */
    expect(container.querySelector('text')?.textContent).toMatch(/^\d{2}\/\d{2} \d{2}:\d{2}$/)
  })
})
