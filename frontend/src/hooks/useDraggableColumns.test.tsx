import { act, fireEvent, render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useDraggableColumns } from '@/hooks/useDraggableColumns'
import { useTableColumns } from '@/hooks/useTableColumns'
import { tableStorageKey, type ColumnSpec } from '@/lib/table-columns'

interface DemoRow {
  city: string
  temp: string
  wind: string
}

const SPECS: readonly ColumnSpec<DemoRow>[] = [
  { id: 'city', label: 'Estación', width: 140, min: 90, max: 260, value: (r) => r.city },
  { id: 'temp', label: 'Temp', width: 80, min: 60, max: 180, align: 'right', value: (r) => r.temp },
  { id: 'wind', label: 'Viento', width: 100, min: 70, max: 220, align: 'right', value: (r) => r.wind },
]

const ROWS: readonly DemoRow[] = [
  { city: 'Santa Cruz de Tenerife', temp: '22,4°', wind: '18 km/h NE' },
  { city: 'Madrid', temp: '11,2°', wind: '9 km/h O' },
]

function HookHarness({ onSort }: { onSort?: (id: string) => void }) {
  const tableRef = useRef<HTMLTableElement>(null)
  const table = useTableColumns('hook-test', SPECS)
  const drag = useDraggableColumns({ table, tableRef })

  return (
    <>
      <table ref={tableRef}>
        <colgroup>
          {table.visible.map((col) => (
            <col key={col.id} data-col-id={col.id} style={{ width: col.width }} />
          ))}
        </colgroup>
        <thead>
          <tr>
            {table.visible.map((col) => (
              <th key={col.id} ref={drag.registerHeader(col.id)} {...drag.getHeaderProps(col)}>
                <button type="button" onClick={() => onSort?.(col.id)}>
                  {col.label}
                </button>
                <div {...drag.getResizeHandleProps(col)} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ROWS.map((row) => (
            <tr key={row.city}>
              {table.visible.map((col) => (
                <td key={col.id}>{col.value(row)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div ref={drag.ghostRef} data-testid="ghost">
        {drag.draggingLabel}
      </div>
      <div ref={drag.indicatorRef} data-testid="indicator" />
    </>
  )
}

/** jsdom has no native PointerEvent constructor; attach pointer fields explicitly. */
function dispatchPointer(
  target: EventTarget,
  type: string,
  properties: Record<string, unknown>,
): void {
  const event = new Event(type, { bubbles: true, cancelable: true })
  for (const [key, value] of Object.entries(properties)) {
    Object.defineProperty(event, key, { value, configurable: true })
  }
  act(() => {
    target.dispatchEvent(event)
  })
}

function mockHeaderRects(container: HTMLElement) {
  const headers = Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th'))
  let cursor = 0
  for (const th of headers) {
    const id = th.dataset.colId
    const width = id === 'city' ? 140 : id === 'temp' ? 80 : 100
    const left = cursor
    cursor += width
    th.getBoundingClientRect = () =>
      ({
        left,
        right: left + width,
        top: 0,
        bottom: 32,
        width,
        height: 32,
        x: left,
        y: 0,
        toJSON: () => ({}),
      }) as DOMRect
  }
}

afterEach(() => {
  localStorage.clear()
  document.documentElement.dataset.motion = 'off'
})

describe('useDraggableColumns', () => {
  it('preserves click-to-sort under 6 px hysteresis and reorders columns past 6 px', () => {
    document.documentElement.dataset.motion = 'off'
    const onSort = vi.fn()
    const { container } = render(<HookHarness onSort={onSort} />)
    mockHeaderRects(container)

    /* Small movement (< 6px) must NOT activate drag or suppress sort clicks. */
    const tempBtn = screen.getByRole('button', { name: 'Temp' })
    const tempTh = tempBtn.closest('th') as HTMLTableCellElement
    dispatchPointer(tempTh, 'pointerdown', { button: 0, pointerId: 1, clientX: 180, clientY: 16 })
    dispatchPointer(window, 'pointermove', { pointerId: 1, clientX: 184, clientY: 16 })
    dispatchPointer(window, 'pointerup', { pointerId: 1, clientX: 184, clientY: 16 })
    fireEvent.click(tempBtn)
    expect(onSort).toHaveBeenCalledWith('temp')

    /* Dragging Viento (left 220..320) before Estación (midX 70) reorders and persists. */
    const windTh = screen.getByRole('button', { name: 'Viento' }).closest('th') as HTMLTableCellElement
    dispatchPointer(windTh, 'pointerdown', { button: 0, pointerId: 2, clientX: 260, clientY: 16 })
    dispatchPointer(window, 'pointermove', { pointerId: 2, clientX: 20, clientY: 16 })
    expect(windTh.dataset.dragging).toBe('true')
    expect(screen.getByTestId('ghost').style.opacity).toBe('1')
    expect(screen.getByTestId('indicator').style.opacity).toBe('1')

    dispatchPointer(window, 'pointerup', { pointerId: 2, clientX: 20, clientY: 16 })
    const order = Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)
    expect(order).toEqual(['wind', 'city', 'temp'])
    expect(localStorage.getItem(tableStorageKey('hook-test'))).toContain('"id":"wind"')
  })

  it('mutates <col>.style.width directly on border drag and auto-fits on double-click', () => {
    const { container } = render(<HookHarness />)
    mockHeaderRects(container)

    const sep = screen.getByRole('separator', { name: 'Cambiar ancho de Temp' })
    const col = container.querySelector('col[data-col-id="temp"]') as HTMLTableColElement
    dispatchPointer(sep, 'pointerdown', { button: 0, pointerId: 3, clientX: 220, clientY: 16 })
    dispatchPointer(window, 'pointermove', { pointerId: 3, clientX: 265, clientY: 16 })
    /* Direct DOM write during pointermove (80 + 45 = 125px). */
    expect(col.style.width).toBe('125px')
    dispatchPointer(window, 'pointerup', { pointerId: 3, clientX: 265, clientY: 16 })
    expect(sep).toHaveAttribute('aria-valuenow', '125')

    /* Double-click auto-fits Estación to accommodate "Santa Cruz de Tenerife" within [90, 260]. */
    const citySep = screen.getByRole('separator', { name: 'Cambiar ancho de Estación' })
    fireEvent.doubleClick(citySep)
    const fitted = Number(citySep.getAttribute('aria-valuenow'))
    expect(fitted).toBeGreaterThanOrEqual(140)
    expect(fitted).toBeLessThanOrEqual(260)
  })

  it('sets tabIndex=0 on headers, supports Alt+ArrowLeft/Right from both <th> and child sort buttons with preventDefault(), and Escape drag cancel', () => {
    document.documentElement.dataset.motion = 'off'
    const { container } = render(<HookHarness />)
    mockHeaderRects(container)

    const tempBtn = screen.getByRole('button', { name: 'Temp' })
    const tempTh = tempBtn.closest('th') as HTMLTableCellElement
    expect(tempTh).toHaveAttribute('tabindex', '0')

    /* Reorder when focus is on the child sort <button> inside <th>, blocking browser Back navigation. */
    act(() => {
      tempBtn.focus()
    })
    const leftFromChild = new KeyboardEvent('keydown', {
      key: 'ArrowLeft',
      altKey: true,
      bubbles: true,
      cancelable: true,
    })
    act(() => {
      tempBtn.dispatchEvent(leftFromChild)
    })
    expect(leftFromChild.defaultPrevented).toBe(true)
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'temp',
      'city',
      'wind',
    ])
    /* Focus stays on the moved button after DOM reorder so consecutive Alt+Arrow presses keep working. */
    expect(tempBtn).toHaveFocus()

    /* At the leftmost edge, Alt+ArrowLeft STILL calls preventDefault() so Chrome never navigates Back. */
    const edgeLeft = new KeyboardEvent('keydown', {
      key: 'ArrowLeft',
      altKey: true,
      bubbles: true,
      cancelable: true,
    })
    act(() => {
      tempBtn.dispatchEvent(edgeLeft)
    })
    expect(edgeLeft.defaultPrevented).toBe(true)
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'temp',
      'city',
      'wind',
    ])

    /* Reorder directly from focused <th> with Alt+ArrowRight. */
    act(() => {
      tempTh.focus()
    })
    const rightFromTh = new KeyboardEvent('keydown', {
      key: 'ArrowRight',
      altKey: true,
      bubbles: true,
      cancelable: true,
    })
    act(() => {
      tempTh.dispatchEvent(rightFromTh)
    })
    expect(rightFromTh.defaultPrevented).toBe(true)
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'city',
      'temp',
      'wind',
    ])

    /* Move back so existing drag-cancel assertion starts from ['temp', 'city', 'wind']. */
    fireEvent.keyDown(tempTh, { key: 'ArrowLeft', altKey: true })
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'temp',
      'city',
      'wind',
    ])

    /* Start dragging Wind and cancel with Escape -> order remains unchanged. */
    mockHeaderRects(container)
    const windTh = screen.getByRole('button', { name: 'Viento' }).closest('th') as HTMLTableCellElement
    dispatchPointer(windTh, 'pointerdown', { button: 0, pointerId: 4, clientX: 260, clientY: 16 })
    dispatchPointer(window, 'pointermove', { pointerId: 4, clientX: 20, clientY: 16 })
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(Array.from(container.querySelectorAll<HTMLTableCellElement>('thead th')).map((th) => th.dataset.colId)).toEqual([
      'temp',
      'city',
      'wind',
    ])
  })
})
