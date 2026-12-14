import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, useLocation } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { StationSearch } from '@/components/shell/StationSearch'

vi.mock('@/api/queries', () => ({
  useCities: () => ({ data: [{ name: 'Madrid' }, { name: 'Sevilla' }], isLoading: false }),
}))

function LocationProbe() {
  const location = useLocation()
  return <output data-testid="location">{location.pathname + location.search}</output>
}

function renderSearch(entry = '/benchmark?range=48') {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <StationSearch />
      <LocationProbe />
    </MemoryRouter>,
  )
}

describe('StationSearch', () => {
  it('keeps the surface params when a station is chosen', async () => {
    renderSearch()
    await userEvent.click(screen.getByRole('combobox', { name: 'Buscar estación' }))
    await userEvent.click(screen.getByRole('button', { name: 'Madrid' }))
    expect(screen.getByTestId('location')).toHaveTextContent('/stations?range=48&city=Madrid')
  })

  it('ignores the / shortcut with modifiers and inside editable fields', () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    fireEvent.keyDown(document.body, { key: '/', ctrlKey: true })
    expect(input).not.toHaveFocus()
    fireEvent.keyDown(document.body, { key: '/', metaKey: true })
    expect(input).not.toHaveFocus()

    const textarea = document.createElement('textarea')
    document.body.appendChild(textarea)
    fireEvent.keyDown(textarea, { key: '/' })
    expect(input).not.toHaveFocus()

    fireEvent.keyDown(document.body, { key: '/' })
    expect(input).toHaveFocus()

    textarea.remove()
  })

  it('shows the shortcut hint until the field has text', async () => {
    const { container } = renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    /* One chip only: two did not fit the 224 px rail and overlapped the icon.
       `/` is still bound and named in the field's title. */
    expect([...container.querySelectorAll('kbd')].map((node) => node.textContent)).toEqual([
      expect.stringMatching(/^(Ctrl K|⌘K)$/),
    ])
    expect(input).toHaveAttribute('title', expect.stringContaining('atajos: /'))

    await userEvent.type(input, 'Ma')

    /* One trailing slot: the hint gives way to the clear button. */
    expect(container.querySelectorAll('kbd')).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Limpiar búsqueda' })).toBeInTheDocument()
  })

  it('announces the result count while the listbox is open', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    await userEvent.click(input)
    expect(screen.getByText('2 estaciones')).toBeInTheDocument()

    await userEvent.type(input, 'Ma')
    expect(screen.getByText('1 estación')).toBeInTheDocument()

    await userEvent.type(input, 'dridx')
    expect(screen.getByText('Sin coincidencias')).toBeInTheDocument()
  })

  it('closes on Escape and returns focus to the field', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })
    await userEvent.click(input)
    expect(screen.getByRole('listbox')).toBeInTheDocument()

    /* Focus may have travelled into the options with Tab. */
    const option = screen.getByRole('button', { name: 'Madrid' })
    option.focus()
    fireEvent.keyDown(option, { key: 'Escape' })

    expect(screen.queryByRole('listbox')).not.toBeInTheDocument()
    expect(input).toHaveFocus()
  })

  it('moves the active option with the arrow keys without animating it', async () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })
    await userEvent.click(input)

    expect(input).toHaveAttribute('aria-activedescendant', 'station-search-option-0')

    fireEvent.keyDown(input, { key: 'ArrowDown' })

    expect(input).toHaveAttribute('aria-activedescendant', 'station-search-option-1')
    const active = screen.getByRole('option', { selected: true })
    expect(active).toHaveTextContent('Sevilla')
    /* A keyboard highlight swap is instant: no transition on the option. */
    expect(within(active).getByRole('button').className).not.toMatch(
      /transition|duration-|ease-|animate/,
    )
  })

  it('is the single search for ⌘K / Ctrl-K, from any focus position', () => {
    renderSearch()
    const input = screen.getByRole('combobox', { name: 'Buscar estación' })

    /* A field elsewhere in the shell does not swallow the global command. */
    const select = document.createElement('select')
    document.body.appendChild(select)
    select.focus()
    fireEvent.keyDown(select, { key: 'k', ctrlKey: true })
    expect(input).toHaveFocus()
    select.remove()

    input.blur()
    fireEvent.keyDown(document.body, { key: 'K', metaKey: true })
    expect(input).toHaveFocus()
  })
})
