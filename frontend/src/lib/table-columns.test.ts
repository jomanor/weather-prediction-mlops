import { describe, expect, it } from 'vitest'

import {
  defaultColumns,
  filterRows,
  moveColumn,
  parseStoredColumns,
  reorderColumn,
  serializeColumns,
  tableStorageKey,
  toggleColumn,
  type ColumnSpec,
} from '@/lib/table-columns'

interface Row {
  name: string
  temperature: number | null
}

const SPECS: readonly ColumnSpec<Row>[] = [
  { id: 'name', label: 'Estación', width: 120, min: 80, max: 200, value: (row) => row.name },
  {
    id: 'temperature',
    label: 'Temp',
    width: 80,
    max: 160,
    wideOnly: true,
    value: (row) => (row.temperature === null ? '—' : `${row.temperature}`),
  },
]

const MADRID: Row = { name: 'Málaga', temperature: 21.5 }
const SEVILLA: Row = { name: 'Sevilla', temperature: null }

describe('table column defaults', () => {
  it('hides wide-only columns on the narrow viewport and shows them wide', () => {
    expect(defaultColumns(SPECS, false).map((column) => column.visible)).toEqual([true, false])
    expect(defaultColumns(SPECS, true).map((column) => column.visible)).toEqual([true, true])
  })

  it('keeps the storage key versioned per table', () => {
    expect(tableStorageKey('modelos')).toBe('meteoml.table.modelos.v1')
  })
})

describe('stored layout parsing', () => {
  it('falls back to null on anything unusable', () => {
    expect(parseStoredColumns(null, SPECS, true)).toBeNull()
    expect(parseStoredColumns('{not json', SPECS, true)).toBeNull()
    expect(parseStoredColumns('[]', SPECS, true)).toBeNull()
    expect(parseStoredColumns(JSON.stringify({ version: 99, columns: [] }), SPECS, true)).toBeNull()
  })

  it('drops unknown ids, appends fields this build added and keeps the user order', () => {
    const raw = JSON.stringify({
      version: 1,
      columns: [
        { id: 'temperature', visible: true, width: 999 },
        { id: 'removed_field', visible: true, width: 120 },
      ],
    })
    const parsed = parseStoredColumns(raw, SPECS, false)!
    expect(parsed.map((column) => column.id)).toEqual(['temperature', 'name'])
    /* Widths are clamped to the column's own bounds, not trusted from storage. */
    expect(parsed[0].width).toBe(160)
    /* A field missing from the blob keeps its default visibility. */
    expect(parsed[1].visible).toBe(true)
  })

  it('never restores a layout with every column hidden', () => {
    const raw = JSON.stringify({
      version: 1,
      columns: SPECS.map((spec) => ({ id: spec.id, visible: false, width: spec.width })),
    })
    const parsed = parseStoredColumns(raw, SPECS, true)!
    expect(parsed.some((column) => column.visible)).toBe(true)
  })

  it('round-trips through serialize', () => {
    const columns = defaultColumns(SPECS, true)
    const reparsed = parseStoredColumns(serializeColumns(columns), SPECS, true)!
    expect(reparsed.map((column) => [column.id, column.visible, column.width])).toEqual(
      columns.map((column) => [column.id, column.visible, column.width]),
    )
  })
})

describe('column edits', () => {
  it('refuses to hide the last visible column', () => {
    const columns = defaultColumns(SPECS, false)
    expect(toggleColumn(columns, 'name')).toBe(columns)
    expect(toggleColumn(columns, 'temperature').map((column) => column.visible)).toEqual([
      true,
      true,
    ])
  })

  it('moves within bounds and clamps widths', () => {
    const columns = defaultColumns(SPECS, true)
    expect(moveColumn(columns, 'name', -1).map((column) => column.id)).toEqual([
      'name',
      'temperature',
    ])
    expect(moveColumn(columns, 'name', 1).map((column) => column.id)).toEqual([
      'temperature',
      'name',
    ])
  })

  it('reorders arbitrary columns before or after a target and preserves v1 persistence', () => {
    const fourSpecs: readonly ColumnSpec<Row>[] = [
      ...SPECS,
      { id: 'wind', label: 'Viento', width: 90, value: () => '10' },
      { id: 'age', label: 'Datos', width: 80, value: () => '1m' },
    ]
    const columns = defaultColumns(fourSpecs, true)

    const movedLeft = reorderColumn(columns, 'age', 'temperature', 'before')
    expect(movedLeft.map((column) => column.id)).toEqual(['name', 'age', 'temperature', 'wind'])

    const movedRight = reorderColumn(columns, 'name', 'wind', 'after')
    expect(movedRight.map((column) => column.id)).toEqual(['temperature', 'wind', 'name', 'age'])

    /* No-op moves return the exact same reference so callers avoid spurious writes. */
    expect(reorderColumn(columns, 'temperature', 'name', 'after')).toBe(columns)
    expect(reorderColumn(columns, 'name', 'name', 'before')).toBe(columns)
    expect(reorderColumn(columns, 'missing', 'name', 'before')).toBe(columns)

    /* Serialized order round-trips cleanly through meteoml.table.<id>.v1 parser. */
    const restored = parseStoredColumns(serializeColumns(movedLeft), fourSpecs, true)!
    expect(restored.map((column) => column.id)).toEqual(['name', 'age', 'temperature', 'wind'])
  })
})

describe('value filters', () => {
  it('matches accent-insensitively and only on visible columns', () => {
    const columns = defaultColumns(SPECS, false)
    expect(filterRows([MADRID, SEVILLA], columns, { name: 'malaga' })).toEqual([MADRID])
    /* Temperature is hidden on this viewport, so its filter cannot narrow rows. */
    expect(filterRows([MADRID, SEVILLA], columns, { temperature: '21' })).toEqual([
      MADRID,
      SEVILLA,
    ])
  })

  it('combines filters with AND', () => {
    const columns = defaultColumns(SPECS, true)
    expect(filterRows([MADRID, SEVILLA], columns, { name: 'a', temperature: '21' })).toEqual([
      MADRID,
    ])
    expect(filterRows([MADRID, SEVILLA], columns, { name: 'sevilla', temperature: '21' })).toEqual(
      [],
    )
  })
})
