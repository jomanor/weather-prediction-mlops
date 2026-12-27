import { afterEach, describe, expect, it } from 'vitest'

import { cn } from '@/lib/cn'
import {
  ALL_FLOATING_STORAGE_KEYS,
  clampCenteredOffset,
  clampWindowPosition,
  clampWindowSize,
  clearSpatialStore,
  dispatchSpatialReset,
  MAP_SCALEBAR_STORAGE_KEY,
  MAP_STUDIO_STORAGE_KEY,
  parseSpatialStore,
  readSpatialStore,
  readWindowState,
  removeWindowState,
  rubberbandCenteredOffset,
  rubberbandWindowPosition,
  snapCenteredOffset,
  snapWindowPosition,
  SPATIAL_STORAGE_KEY,
  writeWindowState,
  type Bounds,
  type Rect,
} from '@/lib/spatial'

const BOUNDS: Bounds = { width: 1200, height: 800, margin: 12 }
const SIZE = { width: 300, height: 200 }

afterEach(() => {
  localStorage.clear()
})

describe('spatial clamping and rubber-banding', () => {
  it('clamps positions inside container bounds with margin', () => {
    expect(clampWindowPosition({ x: -100, y: -50 }, SIZE, BOUNDS)).toEqual({ x: 12, y: 12 })
    expect(clampWindowPosition({ x: 2000, y: 2000 }, SIZE, BOUNDS)).toEqual({ x: 888, y: 588 })
    expect(clampWindowPosition({ x: 240, y: 180 }, SIZE, BOUNDS)).toEqual({ x: 240, y: 180 })
  })

  it('rubber-bands smoothly past edges without hitting a hard wall or exceeding resistance dimension', () => {
    const pastLeft = rubberbandWindowPosition({ x: -120, y: 100 }, SIZE, BOUNDS)
    expect(pastLeft.x).toBeLessThan(12)
    expect(pastLeft.x).toBeGreaterThan(12 - 56)
    expect(pastLeft.y).toBe(100)

    const pastRight = rubberbandWindowPosition({ x: 1100, y: 100 }, SIZE, BOUNDS)
    expect(pastRight.x).toBeGreaterThan(888)
    expect(pastRight.x).toBeLessThan(888 + 56)
  })

  it('clamps and rubber-bands centered modal offsets symmetrically around (0, 0)', () => {
    /* maxX = (1200 - 300) / 2 - 12 = 438, maxY = (800 - 200) / 2 - 12 = 288 */
    expect(clampCenteredOffset({ x: -600, y: 600 }, SIZE, BOUNDS)).toEqual({ x: -438, y: 288 })
    const rubber = rubberbandCenteredOffset({ x: 500, y: 0 }, SIZE, BOUNDS)
    expect(rubber.x).toBeGreaterThan(438)
    expect(rubber.x).toBeLessThan(438 + 56)
  })

  it('clamps window size against min, max, and available bounds', () => {
    expect(clampWindowSize({ width: 50, height: 40 }, { width: 220, height: 150 }, undefined, BOUNDS)).toEqual({
      width: 220,
      height: 150,
    })
    expect(
      clampWindowSize({ width: 2000, height: 2000 }, { width: 220, height: 150 }, { width: 400, height: 500 }, BOUNDS),
    ).toEqual({
      width: 400,
      height: 500,
    })
  })
})

describe('magnetic edge and sibling snapping', () => {
  it('snaps within 16 px of viewport edges and optional horizontal center', () => {
    const leftSnap = snapWindowPosition({ x: 24, y: 20 }, SIZE, BOUNDS)
    expect(leftSnap).toMatchObject({
      x: 12,
      y: 12,
      snappedX: 'left',
      snappedY: 'top',
      snapSideX: 'left',
      snapSideY: 'top',
    })

    const centerX = (1200 - 300) / 2 // 450
    const centerSnap = snapWindowPosition({ x: centerX + 10, y: 300 }, SIZE, BOUNDS, {
      snapCenterX: true,
    })
    expect(centerSnap.x).toBe(centerX)
    expect(centerSnap.snappedX).toBe('center-x')
    expect(centerSnap.snapSideX).toBe('center')
  })

  it('snaps magnetically to sibling edges with an 8 px gap', () => {
    const sibling: Rect = { x: 100, y: 80, width: 240, height: 180 }
    /* Right of sibling + 8px gap = 348. Position 358 is 10px away <= 16px threshold. */
    const result = snapWindowPosition({ x: 358, y: 86 }, SIZE, BOUNDS, { siblings: [sibling] })
    expect(result.x).toBe(348)
    expect(result.y).toBe(80)
    expect(result.snappedX).toBe('sibling')
    expect(result.snappedY).toBe('sibling')
  })

  it('bypasses snapping cleanly when disabled (Alt held)', () => {
    const free = snapWindowPosition({ x: 18, y: 18 }, SIZE, BOUNDS, { disabled: true })
    expect(free).toEqual({
      x: 18,
      y: 18,
      snappedX: null,
      snappedY: null,
      snapSideX: null,
      snapSideY: null,
    })
  })

  it('snaps centered modal offsets back to center (0) and viewport edges', () => {
    const centered = snapCenteredOffset({ x: 9, y: 40 }, SIZE, BOUNDS)
    expect(centered.x).toBe(0)
    expect(centered.snappedX).toBe('center-x')
    expect(centered.y).toBe(40)
    expect(centered.snappedY).toBeNull()
  })
})

describe('defensive meteoml.spatial.v1 persistence', () => {
  it('recovers gracefully from corrupt JSON, wrong versions, and non-finite coordinates', () => {
    expect(parseSpatialStore(null)).toEqual({ version: 1, windows: {} })
    expect(parseSpatialStore('{corrupt')).toEqual({ version: 1, windows: {} })
    expect(parseSpatialStore(JSON.stringify({ version: 99, windows: {} }))).toEqual({
      version: 1,
      windows: {},
    })
    const partial = parseSpatialStore(
      JSON.stringify({
        version: 1,
        windows: {
          good: { x: 40.4, y: 55.6, width: 320, minimized: true },
          bad: { x: 'nope', y: 10, minimized: false },
          zeroSize: { x: 12, y: 12, width: -5, minimized: false },
        },
      }),
    )
    expect(partial.windows).toEqual({
      good: { x: 40, y: 56, width: 320, minimized: true },
      zeroSize: { x: 12, y: 12, minimized: false },
    })
  })

  it('writes, reads, removes, and clears window state under meteoml.spatial.v1', () => {
    writeWindowState('map-inspector', { x: 24, y: 36, width: 310, minimized: false })
    expect(localStorage.getItem(SPATIAL_STORAGE_KEY)).toContain('map-inspector')
    expect(readWindowState('map-inspector')).toEqual({
      x: 24,
      y: 36,
      width: 310,
      minimized: false,
    })

    removeWindowState('map-inspector')
    expect(readSpatialStore().windows).toEqual({})
    expect(localStorage.getItem(SPATIAL_STORAGE_KEY)).toBeNull()

    writeWindowState('shortcuts', { x: 400, y: 300, minimized: true })
    localStorage.setItem(MAP_STUDIO_STORAGE_KEY, JSON.stringify({ version: 2, x: 180, y: 62 }))
    localStorage.setItem(MAP_SCALEBAR_STORAGE_KEY, JSON.stringify({ version: 1, x: 40, y: 90 }))
    clearSpatialStore()
    expect(readWindowState('shortcuts')).toBeNull()
    for (const key of ALL_FLOATING_STORAGE_KEYS) {
      expect(localStorage.getItem(key)).toBeNull()
    }

    /* dispatchSpatialReset clears all floating keys even when map views are unmounted. */
    writeWindowState('arena', { x: 50, y: 60, minimized: false })
    localStorage.setItem(MAP_STUDIO_STORAGE_KEY, JSON.stringify({ version: 2, x: 180, y: 62 }))
    localStorage.setItem(MAP_SCALEBAR_STORAGE_KEY, JSON.stringify({ version: 1, x: 40, y: 90 }))
    dispatchSpatialReset()
    for (const key of ALL_FLOATING_STORAGE_KEYS) {
      expect(localStorage.getItem(key)).toBeNull()
    }
  })

  it('merges shadow-window cleanly with shadow-ui via cn()', () => {
    expect(cn('shadow-ui', 'shadow-window')).toBe('shadow-window')
    expect(cn('shadow-window', 'shadow-ui')).toBe('shadow-ui')
  })
})
