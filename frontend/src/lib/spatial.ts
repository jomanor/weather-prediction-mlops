/**
 * Pure geometry, magnetic snapping, clamping, and defensive persistence for
 * the spatial desktop window system (`meteoml.spatial.v1`).
 *
 * Kept strictly framework-free so every edge case (rubber-banding, magnetic
 * viewport/sibling snapping, centered modal bounds, and corrupt storage
 * recovery) is deterministic and directly unit-testable.
 */
import { rubberband } from '@/lib/spring'

export const SPATIAL_STORAGE_KEY = 'meteoml.spatial.v1'
export const MAP_STUDIO_STORAGE_KEY = 'meteoml.map.studio.v2'
export const MAP_SCALEBAR_STORAGE_KEY = 'meteoml.map.scalebar.v1'
export const ALL_FLOATING_STORAGE_KEYS = [
  SPATIAL_STORAGE_KEY,
  MAP_STUDIO_STORAGE_KEY,
  MAP_SCALEBAR_STORAGE_KEY,
] as const
export const SPATIAL_VERSION = 1
export const SNAP_MARGIN = 12
export const SNAP_THRESHOLD = 16
export const SIBLING_GAP = 8
export const DRAG_HYSTERESIS_PX = 5
export const MOMENTUM_DECEL = 0.985
export const MAX_MOMENTUM_PX = 72

export const FLOATING_Z_BASE = 25
export const FLOATING_Z_MAX = 44
export const MODAL_Z_BASE = 55
export const MODAL_Z_MAX = 69

/** Global window events for cross-surface spatial coordination. */
export const SPATIAL_RESET_EVENT = 'meteoml:spatial-reset'
export const LEGACY_WINDOWS_RESET_EVENT = 'meteoml:windows-reset'
export const SPATIAL_SHORTCUTS_EVENT = 'meteoml:shortcuts-toggle'
export const MAP_LAYER_TOGGLE_EVENT = 'meteoml:layer-toggle'
export const MAP_LAYERS_SYNC_EVENT = 'meteoml:layers-sync'

export type WindowLayer = 'floating' | 'modal'
export type ResizeEdge = 'e' | 's' | 'se'
export type SnapAxisX = 'left' | 'right' | 'center-x' | 'sibling' | null
export type SnapAxisY = 'top' | 'bottom' | 'sibling' | null
export type SnapSideX = 'left' | 'right' | 'center' | null
export type SnapSideY = 'top' | 'bottom' | null

export interface Point {
  x: number
  y: number
}

export interface Size {
  width: number
  height: number
}

export interface Rect {
  x: number
  y: number
  width: number
  height: number
}

export interface Bounds {
  width: number
  height: number
  margin?: number
}

export interface StoredWindowState {
  x: number
  y: number
  width?: number
  height?: number
  minimized: boolean
}

export interface SpatialStore {
  version: typeof SPATIAL_VERSION
  windows: Record<string, StoredWindowState>
}

export interface SnapOptions {
  siblings?: readonly Rect[]
  threshold?: number
  snapCenterX?: boolean
  /** When true (e.g. `Alt` held), magnetic snapping is bypassed for pixel-free placement. */
  disabled?: boolean
}

export interface SnapResult {
  x: number
  y: number
  snappedX: SnapAxisX
  snappedY: SnapAxisY
  snapSideX: SnapSideX
  snapSideY: SnapSideY
}

export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min
  return Math.min(max, Math.max(min, value))
}

function positionLimits(size: Size, bounds: Bounds) {
  const margin = bounds.margin ?? SNAP_MARGIN
  const minX = margin
  const maxX = Math.max(margin, bounds.width - size.width - margin)
  const minY = margin
  const maxY = Math.max(margin, bounds.height - size.height - margin)
  return { minX, maxX, minY, maxY }
}

/** Clamp a top-left window coordinate inside `[margin, bounds - size - margin]`. */
export function clampWindowPosition(pos: Point, size: Size, bounds: Bounds): Point {
  const { minX, maxX, minY, maxY } = positionLimits(size, bounds)
  return {
    x: clamp(pos.x, minX, maxX),
    y: clamp(pos.y, minY, maxY),
  }
}

/**
 * Clamp a centered-offset coordinate `(dx, dy)` (used by modals using CSS
 * individual `translate` inside a flex-centered backdrop) so the dialog never
 * leaves `[margin, bounds - size - margin]`.
 */
export function clampCenteredOffset(offset: Point, size: Size, bounds: Bounds): Point {
  const margin = bounds.margin ?? SNAP_MARGIN
  const maxX = Math.max(0, (bounds.width - size.width) / 2 - margin)
  const maxY = Math.max(0, (bounds.height - size.height) / 2 - margin)
  return {
    x: clamp(offset.x, -maxX, maxX),
    y: clamp(offset.y, -maxY, maxY),
  }
}

/** Asymptotic boundary resistance while tracking past viewport edges. */
export function rubberbandWindowPosition(
  raw: Point,
  size: Size,
  bounds: Bounds,
  resistanceDim = 56,
  constant = 0.55,
): Point {
  const { minX, maxX, minY, maxY } = positionLimits(size, bounds)
  const x =
    raw.x < minX
      ? minX + rubberband(raw.x - minX, resistanceDim, constant)
      : raw.x > maxX
        ? maxX + rubberband(raw.x - maxX, resistanceDim, constant)
        : raw.x
  const y =
    raw.y < minY
      ? minY + rubberband(raw.y - minY, resistanceDim, constant)
      : raw.y > maxY
        ? maxY + rubberband(raw.y - maxY, resistanceDim, constant)
        : raw.y
  return { x, y }
}

/** Rubber-band resistance for centered modal offsets `(dx, dy)`. */
export function rubberbandCenteredOffset(
  raw: Point,
  size: Size,
  bounds: Bounds,
  resistanceDim = 56,
  constant = 0.55,
): Point {
  const margin = bounds.margin ?? SNAP_MARGIN
  const maxX = Math.max(0, (bounds.width - size.width) / 2 - margin)
  const maxY = Math.max(0, (bounds.height - size.height) / 2 - margin)
  const x =
    raw.x < -maxX
      ? -maxX + rubberband(raw.x + maxX, resistanceDim, constant)
      : raw.x > maxX
        ? maxX + rubberband(raw.x - maxX, resistanceDim, constant)
        : raw.x
  const y =
    raw.y < -maxY
      ? -maxY + rubberband(raw.y + maxY, resistanceDim, constant)
      : raw.y > maxY
        ? maxY + rubberband(raw.y - maxY, resistanceDim, constant)
        : raw.y
  return { x, y }
}

interface SnapCandidate<Axis, Side> {
  value: number
  axis: Axis
  side: Side
}

/**
 * Magnetic edge and sibling snapping within `SNAP_THRESHOLD` (16 px default).
 * Bypassed cleanly when `options.disabled` is true (e.g. `Alt` held).
 */
export function snapWindowPosition(
  pos: Point,
  size: Size,
  bounds: Bounds,
  options: SnapOptions = {},
): SnapResult {
  if (options.disabled) {
    return {
      x: pos.x,
      y: pos.y,
      snappedX: null,
      snappedY: null,
      snapSideX: null,
      snapSideY: null,
    }
  }

  const threshold = options.threshold ?? SNAP_THRESHOLD
  const { minX, maxX, minY, maxY } = positionLimits(size, bounds)
  const siblings = options.siblings ?? []

  const candidatesX: SnapCandidate<Exclude<SnapAxisX, null>, Exclude<SnapSideX, null>>[] = [
    { value: minX, axis: 'left', side: 'left' },
    { value: maxX, axis: 'right', side: 'right' },
  ]
  if (options.snapCenterX) {
    candidatesX.push({
      value: clamp((bounds.width - size.width) / 2, minX, maxX),
      axis: 'center-x',
      side: 'center',
    })
  }
  for (const sib of siblings) {
    candidatesX.push(
      { value: sib.x + sib.width + SIBLING_GAP, axis: 'sibling', side: 'left' },
      { value: sib.x - size.width - SIBLING_GAP, axis: 'sibling', side: 'right' },
      { value: sib.x, axis: 'sibling', side: 'left' },
      { value: sib.x + sib.width - size.width, axis: 'sibling', side: 'right' },
    )
  }

  const candidatesY: SnapCandidate<Exclude<SnapAxisY, null>, Exclude<SnapSideY, null>>[] = [
    { value: minY, axis: 'top', side: 'top' },
    { value: maxY, axis: 'bottom', side: 'bottom' },
  ]
  for (const sib of siblings) {
    candidatesY.push(
      { value: sib.y + sib.height + SIBLING_GAP, axis: 'sibling', side: 'top' },
      { value: sib.y - size.height - SIBLING_GAP, axis: 'sibling', side: 'bottom' },
      { value: sib.y, axis: 'sibling', side: 'top' },
      { value: sib.y + sib.height - size.height, axis: 'sibling', side: 'bottom' },
    )
  }

  let bestX: { dist: number; target: SnapCandidate<Exclude<SnapAxisX, null>, Exclude<SnapSideX, null>> } | null = null
  for (const candidate of candidatesX) {
    if (candidate.value < minX - 1 || candidate.value > maxX + 1) continue
    const dist = Math.abs(candidate.value - pos.x)
    if (dist <= threshold && (!bestX || dist < bestX.dist)) {
      bestX = { dist, target: candidate }
    }
  }

  let bestY: { dist: number; target: SnapCandidate<Exclude<SnapAxisY, null>, Exclude<SnapSideY, null>> } | null = null
  for (const candidate of candidatesY) {
    if (candidate.value < minY - 1 || candidate.value > maxY + 1) continue
    const dist = Math.abs(candidate.value - pos.y)
    if (dist <= threshold && (!bestY || dist < bestY.dist)) {
      bestY = { dist, target: candidate }
    }
  }

  return {
    x: bestX ? clamp(bestX.target.value, minX, maxX) : pos.x,
    y: bestY ? clamp(bestY.target.value, minY, maxY) : pos.y,
    snappedX: bestX ? bestX.target.axis : null,
    snappedY: bestY ? bestY.target.axis : null,
    snapSideX: bestX ? bestX.target.side : null,
    snapSideY: bestY ? bestY.target.side : null,
  }
}

/** Magnetic snapping for centered modals (edges + exact viewport center `(0, 0)`). */
export function snapCenteredOffset(
  offset: Point,
  size: Size,
  bounds: Bounds,
  options: Pick<SnapOptions, 'threshold' | 'disabled'> = {},
): SnapResult {
  if (options.disabled) {
    return {
      x: offset.x,
      y: offset.y,
      snappedX: null,
      snappedY: null,
      snapSideX: null,
      snapSideY: null,
    }
  }
  const threshold = options.threshold ?? SNAP_THRESHOLD
  const margin = bounds.margin ?? SNAP_MARGIN
  const maxX = Math.max(0, (bounds.width - size.width) / 2 - margin)
  const maxY = Math.max(0, (bounds.height - size.height) / 2 - margin)

  const candidatesX: SnapCandidate<Exclude<SnapAxisX, null>, Exclude<SnapSideX, null>>[] = [
    { value: 0, axis: 'center-x', side: 'center' },
    { value: -maxX, axis: 'left', side: 'left' },
    { value: maxX, axis: 'right', side: 'right' },
  ]
  const candidatesY: SnapCandidate<Exclude<SnapAxisY, null>, Exclude<SnapSideY, null>>[] = [
    { value: -maxY, axis: 'top', side: 'top' },
    { value: maxY, axis: 'bottom', side: 'bottom' },
  ]

  let bestX: { dist: number; target: SnapCandidate<Exclude<SnapAxisX, null>, Exclude<SnapSideX, null>> } | null = null
  for (const candidate of candidatesX) {
    const dist = Math.abs(candidate.value - offset.x)
    if (dist <= threshold && (!bestX || dist < bestX.dist)) {
      bestX = { dist, target: candidate }
    }
  }

  let bestY: { dist: number; target: SnapCandidate<Exclude<SnapAxisY, null>, Exclude<SnapSideY, null>> } | null = null
  for (const candidate of candidatesY) {
    const dist = Math.abs(candidate.value - offset.y)
    if (dist <= threshold && (!bestY || dist < bestY.dist)) {
      bestY = { dist, target: candidate }
    }
  }

  return {
    x: bestX ? bestX.target.value : offset.x,
    y: bestY ? bestY.target.value : offset.y,
    snappedX: bestX ? bestX.target.axis : null,
    snappedY: bestY ? bestY.target.axis : null,
    snapSideX: bestX ? bestX.target.side : null,
    snapSideY: bestY ? bestY.target.side : null,
  }
}

/** Clamp a resized window dimension against min/max bounds and available container space. */
export function clampWindowSize(
  size: Size,
  minSize: Partial<Size> = {},
  maxSize: Partial<Size> = {},
  bounds?: Bounds,
): Size {
  const margin = bounds?.margin ?? SNAP_MARGIN
  const minW = Math.max(120, minSize.width ?? 180)
  const minH = Math.max(80, minSize.height ?? 120)
  const boundMaxW = bounds ? Math.max(minW, bounds.width - margin * 2) : Infinity
  const boundMaxH = bounds ? Math.max(minH, bounds.height - margin * 2) : Infinity
  const maxW = Math.max(minW, Math.min(maxSize.width ?? Infinity, boundMaxW))
  const maxH = Math.max(minH, Math.min(maxSize.height ?? Infinity, boundMaxH))
  return {
    width: Math.round(clamp(size.width, minW, maxW)),
    height: Math.round(clamp(size.height, minH, maxH)),
  }
}

function emptyStore(): SpatialStore {
  return { version: SPATIAL_VERSION, windows: {} }
}

/** Defensive JSON parser for `meteoml.spatial.v1`. Corrupt payloads fall back cleanly. */
export function parseSpatialStore(raw: string | null): SpatialStore {
  if (!raw) return emptyStore()
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return emptyStore()
  }
  if (!parsed || typeof parsed !== 'object') return emptyStore()
  const record = parsed as Record<string, unknown>
  if (record.version !== SPATIAL_VERSION || !record.windows || typeof record.windows !== 'object') {
    return emptyStore()
  }
  const windows: Record<string, StoredWindowState> = {}
  for (const [id, entry] of Object.entries(record.windows as Record<string, unknown>)) {
    if (!id || !entry || typeof entry !== 'object') continue
    const candidate = entry as Record<string, unknown>
    if (
      typeof candidate.x !== 'number' ||
      !Number.isFinite(candidate.x) ||
      typeof candidate.y !== 'number' ||
      !Number.isFinite(candidate.y)
    ) {
      continue
    }
    const next: StoredWindowState = {
      x: Math.round(candidate.x),
      y: Math.round(candidate.y),
      minimized: candidate.minimized === true,
    }
    if (typeof candidate.width === 'number' && Number.isFinite(candidate.width) && candidate.width > 0) {
      next.width = Math.round(candidate.width)
    }
    if (
      typeof candidate.height === 'number' &&
      Number.isFinite(candidate.height) &&
      candidate.height > 0
    ) {
      next.height = Math.round(candidate.height)
    }
    windows[id] = next
  }
  return { version: SPATIAL_VERSION, windows }
}

export function readSpatialStore(): SpatialStore {
  try {
    return parseSpatialStore(localStorage.getItem(SPATIAL_STORAGE_KEY))
  } catch {
    return emptyStore()
  }
}

export function readWindowState(id: string): StoredWindowState | null {
  return readSpatialStore().windows[id] ?? null
}

function saveSpatialStore(store: SpatialStore): void {
  try {
    if (Object.keys(store.windows).length === 0) {
      localStorage.removeItem(SPATIAL_STORAGE_KEY)
    } else {
      localStorage.setItem(SPATIAL_STORAGE_KEY, JSON.stringify(store))
    }
  } catch {
    /* Private browsing / quota exceeded: in-memory state still works. */
  }
}

export function writeWindowState(id: string, state: StoredWindowState): void {
  const store = readSpatialStore()
  store.windows[id] = {
    x: Math.round(state.x),
    y: Math.round(state.y),
    ...(state.width !== undefined ? { width: Math.round(state.width) } : {}),
    ...(state.height !== undefined ? { height: Math.round(state.height) } : {}),
    minimized: state.minimized,
  }
  saveSpatialStore(store)
}

export function removeWindowState(id: string): void {
  const store = readSpatialStore()
  if (!(id in store.windows)) return
  delete store.windows[id]
  saveSpatialStore(store)
}

export function clearSpatialStore(): void {
  for (const key of ALL_FLOATING_STORAGE_KEYS) {
    try {
      localStorage.removeItem(key)
    } catch {
      /* Ignore storage errors. */
    }
  }
}

/** Clear persisted window state and notify every active spatial workspace to reset. */
export function dispatchSpatialReset(): void {
  clearSpatialStore()
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(SPATIAL_RESET_EVENT))
  }
}

/** Open or toggle the floating `?` keyboard shortcuts mini-window from any surface. */
export function dispatchShortcutsToggle(): void {
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent(SPATIAL_SHORTCUTS_EVENT))
  }
}
