import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from 'react'

import { useOptionalPreferences } from '@/app/preferences'
import { useCoarsePointer } from '@/hooks/useCoarsePointer'
import {
  clamp,
  clampCenteredOffset,
  clampWindowPosition,
  clampWindowSize,
  DRAG_HYSTERESIS_PX,
  FLOATING_Z_BASE,
  MAX_MOMENTUM_PX,
  MODAL_Z_BASE,
  MOMENTUM_DECEL,
  readWindowState,
  removeWindowState,
  rubberbandCenteredOffset,
  rubberbandWindowPosition,
  SNAP_MARGIN,
  snapCenteredOffset,
  snapWindowPosition,
  writeWindowState,
  type Bounds,
  type Point,
  type Rect,
  type ResizeEdge,
  type Size,
  type WindowLayer,
} from '@/lib/spatial'
import { animateSpring, projectMomentum, type SpringAnimation } from '@/lib/spring'

import { useOptionalSpatialWorkspace } from './SpatialWorkspaceProvider'

const DESKTOP_QUERY = '(min-width: 768px)'
const INTERACTIVE_SELECTOR = 'button, a, input, select, textarea, [data-no-drag]'
const MODAL_SELECTOR = '[role="dialog"][aria-modal="true"]'
const TOP_PALETTE_SELECTOR =
  '[data-command-palette-open="true"], #station-search-results[role="listbox"]'
const VELOCITY_WINDOW_MS = 80
const MAX_VELOCITY_SAMPLES = 5

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return (
    target.tagName === 'INPUT' ||
    target.tagName === 'TEXTAREA' ||
    target.tagName === 'SELECT' ||
    target.isContentEditable ||
    Boolean(target.closest?.('[contenteditable="true"]'))
  )
}

function readEffectiveZIndex(node: HTMLElement): number {
  const own = Number(node.style.zIndex)
  if (Number.isFinite(own) && node.style.zIndex !== '') return own
  const parent = Number(node.parentElement?.style.zIndex)
  return Number.isFinite(parent) ? parent : 0
}

function isTopmostElement(self: HTMLElement | null, candidates: readonly HTMLElement[]): boolean {
  if (!self || candidates.length === 0) return false
  let top = candidates[0]
  let topZ = readEffectiveZIndex(top)
  for (let index = 1; index < candidates.length; index += 1) {
    const node = candidates[index]
    const z = readEffectiveZIndex(node)
    if (z >= topZ) {
      top = node
      topZ = z
    }
  }
  return top === self
}

interface VelocitySample {
  x: number
  y: number
  t: number
}

export interface UseFloatingWindowOptions {
  id: string
  /** Container bounds ref (e.g. `.map-viewport`); omit to bound against `window`. */
  boundsRef?: RefObject<HTMLElement | null>
  /** Default position computed from current bounds and window size. */
  defaultPosition: (bounds: Bounds, size: Size) => Point
  defaultSize?: { width: number; height?: number }
  minSize?: Partial<Size>
  maxSize?: Partial<Size>
  /**
   * `'transform'` writes `transform: translate3d(x, y, 0)`;
   * `'translate'` writes CSS individual `translate: x y` (composes with `dialog-enter`).
   */
  positioning?: 'transform' | 'translate'
  /**
   * When true, coordinates represent offsets around a flex-centered origin `(0, 0)`.
   * Defaults to `true` when `positioning === 'translate'`, `false` otherwise.
   */
  centered?: boolean
  /** Snap to horizontal center as well as edges (ideal for bottom docks). */
  snapCenterX?: boolean
  /** Disable dragging/resizing (e.g. forced static mode). */
  disabled?: boolean
  /** Persist position, size, and minimized state to `meteoml.spatial.v1`. Default true. */
  persist?: boolean
  /** Inner margin from container edges in px. Default 12. */
  margin?: number
  /**
   * Optional external detach flag for anchored surfaces (e.g. `StationPopup`).
   * While `false`, the hook does not overwrite inline transform until drag exceeds 5 px.
   */
  detached?: boolean
  onDetach?: (currentPos: Point) => void
  onResizeFrame?: (size: Size) => void
  onClose?: () => void
  /** Initial minimized pill state when nothing is stored. Default false. */
  defaultMinimized?: boolean
  /** Override titlebar double-click (defaults to toggling minimize when `minimizable` is true). */
  onTitlebarDoubleClick?: () => void
  layer?: WindowLayer
}

export interface UseFloatingWindowResult {
  windowRef: RefObject<HTMLDivElement | null>
  zIndex: number
  isFocused: boolean
  isMobileFallback: boolean
  minimized: boolean
  customized: boolean
  setMinimized: (next: boolean) => void
  toggleMinimized: () => void
  bringToFront: () => void
  setPosition: (next: Point, options?: { animate?: boolean; persist?: boolean }) => void
  getPosition: () => Point
  reset: (options?: { animate?: boolean }) => void
  titlebarProps: {
    onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void
    onDoubleClick: (event: ReactMouseEvent<HTMLElement>) => void
    onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => void
  }
  getResizeHandleProps: (edge: ResizeEdge) => {
    onPointerDown: (event: ReactPointerEvent<HTMLElement>) => void
    onDoubleClick: (event: ReactMouseEvent<HTMLElement>) => void
    onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => void
  }
  announcement: string
  /** True immediately after a pointer drag ends so backdrops ignore stray clicks. */
  wasDraggingRef: RefObject<boolean>
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function computeVelocity(samples: readonly VelocitySample[]): Point {
  if (samples.length < 2) return { x: 0, y: 0 }
  const first = samples[0]
  const last = samples[samples.length - 1]
  const dt = last.t - first.t
  if (dt <= 0) return { x: 0, y: 0 }
  return { x: (last.x - first.x) / dt, y: (last.y - first.y) / dt }
}

function isInteractiveDescendant(target: EventTarget | null, currentTarget: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false
  if (target === currentTarget) return false
  const hit = target.closest(INTERACTIVE_SELECTOR)
  return Boolean(hit && hit !== currentTarget)
}

function readViewportBounds(boundsRef: RefObject<HTMLElement | null> | undefined, margin: number): Bounds {
  const container = boundsRef?.current
  if (container) {
    const rect = container.getBoundingClientRect()
    const width = container.clientWidth || rect.width
    const height = container.clientHeight || rect.height
    if (width > 0 && height > 0) {
      return { width, height, margin }
    }
  }
  if (typeof window !== 'undefined') {
    return {
      width: window.innerWidth || 1280,
      height: window.innerHeight || 800,
      margin,
    }
  }
  return { width: 1280, height: 800, margin }
}

function readElementSize(
  el: HTMLElement | null,
  customSize: Size | null,
  defaultSize?: { width: number; height?: number },
): Size {
  if (el) {
    const rect = el.getBoundingClientRect()
    const width = el.offsetWidth || rect.width
    const height = el.offsetHeight || rect.height
    if (width > 0 && height > 0) {
      return { width, height }
    }
  }
  return {
    width: customSize?.width ?? defaultSize?.width ?? 280,
    height: customSize?.height ?? defaultSize?.height ?? 200,
  }
}

/**
 * Zero-rerender 60-120 fps spatial window physics hook:
 * - Track phase writes directly to GPU `transform: translate3d(...)` or CSS `translate`
 * - Boundary rubber-banding and 16 px magnetic edge/sibling snapping (`Alt` bypass)
 * - Interruptible X/Y spring settle on release via `@/lib/spring`
 * - Direct edge/corner resizing (`e`, `s`, `se`) + `ResizeObserver` re-clamp
 * - Full keyboard parity (`Arrow`, `Shift+Arrow`, `R`/`0`, `Escape`)
 */
export function useFloatingWindow({
  id,
  boundsRef,
  defaultPosition,
  defaultSize,
  minSize,
  maxSize,
  positioning = 'transform',
  centered = positioning === 'translate',
  snapCenterX = false,
  disabled = false,
  persist = true,
  margin = SNAP_MARGIN,
  detached,
  onDetach,
  onResizeFrame,
  onClose,
  defaultMinimized = false,
  onTitlebarDoubleClick,
  layer = 'floating',
}: UseFloatingWindowOptions): UseFloatingWindowResult {
  const workspace = useOptionalSpatialWorkspace()
  const prefs = useOptionalPreferences()
  const coarse = useCoarsePointer()
  const [standaloneNarrow, setStandaloneNarrow] = useState(
    () => typeof window !== 'undefined' && window.matchMedia?.(DESKTOP_QUERY).matches === false,
  )

  useEffect(() => {
    if (workspace) return
    const media = window.matchMedia?.(DESKTOP_QUERY)
    if (!media) return
    const update = () => setStandaloneNarrow(!media.matches)
    update()
    media.addEventListener?.('change', update)
    return () => media.removeEventListener?.('change', update)
  }, [workspace])

  const isMobileFallback = workspace ? workspace.isMobileFallback : coarse || standaloneNarrow
  const interactive = !disabled && !isMobileFallback

  const windowRef = useRef<HTMLDivElement | null>(null)
  const posRef = useRef<Point>({ x: 0, y: 0 })
  const customSizeRef = useRef<Size | null>(null)
  const springXRef = useRef<SpringAnimation | null>(null)
  const springYRef = useRef<SpringAnimation | null>(null)
  const wasDraggingRef = useRef(false)
  const dragCleanupTimerRef = useRef<number | null>(null)
  const resizeRafRef = useRef<number | null>(null)
  const activeInteractionCleanupRef = useRef<(() => void) | null>(null)

  const defaultPosRef = useRef(defaultPosition)
  defaultPosRef.current = defaultPosition
  const defaultSizeRef = useRef(defaultSize)
  defaultSizeRef.current = defaultSize
  const minSizeRef = useRef(minSize)
  minSizeRef.current = minSize
  const maxSizeRef = useRef(maxSize)
  maxSizeRef.current = maxSize
  const detachedRef = useRef(detached)
  detachedRef.current = detached
  const interactiveRef = useRef(interactive)
  interactiveRef.current = interactive
  const onDetachRef = useRef(onDetach)
  onDetachRef.current = onDetach
  const onResizeFrameRef = useRef(onResizeFrame)
  onResizeFrameRef.current = onResizeFrame
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const onTitlebarDoubleClickRef = useRef(onTitlebarDoubleClick)
  onTitlebarDoubleClickRef.current = onTitlebarDoubleClick

  /* Destructure stable callbacks from workspace so effects never re-run on z-stack updates. */
  const registerWindowWs = workspace?.registerWindow
  const bringToFrontWs = workspace?.bringToFront
  const siblingRectsWs = workspace?.siblingRects
  const markCustomizedWs = workspace?.markCustomized

  const initialStored = persist ? readWindowState(id) : null
  const [minimized, setMinimizedState] = useState<boolean>(
    () => initialStored?.minimized ?? defaultMinimized,
  )
  const minimizedRef = useRef(minimized)
  minimizedRef.current = minimized

  const [customized, setCustomizedState] = useState<boolean>(() => Boolean(initialStored))
  const customizedRef = useRef(customized)
  customizedRef.current = customized

  const [announcement, setAnnouncement] = useState('')

  const shouldAnimate = useCallback(() => {
    if (prefs) return prefs.effectiveMotion === 'full'
    if (typeof document !== 'undefined') {
      const mode = document.documentElement.dataset.motion
      if (mode === 'off' || mode === 'subtle') return false
    }
    if (
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    ) {
      return false
    }
    return true
  }, [prefs])

  const cancelSprings = useCallback(() => {
    springXRef.current?.cancel()
    springXRef.current = null
    springYRef.current?.cancel()
    springYRef.current = null
  }, [])

  const applyPosition = useCallback(
    (x: number, y: number) => {
      posRef.current = { x, y }
      const el = windowRef.current
      if (!el) return
      const rx = Math.round(x)
      const ry = Math.round(y)
      if (positioning === 'translate') {
        el.style.translate = `${rx}px ${ry}px`
      } else {
        el.style.transform = `translate3d(${rx}px, ${ry}px, 0)`
      }
    },
    [positioning],
  )

  const clampPos = useCallback(
    (pos: Point, size: Size, bounds: Bounds): Point =>
      centered ? clampCenteredOffset(pos, size, bounds) : clampWindowPosition(pos, size, bounds),
    [centered],
  )

  const persistCurrent = useCallback(
    (pos: Point, nextMinimized = minimizedRef.current) => {
      customizedRef.current = true
      setCustomizedState(true)
      markCustomizedWs?.(id, true)
      if (!persist) return
      writeWindowState(id, {
        x: pos.x,
        y: pos.y,
        width: customSizeRef.current?.width,
        height: customSizeRef.current?.height,
        minimized: nextMinimized,
      })
    },
    [id, markCustomizedWs, persist],
  )

  const animateTo = useCallback(
    (
      target: Point,
      options: { velocity?: Point; animate?: boolean; onSettled?: () => void } = {},
    ) => {
      cancelSprings()
      const current = posRef.current
      const dist = Math.hypot(target.x - current.x, target.y - current.y)
      if (!options.animate || !shouldAnimate() || dist < 0.5) {
        applyPosition(target.x, target.y)
        options.onSettled?.()
        return
      }
      const vx = options.velocity?.x ?? 0
      const vy = options.velocity?.y ?? 0
      const speed = Math.hypot(vx, vy)
      const damping = speed > 0.35 ? 36 : 42
      const stiffness = 480
      let remaining = 2
      const done = () => {
        remaining -= 1
        if (remaining <= 0) options.onSettled?.()
      }
      springXRef.current = animateSpring({
        from: current.x,
        to: target.x,
        velocity: vx,
        stiffness,
        damping,
        onUpdate: (nextX) => applyPosition(nextX, posRef.current.y),
        onSettled: () => {
          springXRef.current = null
          done()
        },
      })
      springYRef.current = animateSpring({
        from: current.y,
        to: target.y,
        velocity: vy,
        stiffness,
        damping,
        onUpdate: (nextY) => applyPosition(posRef.current.x, nextY),
        onSettled: () => {
          springYRef.current = null
          done()
        },
      })
    },
    [applyPosition, cancelSprings, shouldAnimate],
  )

  const bringToFront = useCallback(() => {
    bringToFrontWs?.(id, layer)
  }, [bringToFrontWs, id, layer])

  const setPosition = useCallback(
    (next: Point, options: { animate?: boolean; persist?: boolean } = {}) => {
      const bounds = readViewportBounds(boundsRef, margin)
      const size = readElementSize(windowRef.current, customSizeRef.current, defaultSizeRef.current)
      const clamped = clampPos(next, size, bounds)
      animateTo(clamped, { animate: options.animate ?? false })
      if (options.persist) persistCurrent(clamped)
    },
    [animateTo, boundsRef, clampPos, margin, persistCurrent],
  )

  const getPosition = useCallback((): Point => ({ ...posRef.current }), [])

  const setMinimized = useCallback(
    (next: boolean) => {
      minimizedRef.current = next
      setMinimizedState(next)
      if (!interactive) return
      const bounds = readViewportBounds(boundsRef, margin)
      const size = readElementSize(windowRef.current, customSizeRef.current, defaultSizeRef.current)
      const clamped = clampPos(posRef.current, size, bounds)
      applyPosition(clamped.x, clamped.y)
      persistCurrent(clamped, next)
      setAnnouncement(next ? 'Ventana minimizada' : 'Ventana expandida')
    },
    [applyPosition, boundsRef, clampPos, interactive, margin, persistCurrent],
  )

  const toggleMinimized = useCallback(() => {
    setMinimized(!minimizedRef.current)
  }, [setMinimized])

  const reset = useCallback(
    (options: { animate?: boolean } = {}) => {
      cancelSprings()
      customSizeRef.current = null
      const el = windowRef.current
      const defSize = defaultSizeRef.current
      if (el) {
        if (defSize?.width !== undefined) el.style.width = `${defSize.width}px`
        else el.style.removeProperty('width')
        el.style.removeProperty('max-width')
        if (defSize?.height !== undefined) el.style.height = `${defSize.height}px`
        else el.style.removeProperty('height')
      }
      minimizedRef.current = defaultMinimized
      setMinimizedState(defaultMinimized)
      customizedRef.current = false
      setCustomizedState(false)
      if (persist) removeWindowState(id)
      markCustomizedWs?.(id, false)

      if (!interactive || detachedRef.current === false) return
      const bounds = readViewportBounds(boundsRef, margin)
      const size = readElementSize(windowRef.current, null, defSize)
      const target = clampPos(defaultPosRef.current(bounds, size), size, bounds)
      animateTo(target, { animate: options.animate ?? true })
      setAnnouncement('Posición restaurada')
    },
    [
      animateTo,
      boundsRef,
      cancelSprings,
      clampPos,
      defaultMinimized,
      id,
      interactive,
      margin,
      markCustomizedWs,
      persist,
    ],
  )

  /* Register with workspace for deterministic z-index stacking and sibling snapping. */
  useEffect(() => {
    if (!registerWindowWs) return
    return registerWindowWs(
      id,
      (): Rect | null => {
        if (!interactiveRef.current || detachedRef.current === false) return null
        const el = windowRef.current
        if (!el) return null
        const size = readElementSize(el, customSizeRef.current, defaultSizeRef.current)
        return {
          x: posRef.current.x,
          y: posRef.current.y,
          width: size.width,
          height: size.height,
        }
      },
      layer,
    )
  }, [id, layer, registerWindowWs])

  /* Initial layout & mode transitions (desktop <-> mobile fallback, detached <-> pinned). */
  useLayoutEffect(() => {
    const el = windowRef.current
    if (!el) return
    if (!interactive) {
      activeInteractionCleanupRef.current?.()
      activeInteractionCleanupRef.current = null
      cancelSprings()
      el.style.removeProperty('transform')
      el.style.removeProperty('translate')
      el.style.removeProperty('width')
      el.style.removeProperty('max-width')
      el.style.removeProperty('height')
      return
    }
    if (detached === false) return

    const bounds = readViewportBounds(boundsRef, margin)
    const defSize = defaultSizeRef.current
    const stored = persist ? readWindowState(id) : null
    if (stored && (stored.width !== undefined || stored.height !== undefined) && !minimizedRef.current) {
      const clampedSize = clampWindowSize(
        {
          width: stored.width ?? defSize?.width ?? el.offsetWidth ?? 280,
          height: stored.height ?? defSize?.height ?? el.offsetHeight ?? 200,
        },
        minSizeRef.current,
        maxSizeRef.current,
        bounds,
      )
      customSizeRef.current = clampedSize
      if (stored.width !== undefined) {
        el.style.width = `${clampedSize.width}px`
        el.style.maxWidth = 'none'
      }
      if (stored.height !== undefined) el.style.height = `${clampedSize.height}px`
    }

    const size = readElementSize(el, customSizeRef.current, defSize)
    const rawTarget = stored
      ? { x: stored.x, y: stored.y }
      : customizedRef.current
        ? posRef.current
        : defaultPosRef.current(bounds, size)
    const target = clampPos(rawTarget, size, bounds)
    applyPosition(target.x, target.y)
  }, [applyPosition, boundsRef, cancelSprings, clampPos, detached, id, interactive, margin, persist])

  /* Re-clamp when minimized state toggles (pill size differs from expanded window). */
  useLayoutEffect(() => {
    if (!interactive || detached === false) return
    const el = windowRef.current
    if (!el) return
    const defSize = defaultSizeRef.current
    if (minimized) {
      el.style.removeProperty('width')
      el.style.removeProperty('max-width')
      el.style.removeProperty('height')
    } else if (customSizeRef.current) {
      el.style.width = `${customSizeRef.current.width}px`
      el.style.maxWidth = 'none'
      if (defSize?.height !== undefined || customSizeRef.current.height) {
        el.style.height = `${customSizeRef.current.height}px`
      }
    }
    const bounds = readViewportBounds(boundsRef, margin)
    const size = readElementSize(el, minimized ? null : customSizeRef.current, defSize)
    const clamped = clampPos(posRef.current, size, bounds)
    applyPosition(clamped.x, clamped.y)
  }, [applyPosition, boundsRef, clampPos, detached, interactive, margin, minimized])

  /* React to workspace global or per-window reset signals. */
  const globalResetEpoch = workspace?.resetEpoch ?? 0
  const localResetEpoch = workspace?.windowResetEpoch(id) ?? 0
  const lastResetRef = useRef({ global: globalResetEpoch, local: localResetEpoch })
  useEffect(() => {
    if (
      lastResetRef.current.global === globalResetEpoch &&
      lastResetRef.current.local === localResetEpoch
    ) {
      return
    }
    lastResetRef.current = { global: globalResetEpoch, local: localResetEpoch }
    reset({ animate: true })
  }, [globalResetEpoch, localResetEpoch, reset])

  /* Keep window clamped inside bounds whenever the container or viewport shrinks. */
  useEffect(() => {
    if (!interactive || detached === false) return
    const reclamp = () => {
      const el = windowRef.current
      if (!el) return
      const bounds = readViewportBounds(boundsRef, margin)
      if (!minimizedRef.current && customSizeRef.current) {
        const availW = Math.max(120, bounds.width - margin * 2)
        const availH = Math.max(80, bounds.height - margin * 2)
        const effectiveMin: Partial<Size> = {
          width: Math.min(minSizeRef.current?.width ?? 180, availW),
          height: Math.min(minSizeRef.current?.height ?? 120, availH),
        }
        const clampedSize = clampWindowSize(
          customSizeRef.current,
          effectiveMin,
          maxSizeRef.current,
          bounds,
        )
        if (
          clampedSize.width !== customSizeRef.current.width ||
          clampedSize.height !== customSizeRef.current.height
        ) {
          customSizeRef.current = clampedSize
          if (el.style.width) {
            el.style.width = `${clampedSize.width}px`
            el.style.maxWidth = 'none'
          }
          if (el.style.height) el.style.height = `${clampedSize.height}px`
          onResizeFrameRef.current?.(clampedSize)
        }
      }
      const size = readElementSize(
        el,
        minimizedRef.current ? null : customSizeRef.current,
        defaultSizeRef.current,
      )
      const next = customizedRef.current
        ? clampPos(posRef.current, size, bounds)
        : clampPos(defaultPosRef.current(bounds, size), size, bounds)
      applyPosition(next.x, next.y)
    }

    window.addEventListener('resize', reclamp)
    const container = boundsRef?.current
    let observer: ResizeObserver | null = null
    if (container && typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(reclamp)
      observer.observe(container)
    }
    return () => {
      window.removeEventListener('resize', reclamp)
      observer?.disconnect()
    }
  }, [applyPosition, boundsRef, clampPos, detached, interactive, margin])

  /* Cancel any active pointer listeners, springs, or timers on unmount. */
  useEffect(() => {
    return () => {
      activeInteractionCleanupRef.current?.()
      activeInteractionCleanupRef.current = null
      cancelSprings()
      if (dragCleanupTimerRef.current !== null) window.clearTimeout(dragCleanupTimerRef.current)
      if (resizeRafRef.current !== null) cancelAnimationFrame(resizeRafRef.current)
    }
  }, [cancelSprings])

  const onTitlebarPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLElement>) => {
      if (!interactive || event.button !== 0) return
      if (isInteractiveDescendant(event.target, event.currentTarget)) return
      if (activeInteractionCleanupRef.current) return

      event.stopPropagation()
      bringToFront()
      cancelSprings()

      const el = windowRef.current
      if (!el) return

      const handle = event.currentTarget
      if (handle.tabIndex >= 0 && document.activeElement !== handle) {
        handle.focus({ preventScroll: true })
      }
      const pointerId = event.pointerId
      const startClientX = event.clientX
      const startClientY = event.clientY

      /* If starting from a pinned (external transform) state, seed startPos from
         the live DOM rect relative to the bounds container. */
      let startPos = { ...posRef.current }
      if (detached === false) {
        const elRect = el.getBoundingClientRect()
        const parentRect = boundsRef?.current?.getBoundingClientRect()
        startPos = {
          x: parentRect ? elRect.left - parentRect.left : elRect.left,
          y: parentRect ? elRect.top - parentRect.top : elRect.top,
        }
        posRef.current = startPos
      }

      const bounds = readViewportBounds(boundsRef, margin)
      const size = readElementSize(
        el,
        minimizedRef.current ? null : customSizeRef.current,
        defaultSizeRef.current,
      )
      const siblings = centered ? [] : (siblingRectsWs?.(id, layer) ?? [])
      const samples: VelocitySample[] = [{ x: startClientX, y: startClientY, t: nowMs() }]
      let active = false
      let lastRaw = { ...startPos }

      try {
        handle.setPointerCapture?.(pointerId)
      } catch {
        /* jsdom or synthetic events without active pointer id */
      }

      const clearSnapAttrs = () => {
        delete el.dataset.dragging
        delete el.dataset.snappedX
        delete el.dataset.snappedY
      }

      const matchesPointer = (ev: PointerEvent) =>
        ev.pointerId === undefined || pointerId === undefined || ev.pointerId === pointerId

      const onMove = (moveEvent: PointerEvent) => {
        if (!matchesPointer(moveEvent)) return
        const dx = moveEvent.clientX - startClientX
        const dy = moveEvent.clientY - startClientY
        if (!active) {
          if (Math.hypot(dx, dy) < DRAG_HYSTERESIS_PX) return
          active = true
          el.dataset.dragging = 'true'
          if (detached === false) {
            onDetachRef.current?.(startPos)
          }
        }

        const t = nowMs()
        samples.push({ x: moveEvent.clientX, y: moveEvent.clientY, t })
        while (samples.length > MAX_VELOCITY_SAMPLES || (samples.length > 2 && t - samples[0].t > VELOCITY_WINDOW_MS)) {
          samples.shift()
        }

        const raw = { x: startPos.x + dx, y: startPos.y + dy }
        lastRaw = raw
        const rubber = centered
          ? rubberbandCenteredOffset(raw, size, bounds)
          : rubberbandWindowPosition(raw, size, bounds)
        const snap = centered
          ? snapCenteredOffset(rubber, size, bounds, { disabled: moveEvent.altKey })
          : snapWindowPosition(rubber, size, bounds, {
              siblings,
              snapCenterX,
              disabled: moveEvent.altKey,
            })

        const visualX = snap.snappedX ? 0.65 * snap.x + 0.35 * rubber.x : rubber.x
        const visualY = snap.snappedY ? 0.65 * snap.y + 0.35 * rubber.y : rubber.y

        if (snap.snapSideX) el.dataset.snappedX = snap.snapSideX
        else delete el.dataset.snappedX
        if (snap.snapSideY) el.dataset.snappedY = snap.snapSideY
        else delete el.dataset.snappedY

        applyPosition(visualX, visualY)
      }

      const detach = () => {
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
        window.removeEventListener('pointercancel', onCancel)
        try {
          if (handle.hasPointerCapture?.(pointerId)) {
            handle.releasePointerCapture(pointerId)
          }
        } catch {
          /* Ignore release errors on detached nodes */
        }
        clearSnapAttrs()
        if (activeInteractionCleanupRef.current === detach) {
          activeInteractionCleanupRef.current = null
        }
      }

      const finish = (endEvent: PointerEvent, cancelled: boolean) => {
        if (!matchesPointer(endEvent)) return
        detach()

        if (!active) return

        wasDraggingRef.current = true
        if (dragCleanupTimerRef.current !== null) window.clearTimeout(dragCleanupTimerRef.current)
        dragCleanupTimerRef.current = window.setTimeout(() => {
          wasDraggingRef.current = false
          dragCleanupTimerRef.current = null
        }, 0)

        const velocity = cancelled || !shouldAnimate() ? { x: 0, y: 0 } : computeVelocity(samples)
        const projX = clamp(projectMomentum(velocity.x, MOMENTUM_DECEL), -MAX_MOMENTUM_PX, MAX_MOMENTUM_PX)
        const projY = clamp(projectMomentum(velocity.y, MOMENTUM_DECEL), -MAX_MOMENTUM_PX, MAX_MOMENTUM_PX)
        const projected = clampPos({ x: lastRaw.x + projX, y: lastRaw.y + projY }, size, bounds)
        const snapped = centered
          ? snapCenteredOffset(projected, size, bounds, { disabled: endEvent.altKey })
          : snapWindowPosition(projected, size, bounds, {
              siblings,
              snapCenterX,
              disabled: endEvent.altKey,
            })
        const target = clampPos({ x: snapped.x, y: snapped.y }, size, bounds)

        animateTo(target, { velocity, animate: !cancelled })
        persistCurrent(target)
      }

      const onUp = (upEvent: PointerEvent) => finish(upEvent, false)
      const onCancel = (cancelEvent: PointerEvent) => finish(cancelEvent, true)

      activeInteractionCleanupRef.current = detach
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
      window.addEventListener('pointercancel', onCancel)
    },
    [
      animateTo,
      applyPosition,
      boundsRef,
      bringToFront,
      cancelSprings,
      centered,
      clampPos,
      detached,
      id,
      interactive,
      layer,
      margin,
      persistCurrent,
      shouldAnimate,
      siblingRectsWs,
      snapCenterX,
    ],
  )

  const handleTitlebarDoubleClick = useCallback(
    (event: ReactMouseEvent<HTMLElement>) => {
      if (!interactive) return
      if (isInteractiveDescendant(event.target, event.currentTarget)) return
      event.stopPropagation()
      if (onTitlebarDoubleClickRef.current) {
        onTitlebarDoubleClickRef.current()
        return
      }
      toggleMinimized()
    },
    [interactive, toggleMinimized],
  )

  const nudgeBy = useCallback(
    (dx: number, dy: number) => {
      bringToFront()
      cancelSprings()
      if (detached === false) {
        onDetachRef.current?.({ ...posRef.current })
      }
      const bounds = readViewportBounds(boundsRef, margin)
      const size = readElementSize(
        windowRef.current,
        minimizedRef.current ? null : customSizeRef.current,
        defaultSizeRef.current,
      )
      const target = clampPos({ x: posRef.current.x + dx, y: posRef.current.y + dy }, size, bounds)
      applyPosition(target.x, target.y)
      persistCurrent(target)
      setAnnouncement(`Ventana movida (${Math.round(target.x)}, ${Math.round(target.y)})`)
    },
    [applyPosition, boundsRef, bringToFront, cancelSprings, clampPos, detached, margin, persistCurrent],
  )

  const onTitlebarKeyDown = useCallback(
    (event: ReactKeyboardEvent<HTMLElement>) => {
      if (!interactive || event.defaultPrevented || event.nativeEvent.isComposing) return
      if (event.target !== event.currentTarget) return

      if (event.key === 'Escape') {
        if (layer !== 'modal' && document.querySelector(`${MODAL_SELECTOR}, ${TOP_PALETTE_SELECTOR}`)) {
          return
        }
        event.preventDefault()
        if (onCloseRef.current) onCloseRef.current()
        else event.currentTarget.blur()
        return
      }

      /* Never hijack browser combos like Ctrl+R reload or Alt+Arrow navigation. */
      if (event.ctrlKey || event.metaKey || event.altKey) return

      if (event.key === 'r' || event.key === 'R' || event.key === '0') {
        event.preventDefault()
        reset({ animate: true })
        return
      }

      const step = event.shiftKey ? 48 : 16
      let dx = 0
      let dy = 0
      if (event.key === 'ArrowLeft') dx = -step
      else if (event.key === 'ArrowRight') dx = step
      else if (event.key === 'ArrowUp') dy = -step
      else if (event.key === 'ArrowDown') dy = step
      else return

      event.preventDefault()
      nudgeBy(dx, dy)
    },
    [interactive, layer, nudgeBy, reset],
  )

  const getResizeHandleProps = useCallback(
    (edge: ResizeEdge) => ({
      onPointerDown: (event: ReactPointerEvent<HTMLElement>) => {
        if (!interactive || minimizedRef.current || event.button !== 0) return
        if (activeInteractionCleanupRef.current) return
        event.stopPropagation()
        event.preventDefault()
        bringToFront()

        const el = windowRef.current
        if (!el) return

        const handle = event.currentTarget
        const pointerId = event.pointerId
        const startX = event.clientX
        const startY = event.clientY
        const bounds = readViewportBounds(boundsRef, margin)
        const defSize = defaultSizeRef.current
        const minS = minSizeRef.current
        const maxS = maxSizeRef.current
        const startSize = readElementSize(el, customSizeRef.current, defSize)
        const maxAvailableW = centered
          ? bounds.width - margin * 2
          : Math.max(minS?.width ?? 180, bounds.width - posRef.current.x - margin)
        const maxAvailableH = centered
          ? bounds.height - margin * 2
          : Math.max(minS?.height ?? 120, bounds.height - posRef.current.y - margin)
        const effectiveMax: Partial<Size> = {
          width: Math.min(maxS?.width ?? Infinity, maxAvailableW),
          height: Math.min(maxS?.height ?? Infinity, maxAvailableH),
        }

        let currentSize = { ...startSize }

        try {
          handle.setPointerCapture?.(pointerId)
        } catch {
          /* jsdom fallback */
        }

        const matchesPointer = (ev: PointerEvent) =>
          ev.pointerId === undefined || pointerId === undefined || ev.pointerId === pointerId

        const onMove = (moveEvent: PointerEvent) => {
          if (!matchesPointer(moveEvent)) return
          const dx = moveEvent.clientX - startX
          const dy = moveEvent.clientY - startY
          const next = clampWindowSize(
            {
              width: edge === 'e' || edge === 'se' ? startSize.width + dx : startSize.width,
              height: edge === 's' || edge === 'se' ? startSize.height + dy : startSize.height,
            },
            minS,
            effectiveMax,
            bounds,
          )
          currentSize = next
          if (edge === 'e' || edge === 'se') {
            el.style.width = `${next.width}px`
            el.style.maxWidth = 'none'
          }
          if (edge === 's' || edge === 'se') el.style.height = `${next.height}px`

          if (onResizeFrameRef.current && resizeRafRef.current === null) {
            resizeRafRef.current = requestAnimationFrame(() => {
              resizeRafRef.current = null
              onResizeFrameRef.current?.(currentSize)
            })
          }
        }

        const detach = () => {
          window.removeEventListener('pointermove', onMove)
          window.removeEventListener('pointerup', onEnd)
          window.removeEventListener('pointercancel', onEnd)
          try {
            if (handle.hasPointerCapture?.(pointerId)) handle.releasePointerCapture(pointerId)
          } catch {
            /* Ignore */
          }
          if (activeInteractionCleanupRef.current === detach) {
            activeInteractionCleanupRef.current = null
          }
        }

        const onEnd = (endEvent: PointerEvent) => {
          if (!matchesPointer(endEvent)) return
          detach()
          customSizeRef.current = currentSize
          persistCurrent(posRef.current)
          onResizeFrameRef.current?.(currentSize)
        }

        activeInteractionCleanupRef.current = detach
        window.addEventListener('pointermove', onMove)
        window.addEventListener('pointerup', onEnd)
        window.addEventListener('pointercancel', onEnd)
      },
      onDoubleClick: (event: ReactMouseEvent<HTMLElement>) => {
        if (!interactive) return
        event.stopPropagation()
        const el = windowRef.current
        if (!el) return
        const defSize = defaultSizeRef.current
        customSizeRef.current = null
        if (defSize?.width !== undefined) el.style.width = `${defSize.width}px`
        else el.style.removeProperty('width')
        el.style.removeProperty('max-width')
        if (defSize?.height !== undefined) el.style.height = `${defSize.height}px`
        else el.style.removeProperty('height')
        const size = readElementSize(el, null, defSize)
        persistCurrent(posRef.current)
        onResizeFrameRef.current?.(size)
        setAnnouncement('Tamaño restaurado')
      },
      onKeyDown: (event: ReactKeyboardEvent<HTMLElement>) => {
        if (!interactive || minimizedRef.current) return
        if (event.ctrlKey || event.metaKey || event.altKey) return
        const el = windowRef.current
        if (!el) return
        const step = event.shiftKey ? 48 : 16
        let dw = 0
        let dh = 0
        if ((edge === 'e' || edge === 'se') && event.key === 'ArrowLeft') dw = -step
        else if ((edge === 'e' || edge === 'se') && event.key === 'ArrowRight') dw = step
        else if ((edge === 's' || edge === 'se') && event.key === 'ArrowUp') dh = -step
        else if ((edge === 's' || edge === 'se') && event.key === 'ArrowDown') dh = step
        else return

        event.preventDefault()
        const bounds = readViewportBounds(boundsRef, margin)
        const current = readElementSize(el, customSizeRef.current, defaultSizeRef.current)
        const next = clampWindowSize(
          { width: current.width + dw, height: current.height + dh },
          minSizeRef.current,
          maxSizeRef.current,
          bounds,
        )
        customSizeRef.current = next
        if (dw !== 0) {
          el.style.width = `${next.width}px`
          el.style.maxWidth = 'none'
        }
        if (dh !== 0) el.style.height = `${next.height}px`
        persistCurrent(posRef.current)
        onResizeFrameRef.current?.(next)
        setAnnouncement(`Tamaño ${next.width} por ${next.height}`)
      },
    }),
    [boundsRef, bringToFront, centered, interactive, margin, persistCurrent],
  )

  const zIndex = workspace
    ? workspace.zIndexOf(id, layer)
    : layer === 'modal'
      ? MODAL_Z_BASE
      : FLOATING_Z_BASE
  const isFocused = workspace ? workspace.focusedId === id : false

  const isFocusedRef = useRef(isFocused)
  isFocusedRef.current = isFocused
  const focusedIdRef = useRef(workspace?.focusedId ?? null)
  focusedIdRef.current = workspace?.focusedId ?? null

  /* Keep spatial metadata attributes synced on the window root for z-ordered keyboard dispatch. */
  useLayoutEffect(() => {
    const el = windowRef.current
    if (!el) return
    if (interactive && detached !== false && layer === 'floating' && onClose) {
      el.dataset.spatialClosable = 'true'
    } else {
      delete el.dataset.spatialClosable
    }
    if (interactive && detached !== false && customized) {
      el.dataset.spatialCustomized = 'true'
    } else {
      delete el.dataset.spatialCustomized
    }
  }, [customized, detached, interactive, layer, onClose])

  /* Window-level keyboard shortcuts for floating windows & draggable dialogs:
     - `Esc`: closes the topmost closable floating window when no modal/palette takes precedence
     - `R`: resets the focused window (or topmost open customized floating window) outside inputs
     - `Arrow` / `Shift+Arrow`: moves the window when focus is on the root container itself */
  useEffect(() => {
    if (!interactive || detached === false) return

    const onWindowKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing) return
      const el = windowRef.current
      if (!el) return

      /* Command palette owns keyboard input while open. */
      if (document.querySelector(TOP_PALETTE_SELECTOR)) return

      /* Active modal dialogs take strict precedence over background floating windows. */
      const modals = Array.from(document.querySelectorAll<HTMLElement>(MODAL_SELECTOR))
      if (modals.length > 0) {
        if (layer !== 'modal' || !isTopmostElement(el, modals)) return
      }

      if (event.key === 'Escape') {
        if (layer !== 'floating' || !onCloseRef.current) return
        const closables = Array.from(
          document.querySelectorAll<HTMLElement>('[data-spatial-closable="true"]'),
        )
        if (!isTopmostElement(el, closables)) return
        event.preventDefault()
        onCloseRef.current()
        return
      }

      /* Never hijack browser combos (Ctrl+R reload, Alt+Arrow navigation/reorder, Cmd+...). */
      if (event.ctrlKey || event.metaKey || event.altKey) return
      if (isEditableElement(event.target)) return

      if (
        event.key === 'ArrowLeft' ||
        event.key === 'ArrowRight' ||
        event.key === 'ArrowUp' ||
        event.key === 'ArrowDown'
      ) {
        if (event.target !== el) return
        const step = event.shiftKey ? 48 : 16
        const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0
        const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0
        event.preventDefault()
        nudgeBy(dx, dy)
        return
      }

      if (event.key === 'r' || event.key === 'R') {
        if (layer === 'modal') {
          event.preventDefault()
          reset({ animate: true })
          return
        }

        const targetInsideSelf = event.target instanceof Node && el.contains(event.target)
        const targetInsideAnyWindow =
          event.target instanceof Element && Boolean(event.target.closest('[data-window-id]'))
        if (targetInsideAnyWindow && !targetInsideSelf) return

        const activeFocusedId = focusedIdRef.current
        const hasMountedFocusedWindow =
          activeFocusedId !== null &&
          Array.from(document.querySelectorAll<HTMLElement>('[data-window-id]')).some(
            (node) => node.dataset.windowId === activeFocusedId,
          )

        const shouldReset =
          targetInsideSelf ||
          isFocusedRef.current ||
          (!hasMountedFocusedWindow &&
            customizedRef.current &&
            isTopmostElement(
              el,
              Array.from(
                document.querySelectorAll<HTMLElement>(
                  '[data-window-id][data-spatial-customized="true"]:not([aria-modal="true"])',
                ),
              ),
            ))

        if (!shouldReset) return
        event.preventDefault()
        reset({ animate: true })
      }
    }

    window.addEventListener('keydown', onWindowKeyDown)
    return () => window.removeEventListener('keydown', onWindowKeyDown)
  }, [detached, interactive, layer, nudgeBy, reset])

  return {
    windowRef,
    zIndex,
    isFocused,
    isMobileFallback,
    minimized,
    customized,
    setMinimized,
    toggleMinimized,
    bringToFront,
    setPosition,
    getPosition,
    reset,
    titlebarProps: {
      onPointerDown: onTitlebarPointerDown,
      onDoubleClick: handleTitlebarDoubleClick,
      onKeyDown: onTitlebarKeyDown,
    },
    getResizeHandleProps,
    announcement,
    wasDraggingRef,
  }
}
