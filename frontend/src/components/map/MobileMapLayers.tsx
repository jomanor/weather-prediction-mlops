import { Layers, X } from 'lucide-react'
import { createPortal } from 'react-dom'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import {
  SPRING_PRESETS,
  animateSpring,
  projectMomentum,
  rubberband,
  type SpringAnimation,
} from '@/lib/spring'

import { LayerStudioContent, motionEnabled, type MapLayersControlProps } from './MapLayersControl'

export const SHEET_ID = 'map-layers-sheet'

export interface MobileMapLayersProps extends MapLayersControlProps {
  /** Reads the real map top so `full` starts below its controls (v3 §5.1). */
  map?: { getContainer(): HTMLElement } | null
}

const PEEK_HEIGHT = 144
const DISMISS_VELOCITY = 0.7
const DISMISS_DISTANCE = 64
const DETENT_TEXT = ['Reducida', 'Media', 'Completa'] as const

interface SheetGeometry {
  full: number
  half: number
  peek: number
  top: number
}

interface SheetDrag {
  pointerId: number
  startY: number
  startTranslate: number
  samples: Array<{ time: number; y: number }>
  last: number
  moved: boolean
}

/** Sheet displacement for one detent: 0 = peek, 1 = half, 2 = full. */
function translateFor(detent: number, geometry: SheetGeometry): number {
  if (detent === 2) return 0
  if (detent === 1) return geometry.full - geometry.half
  return geometry.full - geometry.peek
}

function nearestDetent(value: number, geometry: SheetGeometry): number {
  let best = 0
  let distance = Number.POSITIVE_INFINITY
  for (let detent = 0; detent < 3; detent += 1) {
    const candidate = Math.abs(translateFor(detent, geometry) - value)
    if (candidate < distance) {
      best = detent
      distance = candidate
    }
  }
  return best
}

/**
 * Phone (`< sm`): non-modal, 1:1 direct-manipulation bottom sheet with three
 * detents, symmetric spring enter/exit, Apple momentum projection and
 * asymptotic rubber-banding. Writes `style.top` and `style.transform` directly
 * (never mutating inherited CSS custom properties on descendants).
 */
export function MobileMapLayers({ map, ...settings }: MobileMapLayersProps) {
  const [open, setOpen] = useState(false)
  const [detent, setDetent] = useState(1)
  const detentRef = useRef(1)
  const sheetRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  const geometryRef = useRef<SheetGeometry>({
    full: 0,
    half: 0,
    peek: PEEK_HEIGHT,
    top: PEEK_HEIGHT,
  })
  const translateRef = useRef(4096)
  const springRef = useRef<SpringAnimation | null>(null)
  const dragRef = useRef<SheetDrag | null>(null)
  const listenersRef = useRef<(() => void) | null>(null)
  const frameRef = useRef<number | null>(null)
  const returnFocus = useRef(false)
  const enteringRef = useRef(false)
  const closingRef = useRef(false)

  const applyTranslate = useCallback((value: number) => {
    translateRef.current = value
    if (sheetRef.current) {
      sheetRef.current.style.transform = `translate3d(0, ${value}px, 0)`
    }
  }, [])

  const animateTo = useCallback(
    (to: number, velocity: number, done?: () => void) => {
      springRef.current?.cancel()
      if (!motionEnabled()) {
        applyTranslate(to)
        done?.()
        return
      }
      /* Only momentum-carrying flicks get subtle under-damping; button snaps are critically damped. */
      const preset =
        Math.abs(velocity) > 0.4 ? SPRING_PRESETS.sheetFlick : SPRING_PRESETS.sheetSnap
      springRef.current = animateSpring({
        from: translateRef.current,
        to,
        velocity,
        stiffness: preset.stiffness,
        damping: preset.damping,
        onUpdate: applyTranslate,
        onSettled: () => {
          springRef.current = null
          done?.()
        },
      })
    },
    [applyTranslate],
  )

  /* One measure per open/resize, writing direct `style.top` instead of an
     inherited CSS variable so descendant list rows never trigger style recalc. */
  const measure = useCallback(
    (shouldAnimateEnter = false) => {
      const sheet = sheetRef.current
      if (!sheet) return
      const mapTop =
        map && typeof map.getContainer === 'function'
          ? map.getContainer().getBoundingClientRect().top
          : 0
      const navHeight = 64
      const usable = window.innerHeight - navHeight
      const top = Math.max(
        PEEK_HEIGHT,
        Math.min(mapTop + PEEK_HEIGHT, usable - PEEK_HEIGHT - 240),
      )
      sheet.style.top = `${top}px`
      const full = Math.max(PEEK_HEIGHT + 240, usable - top)
      const half = Math.min(Math.max(320, Math.min(window.innerHeight * 0.5, 480)), full - 80)
      geometryRef.current = { full, half, peek: Math.min(PEEK_HEIGHT, full), top }

      const target = translateFor(detentRef.current, geometryRef.current)
      if (shouldAnimateEnter && motionEnabled()) {
        applyTranslate(full)
        animateTo(target, 0)
      } else {
        applyTranslate(target)
      }
    },
    [animateTo, applyTranslate, map],
  )

  useLayoutEffect(() => {
    if (!open) return
    const animateEnter = enteringRef.current
    enteringRef.current = false
    measure(animateEnter)
  }, [open, measure])

  const finishClose = useCallback(() => {
    closingRef.current = false
    returnFocus.current = true
    setOpen(false)
  }, [])

  const requestClose = useCallback(() => {
    if (closingRef.current) return
    listenersRef.current?.()
    listenersRef.current = null
    dragRef.current = null
    closingRef.current = true
    animateTo(geometryRef.current.full, 0, finishClose)
  }, [animateTo, finishClose])

  /* Escape closes from anywhere while the sheet is open. StationPopup listens
     in capture phase and stops immediate propagation when open, so Escape always
     dismisses the topmost surface first. */
  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      requestClose()
    }
    window.addEventListener('keydown', onKeyDown)
    closeRef.current?.focus({ preventScroll: true })
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open, requestClose])

  useLayoutEffect(() => {
    if (open) return
    if (!returnFocus.current) return
    returnFocus.current = false
    triggerRef.current?.focus()
  }, [open])

  useEffect(() => {
    return () => {
      springRef.current?.cancel()
      listenersRef.current?.()
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    const schedule = () => {
      if (frameRef.current !== null) return
      frameRef.current = requestAnimationFrame(() => {
        frameRef.current = null
        if (!dragRef.current && !closingRef.current) measure(false)
      })
    }
    window.addEventListener('resize', schedule)
    window.addEventListener('scroll', schedule, { passive: true })
    return () => {
      window.removeEventListener('resize', schedule)
      window.removeEventListener('scroll', schedule)
      if (frameRef.current !== null) cancelAnimationFrame(frameRef.current)
      frameRef.current = null
    }
  }, [open, measure])

  const settle = useCallback(
    (translate: number, velocity: number) => {
      const geometry = geometryRef.current
      const current = detentRef.current
      const peekTranslate = translateFor(0, geometry)
      const projected = translate + projectMomentum(velocity, 0.996)

      /* Dismiss on distance from peek, velocity flick from peek, or strong
         momentum projection past the dismissal threshold from any detent. */
      const dismissFromPeek =
        current === 0 &&
        (translate > peekTranslate + DISMISS_DISTANCE || velocity > DISMISS_VELOCITY)
      const dismissByMomentum =
        velocity > 0.35 && projected > peekTranslate + DISMISS_DISTANCE * 1.4

      if (dismissFromPeek || dismissByMomentum) {
        closingRef.current = true
        animateTo(geometry.full, velocity, finishClose)
        return
      }

      const next = nearestDetent(projected, geometry)
      detentRef.current = next
      setDetent(next)
      animateTo(translateFor(next, geometry), velocity)
    },
    [animateTo, finishClose],
  )

  const onDragStart = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || event.isPrimary === false) return
    /* Allow tapping the X button inside the draggable header without hijacking it. */
    if ((event.target as Element | null)?.closest('button')) return
    event.preventDefault()
    event.stopPropagation()
    /* Interruptibility: catching the sheet mid-close cancels the exit seamlessly. */
    closingRef.current = false
    springRef.current?.cancel()
    springRef.current = null
    event.currentTarget.setPointerCapture?.(event.pointerId)
    const time = Number.isFinite(event.timeStamp) ? event.timeStamp : performance.now()
    dragRef.current = {
      pointerId: event.pointerId,
      startY: event.clientY,
      startTranslate: translateRef.current,
      samples: [{ time, y: event.clientY }],
      last: translateRef.current,
      moved: false,
    }
    const cleanup = () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', handlePointerUp)
      window.removeEventListener('pointercancel', handlePointerCancel)
    }
    listenersRef.current = cleanup
    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerUp)
    window.addEventListener('pointercancel', handlePointerCancel)
  }

  const handlePointerMove = (event: PointerEvent) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    const time = Number.isFinite(event.timeStamp) ? event.timeStamp : performance.now()
    state.samples.push({ time, y: event.clientY })
    while (state.samples.length > 2 && time - state.samples[0].time > 120) {
      state.samples.shift()
    }
    const geometry = geometryRef.current
    let value = state.startTranslate + (event.clientY - state.startY)
    const maximum = geometry.full - geometry.peek
    /* Asymptotic rubber-banding: progressive resistance, never a hard brick wall. */
    if (value < 0) value = rubberband(value, 140, 0.55)
    else if (value > maximum) value = maximum + rubberband(value - maximum, 180, 0.55)
    state.last = value
    state.moved = true
    applyTranslate(value)
  }

  const releaseDrag = () => {
    listenersRef.current?.()
    listenersRef.current = null
    dragRef.current = null
  }

  const handlePointerUp = (event: PointerEvent) => {
    const state = dragRef.current
    if (!state || event.pointerId !== state.pointerId) return
    const first = state.samples[0]
    const last = state.samples[state.samples.length - 1]
    const velocity =
      first && last && last.time > first.time ? (last.y - first.y) / (last.time - first.time) : 0
    const value = state.last
    releaseDrag()
    settle(value, velocity)
  }

  const handlePointerCancel = () => {
    const state = dragRef.current
    releaseDrag()
    if (!state) return
    animateTo(translateFor(detentRef.current, geometryRef.current), 0)
  }

  const onHandleKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    let next: number
    if (event.key === 'ArrowUp') next = Math.min(2, detentRef.current + 1)
    else if (event.key === 'ArrowDown') next = Math.max(0, detentRef.current - 1)
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = 2
    else return
    event.preventDefault()
    detentRef.current = next
    setDetent(next)
    animateTo(translateFor(next, geometryRef.current), 0)
  }

  const openSheet = () => {
    closingRef.current = false
    returnFocus.current = false
    enteringRef.current = true
    detentRef.current = 1
    setDetent(1)
    translateRef.current = 4096
    setOpen(true)
  }

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        onClick={openSheet}
        aria-label="Capas"
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-controls={open ? SHEET_ID : undefined}
        className="absolute left-3 top-3 z-20 inline-flex h-11 w-11 items-center justify-center rounded-control border border-line bg-panel text-fg shadow-ui transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none md:hidden"
      >
        <Layers aria-hidden className="h-4 w-4" />
      </button>

      {open
        ? createPortal(
            <div
              ref={sheetRef}
              id={SHEET_ID}
              role="dialog"
              aria-label="Capas del mapa"
              data-detent={detent}
              style={{
                top: `${PEEK_HEIGHT}px`,
                bottom: 'calc(var(--nav-h) + var(--safe-bottom))',
                transform: `translate3d(0, ${translateRef.current}px, 0)`,
              }}
              className="map-sheet fixed inset-x-0 z-40 flex select-none flex-col overflow-hidden rounded-t-panel border-t border-line bg-panel shadow-sheet md:hidden"
            >
              <div
                role="slider"
                tabIndex={0}
                aria-label="Altura del panel de capas"
                aria-orientation="vertical"
                aria-valuemin={0}
                aria-valuemax={2}
                aria-valuenow={detent}
                aria-valuetext={DETENT_TEXT[detent]}
                onPointerDown={onDragStart}
                onKeyDown={onHandleKeyDown}
                className="flex h-11 shrink-0 cursor-ns-resize touch-none items-center justify-center focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                <span aria-hidden="true" className="h-1 w-9 rounded-full bg-line-strong" />
              </div>

              <div
                onPointerDown={onDragStart}
                className="flex shrink-0 cursor-ns-resize touch-none items-center justify-between gap-2 px-4 pb-1"
              >
                <h2 className="text-h2 font-semibold text-fg">Capas</h2>
                <button
                  ref={closeRef}
                  type="button"
                  onClick={requestClose}
                  aria-label="Cerrar capas"
                  className="-mr-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none"
                >
                  <X aria-hidden className="h-4 w-4" />
                </button>
              </div>

              <div className="min-h-0 flex-1 touch-pan-y overflow-y-auto overscroll-contain px-4 pb-3">
                <LayerStudioContent idPrefix="layers-sheet" touch {...settings} />
              </div>
            </div>,
            document.body,
          )
        : null}
    </>
  )
}
