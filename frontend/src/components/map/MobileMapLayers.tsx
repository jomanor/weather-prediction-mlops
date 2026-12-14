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
import { animateSpring, type SpringAnimation } from '@/lib/spring'

import { LayerSettings, motionEnabled, type MapLayersControlProps } from './MapLayersControl'

export const SHEET_ID = 'map-layers-sheet'

export interface MobileMapLayersProps extends MapLayersControlProps {
  /** Reads the real map top so `full` starts below its controls (v3 §5.1). */
  map?: { getContainer(): HTMLElement } | null
}

const PEEK_HEIGHT = 144
const VELOCITY_STEP = 0.65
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
 * Phone (`< sm`): a non-modal, draggable bottom sheet with three detents
 * (v3 §5). It keeps the map usable — no backdrop, no `aria-modal` — and the
 * detents are `translateY` on a fixed-height box, never an animated `height`.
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

  const applyTranslate = useCallback((value: number) => {
    translateRef.current = value
    if (sheetRef.current) {
      sheetRef.current.style.transform = `translate3d(0, ${value}px, 0)`
    }
  }, [])

  /* One measure per open/resize, never per pointermove. `top` and `bottom`
     define the full box; the detents are only a displacement. */
  const measure = useCallback(() => {
    const sheet = sheetRef.current
    if (!sheet) return
    const mapTop =
      map && typeof map.getContainer === 'function'
        ? map.getContainer().getBoundingClientRect().top
        : 0
    /* Keep the map's own controls (top 12-56 px) visible, but never let the
       page's header position squeeze the sheet into a single usable detent:
       with the map low on the page, `mapTop + 144` left 248 px in an 844 px
       viewport, so "Media" and "Completa" were the same height. */
    const navHeight = 64
    const usable = window.innerHeight - navHeight
    const top = Math.max(
      PEEK_HEIGHT,
      Math.min(mapTop + PEEK_HEIGHT, usable - PEEK_HEIGHT - 240),
    )
    sheet.style.setProperty('--map-sheet-top', `${top}px`)
    const full = Math.max(PEEK_HEIGHT + 240, usable - top)
    /* Three distinct detents, always: half stays below full by at least 80 px. */
    const half = Math.min(Math.max(320, Math.min(window.innerHeight * 0.5, 480)), full - 80)
    geometryRef.current = { full, half, peek: Math.min(PEEK_HEIGHT, full), top }
    applyTranslate(translateFor(detentRef.current, geometryRef.current))
  }, [applyTranslate, map])

  useLayoutEffect(() => {
    if (!open) return
    measure()
  }, [open, measure])

  const requestClose = useCallback(() => {
    springRef.current?.cancel()
    springRef.current = null
    listenersRef.current?.()
    listenersRef.current = null
    dragRef.current = null
    returnFocus.current = true
    setOpen(false)
  }, [])

  /* Escape closes from anywhere while the sheet is open. Non-modal: focus is
     not trapped, and Escape returns to the trigger. */
  useEffect(() => {
    if (!open) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.preventDefault()
      requestClose()
    }
    window.addEventListener('keydown', onKeyDown)
    /* `preventScroll`: a fixed sheet inside the animated route container used
       to scroll the page when its close button took focus. */
    closeRef.current?.focus({ preventScroll: true })
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open, requestClose])

  useEffect(() => {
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
        if (!dragRef.current) measure()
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

  const animateTo = useCallback(
    (to: number, velocity: number, done?: () => void) => {
      springRef.current?.cancel()
      if (!motionEnabled()) {
        applyTranslate(to)
        done?.()
        return
      }
      springRef.current = animateSpring({
        from: translateRef.current,
        to,
        velocity,
        onUpdate: applyTranslate,
        onSettled: () => {
          springRef.current = null
          done?.()
        },
      })
    },
    [applyTranslate],
  )

  const settle = useCallback(
    (translate: number, velocity: number) => {
      const geometry = geometryRef.current
      const current = detentRef.current
      if (
        current === 0 &&
        (translate > translateFor(0, geometry) + DISMISS_DISTANCE ||
          velocity > DISMISS_VELOCITY)
      ) {
        animateTo(geometry.full, velocity, () => {
          returnFocus.current = true
          setOpen(false)
        })
        return
      }
      let next = current
      if (velocity > VELOCITY_STEP) next = Math.max(0, current - 1)
      else if (velocity < -VELOCITY_STEP) next = Math.min(2, current + 1)
      else next = nearestDetent(translate, geometry)
      detentRef.current = next
      setDetent(next)
      animateTo(translateFor(next, geometry), velocity)
    },
    [animateTo],
  )

  const onHandlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || event.isPrimary === false) return
    event.preventDefault()
    event.stopPropagation()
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
    if (value < 0) value = -Math.min(32, -value * 0.35)
    else if (value > maximum) value = maximum + Math.min(48, (value - maximum) * 0.35)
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
    returnFocus.current = false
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
        className="absolute left-3 top-3 z-10 inline-flex h-11 w-11 items-center justify-center rounded-control border border-line bg-panel text-fg shadow-ui hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent sm:hidden"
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
                top: 'var(--map-sheet-top, 144px)',
                bottom: 'calc(var(--nav-h) + var(--safe-bottom))',
                transform: `translate3d(0, ${translateRef.current}px, 0)`,
              }}
              className="map-sheet fixed inset-x-0 z-40 flex select-none flex-col overflow-hidden rounded-t-[4px] border-t border-line bg-panel shadow-sheet sm:hidden"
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
                onPointerDown={onHandlePointerDown}
                onKeyDown={onHandleKeyDown}
                className="flex h-11 shrink-0 cursor-ns-resize touch-none items-center justify-center focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                <span aria-hidden="true" className="h-1 w-9 rounded-full bg-line-strong" />
              </div>

              <div className="flex shrink-0 items-center justify-between gap-2 px-4 pb-1">
                <h2 className="text-h2 font-semibold text-fg">Capas</h2>
                <button
                  ref={closeRef}
                  type="button"
                  onClick={requestClose}
                  aria-label="Cerrar capas"
                  className="-mr-2 inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control text-fg-3 hover:text-fg focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                >
                  <X aria-hidden className="h-4 w-4" />
                </button>
              </div>

              <div className="min-h-0 flex-1 touch-pan-y overflow-y-auto overscroll-contain px-4 pb-3">
                <LayerSettings idPrefix="layers-sheet" touch {...settings} />
              </div>
            </div>,
            document.body,
          )
        : null}
    </>
  )
}
