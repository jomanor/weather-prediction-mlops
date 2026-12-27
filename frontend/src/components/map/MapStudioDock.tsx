import {
  GripHorizontal,
  Layers,
  Maximize2,
  Minimize2,
  PanelLeftClose,
  RotateCcw,
} from 'lucide-react'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react'

import { cn } from '@/lib/cn'
import { clamp } from '@/lib/format'
import { SPATIAL_RESET_EVENT } from '@/lib/spatial'
import { SPRING_PRESETS, animateSpring, rubberband, type SpringAnimation } from '@/lib/spring'

import { LAYER_CATALOG, layerById } from './layer-catalog'
import {
  LayerIcon,
  LayerStudioContent,
  motionEnabled,
  type MapLayersControlProps,
  type StudioTab,
} from './MapLayersControl'

/**
 * Full-bleed desktop Map Studio Dock (`md+`):
 *
 * - Collapsed: sleek floating Quick-Icon Rail (`left-3 top-3`) with 1-click
 *   toggles for the 6 signature layers (`wind`, `weather-fx`, `clouds`,
 *   `buildings`, `thermal`, `ml-skill`) + active count badge.
 * - Expanded: macOS-style draggable floating 3-tab Studio (`Explorar` /
 *   `Activas` / `Escena`), 0-re-render pointer-capture `translate3d` drag with
 *   viewport clamping + rubber-banding, double-click minimize-to-pill, and
 *   spring snap-home via `animateSpring`.
 */

export const STUDIO_UI_KEY = 'meteoml.map.studio.v2'
const STUDIO_UI_VERSION = 2

const QUICK_RAIL_IDS = [
  'wind',
  'weather-fx',
  'clouds',
  'buildings',
  'thermal',
  'ml-skill',
] as const

interface StudioUiState {
  open: boolean
  minimized: boolean
  x: number
  y: number
}

function defaultStudioUi(): StudioUiState {
  return { open: false, minimized: false, x: 0, y: 0 }
}

function readStudioUi(): StudioUiState {
  const fallback = defaultStudioUi()
  try {
    const raw = localStorage.getItem(STUDIO_UI_KEY)
    if (!raw) return fallback
    const parsed: unknown = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return fallback
    const record = parsed as Record<string, unknown>
    if (record.version !== STUDIO_UI_VERSION || typeof record.open !== 'boolean') {
      return fallback
    }
    return {
      open: record.open,
      minimized: record.minimized === true,
      x: typeof record.x === 'number' && Number.isFinite(record.x) ? Math.round(record.x) : 0,
      y: typeof record.y === 'number' && Number.isFinite(record.y) ? Math.round(record.y) : 0,
    }
  } catch {
    return fallback
  }
}

function writeStudioUi(ui: StudioUiState): void {
  try {
    localStorage.setItem(
      STUDIO_UI_KEY,
      JSON.stringify({
        version: STUDIO_UI_VERSION,
        open: ui.open,
        minimized: ui.minimized,
        x: Math.round(ui.x),
        y: Math.round(ui.y),
      }),
    )
  } catch {
    /* Private browsing: keep state in memory. */
  }
}

export interface MapStudioDockProps extends MapLayersControlProps {
  /** Initial studio tab when opened (defaults to `'explore'`). */
  defaultTab?: StudioTab
  /** Optional callback whenever open/docked state changes (e.g. probe clearance). */
  onOpenChange?: (open: boolean) => void
}

export function MapStudioDock({
  defaultTab = 'explore',
  onOpenChange,
  ...settings
}: MapStudioDockProps) {
  const [ui, setUi] = useState<StudioUiState>(readStudioUi)
  const panelRef = useRef<HTMLDivElement>(null)
  const expandButtonRef = useRef<HTMLButtonElement>(null)
  const collapseButtonRef = useRef<HTMLButtonElement>(null)
  const posRef = useRef({ x: ui.x, y: ui.y })
  const springXRef = useRef<SpringAnimation | null>(null)
  const springYRef = useRef<SpringAnimation | null>(null)
  const returnFocusToRail = useRef(false)
  const focusCollapseOnOpen = useRef(false)

  const catalog = settings.catalog ?? LAYER_CATALOG
  const activeCount = settings.layers.filter((pref) => {
    const spec = layerById(pref.id, catalog)
    return pref.visible && spec?.userToggle
  }).length
  const visibleMap = new Map(settings.layers.map((p) => [p.id, p.visible]))

  const applyPos = useCallback((x: number, y: number) => {
    posRef.current = { x, y }
    if (panelRef.current) {
      panelRef.current.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`
    }
  }, [])

  const cancelSprings = useCallback(() => {
    springXRef.current?.cancel()
    springYRef.current?.cancel()
    springXRef.current = null
    springYRef.current = null
  }, [])

  const commitUi = useCallback((updater: (prev: StudioUiState) => StudioUiState) => {
    setUi((prev) => {
      const next = updater(prev)
      writeStudioUi(next)
      return next
    })
  }, [])

  const reclamp = useCallback(() => {
    if (dragRef.current) return
    const el = panelRef.current
    const parent = el?.parentElement
    if (!el || !parent) return
    const pRect = parent.getBoundingClientRect()
    const eRect = el.getBoundingClientRect()
    if (pRect.width <= 0 || pRect.height <= 0 || eRect.width <= 0 || eRect.height <= 0) return
    const curX = posRef.current.x
    const curY = posRef.current.y
    const originLeft = eRect.left - curX
    const originTop = eRect.top - curY
    const minX = pRect.left + 8 - originLeft
    const maxX = Math.max(minX, pRect.right - 8 - eRect.width - originLeft)
    const minY = pRect.top + 8 - originTop
    const maxY = Math.max(minY, pRect.bottom - 8 - eRect.height - originTop)
    const clampedX = Math.round(clamp(curX, minX, maxX))
    const clampedY = Math.round(clamp(curY, minY, maxY))
    if (clampedX !== Math.round(curX) || clampedY !== Math.round(curY)) {
      cancelSprings()
      applyPos(clampedX, clampedY)
      commitUi((prev) =>
        prev.x === clampedX && prev.y === clampedY ? prev : { ...prev, x: clampedX, y: clampedY },
      )
    }
  }, [applyPos, cancelSprings, commitUi])

  useLayoutEffect(() => {
    applyPos(ui.x, ui.y)
    if (ui.open) reclamp()
    onOpenChange?.(ui.open && !ui.minimized && posRef.current.x === 0 && posRef.current.y === 0)
  }, [ui.open, ui.minimized, ui.x, ui.y, applyPos, reclamp, onOpenChange])

  useEffect(() => {
    if (!ui.open) return
    const el = panelRef.current
    const parent = el?.parentElement
    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(() => reclamp()) : null
    if (observer && parent) observer.observe(parent)
    if (observer && el) observer.observe(el)
    window.addEventListener('resize', reclamp)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', reclamp)
    }
  }, [ui.open, reclamp])

  useEffect(() => {
    if (ui.open && focusCollapseOnOpen.current) {
      focusCollapseOnOpen.current = false
      collapseButtonRef.current?.focus()
    } else if (!ui.open && returnFocusToRail.current) {
      returnFocusToRail.current = false
      expandButtonRef.current?.focus()
    }
  }, [ui.open])

  useEffect(() => () => cancelSprings(), [cancelSprings])

  const snapHome = useCallback(() => {
    cancelSprings()
    const { x, y } = posRef.current
    if (!motionEnabled() || (Math.abs(x) < 1 && Math.abs(y) < 1)) {
      applyPos(0, 0)
      commitUi((prev) => ({ ...prev, x: 0, y: 0 }))
      return
    }
    let curX = x
    let curY = y
    let settled = 0
    const onDone = () => {
      settled += 1
      if (settled === 2) {
        applyPos(0, 0)
        commitUi((prev) => ({ ...prev, x: 0, y: 0 }))
      }
    }
    springXRef.current = animateSpring({
      from: x,
      to: 0,
      stiffness: SPRING_PRESETS.sheetSnap.stiffness,
      damping: SPRING_PRESETS.sheetSnap.damping,
      onUpdate: (v) => {
        curX = v
        applyPos(curX, curY)
      },
      onSettled: onDone,
    })
    springYRef.current = animateSpring({
      from: y,
      to: 0,
      stiffness: SPRING_PRESETS.sheetSnap.stiffness,
      damping: SPRING_PRESETS.sheetSnap.damping,
      onUpdate: (v) => {
        curY = v
        applyPos(curX, curY)
      },
      onSettled: onDone,
    })
  }, [applyPos, cancelSprings, commitUi])

  /* Listen to global spatial-window reset event (`meteoml:spatial-reset`). */
  useEffect(() => {
    const onReset = () => {
      cancelSprings()
      applyPos(0, 0)
      commitUi((prev) => ({ ...prev, minimized: false, x: 0, y: 0 }))
    }
    window.addEventListener(SPATIAL_RESET_EVENT, onReset)
    return () => window.removeEventListener(SPATIAL_RESET_EVENT, onReset)
  }, [applyPos, cancelSprings, commitUi])

  const expandStudio = () => {
    focusCollapseOnOpen.current = true
    commitUi((prev) => ({ ...prev, open: true, minimized: false }))
  }

  const collapseStudio = () => {
    returnFocusToRail.current = true
    commitUi((prev) => ({ ...prev, open: false, minimized: false }))
  }

  const toggleMinimize = () => {
    commitUi((prev) => ({ ...prev, minimized: !prev.minimized }))
  }

  /* 60fps zero-re-render pointer-capture drag with rubber-band viewport clamping. */
  const dragRef = useRef<{
    pointerId: number
    startX: number
    startY: number
    baseX: number
    baseY: number
    minX: number
    maxX: number
    minY: number
    maxY: number
    moved: boolean
  } | null>(null)

  const onHeaderPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 || event.isPrimary === false) return
      if ((event.target as Element | null)?.closest('button')) return
      const el = panelRef.current
      if (!el) return
      cancelSprings()
      const parent = el.parentElement
      const pRect = parent?.getBoundingClientRect()
      const eRect = el.getBoundingClientRect()
      const hasParentBox = Boolean(pRect && pRect.width > 0 && pRect.height > 0)
      const curX = posRef.current.x
      const curY = posRef.current.y
      const originLeft = eRect.left - curX
      const originTop = eRect.top - curY
      const minX = hasParentBox ? pRect!.left + 8 - originLeft : 0
      const maxX = hasParentBox
        ? Math.max(minX, pRect!.right - 8 - (eRect.width || 312) - originLeft)
        : 900
      const minY = hasParentBox ? pRect!.top + 8 - originTop : 0
      const maxY = hasParentBox
        ? Math.max(minY, pRect!.bottom - 8 - (eRect.height || 320) - originTop)
        : 600

      event.currentTarget.setPointerCapture?.(event.pointerId)
      dragRef.current = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        baseX: curX,
        baseY: curY,
        minX,
        maxX,
        minY,
        maxY,
        moved: false,
      }
    },
    [cancelSprings],
  )

  const onHeaderPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const state = dragRef.current
      if (!state || event.pointerId !== state.pointerId) return
      const dx = event.clientX - state.startX
      const dy = event.clientY - state.startY
      if (!state.moved && Math.hypot(dx, dy) < 4) return
      state.moved = true
      const rawX = state.baseX + dx
      const rawY = state.baseY + dy
      const visX =
        rawX < state.minX
          ? state.minX + rubberband(rawX - state.minX, 44, 0.5)
          : rawX > state.maxX
            ? state.maxX + rubberband(rawX - state.maxX, 44, 0.5)
            : rawX
      const visY =
        rawY < state.minY
          ? state.minY + rubberband(rawY - state.minY, 44, 0.5)
          : rawY > state.maxY
            ? state.maxY + rubberband(rawY - state.maxY, 44, 0.5)
            : rawY
      applyPos(visX, visY)
    },
    [applyPos],
  )

  const finishHeaderDrag = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const state = dragRef.current
      if (!state || event.pointerId !== state.pointerId) return
      dragRef.current = null
      try {
        event.currentTarget.releasePointerCapture(event.pointerId)
      } catch {
        /* capture already released */
      }
      if (!state.moved) return
      let { minX, maxX, minY, maxY } = state
      const el = panelRef.current
      const pRect = el?.parentElement?.getBoundingClientRect()
      const eRect = el?.getBoundingClientRect()
      if (el && pRect && eRect && pRect.width > 0 && pRect.height > 0 && eRect.width > 0 && eRect.height > 0) {
        const originLeft = eRect.left - posRef.current.x
        const originTop = eRect.top - posRef.current.y
        minX = pRect.left + 8 - originLeft
        maxX = Math.max(minX, pRect.right - 8 - eRect.width - originLeft)
        minY = pRect.top + 8 - originTop
        maxY = Math.max(minY, pRect.bottom - 8 - eRect.height - originTop)
      }
      const targetX = Math.round(clamp(posRef.current.x, minX, maxX))
      const targetY = Math.round(clamp(posRef.current.y, minY, maxY))
      applyPos(targetX, targetY)
      commitUi((prev) => ({ ...prev, x: targetX, y: targetY }))
    },
    [applyPos, commitUi],
  )

  const movedAway = Math.abs(ui.x) > 4 || Math.abs(ui.y) > 4

  if (!ui.open) {
    /* Collapsed floating Quick-Icon Rail (full-bleed map canvas stays 100% open). */
    return (
      <div
        data-map-studio-rail=""
        className="absolute left-3 top-3 z-20 hidden w-11 flex-col items-center gap-1 rounded-panel border border-line bg-panel/95 p-1 shadow-window md:flex"
      >
        {QUICK_RAIL_IDS.map((id) => {
          const spec = layerById(id, catalog)
          if (!spec) return null
          const active = visibleMap.get(id) === true
          return (
            <button
              key={id}
              type="button"
              aria-label={`Alternar ${spec.label}`}
              aria-pressed={active}
              title={spec.label}
              onClick={() => settings.onVisibleChange(id, !active)}
              className={cn(
                'relative inline-flex h-9 w-9 items-center justify-center rounded-control transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none',
                active
                  ? 'bg-accent-soft text-fg'
                  : 'text-fg-2 hover:bg-panel-2 hover:text-fg',
              )}
            >
              {active ? (
                <span
                  aria-hidden="true"
                  className="absolute bottom-1.5 left-0 top-1.5 w-0.5 rounded-chip bg-accent"
                />
              ) : null}
              <LayerIcon icon={spec.icon} className={active ? 'text-accent' : undefined} />
            </button>
          )
        })}

        <span aria-hidden="true" className="my-0.5 h-px w-6 bg-line" />

        <button
          ref={expandButtonRef}
          type="button"
          onClick={expandStudio}
          aria-label="Abrir estudio de capas"
          aria-expanded={false}
          title="Abrir estudio de capas"
          className="relative inline-flex h-9 w-9 flex-col items-center justify-center rounded-control text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none"
        >
          <Layers aria-hidden className="h-4 w-4" />
          <span className="nums text-caption leading-none text-fg-3">{activeCount}</span>
        </button>
      </div>
    )
  }

  return (
    <div
      ref={panelRef}
      data-map-studio="open"
      data-minimized={ui.minimized ? 'true' : 'false'}
      style={{ transform: `translate3d(${Math.round(ui.x)}px, ${Math.round(ui.y)}px, 0)` }}
      onKeyDown={(event) => {
        if (event.defaultPrevented) return
        if (event.key === 'Escape') {
          if (panelRef.current?.querySelector('[data-dragging="true"]')) return
          event.preventDefault()
          collapseStudio()
          return
        }
        if (
          (event.key === 'r' || event.key === 'R') &&
          !event.ctrlKey &&
          !event.metaKey &&
          !event.altKey
        ) {
          const target = event.target as HTMLElement | null
          if (
            target &&
            (target.tagName === 'INPUT' ||
              target.tagName === 'TEXTAREA' ||
              target.tagName === 'SELECT' ||
              target.isContentEditable)
          ) {
            return
          }
          event.preventDefault()
          snapHome()
        }
      }}
      className={cn(
        'absolute left-3 top-3 z-20 hidden flex-col rounded-panel border border-line bg-panel/95 shadow-window md:flex',
        ui.minimized ? 'w-auto' : 'max-h-[calc(100%-108px)] w-[332px]',
      )}
    >
      {/* Draggable macOS-style titlebar; double-click minimizes to a sleek pill. */}
      <div
        data-studio-drag-handle=""
        onPointerDown={onHeaderPointerDown}
        onPointerMove={onHeaderPointerMove}
        onPointerUp={finishHeaderDrag}
        onPointerCancel={finishHeaderDrag}
        onLostPointerCapture={finishHeaderDrag}
        onDoubleClick={toggleMinimize}
        className={cn(
          'flex h-10 shrink-0 touch-none cursor-grab select-none items-center justify-between gap-1.5 px-2.5 active:cursor-grabbing',
          !ui.minimized && 'border-b border-line',
        )}
      >
        <div className="flex min-w-0 items-center gap-1.5">
          <GripHorizontal aria-hidden className="h-3.5 w-3.5 shrink-0 text-fg-3" />
          <h2 className="truncate text-label font-semibold text-fg">Estudio de capas</h2>
          <span className="nums rounded-chip bg-panel-2 px-1.5 py-0.5 text-caption font-medium text-fg-2">
            {activeCount}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-0.5">
          {movedAway ? (
            <button
              type="button"
              onClick={snapHome}
              aria-label="Restablecer posición del estudio"
              title="Restablecer posición"
              className="inline-flex h-7 w-7 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none"
            >
              <RotateCcw aria-hidden className="h-3.5 w-3.5" />
            </button>
          ) : null}

          <button
            type="button"
            onClick={toggleMinimize}
            aria-label={ui.minimized ? 'Restaurar estudio de capas' : 'Minimizar estudio de capas'}
            title={ui.minimized ? 'Restaurar' : 'Minimizar (doble clic)'}
            className="inline-flex h-7 w-7 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none"
          >
            {ui.minimized ? (
              <Maximize2 aria-hidden className="h-3.5 w-3.5" />
            ) : (
              <Minimize2 aria-hidden className="h-3.5 w-3.5" />
            )}
          </button>

          <button
            ref={collapseButtonRef}
            type="button"
            onClick={collapseStudio}
            aria-label="Contraer a barra rápida"
            title="Contraer"
            className="inline-flex h-7 w-7 items-center justify-center rounded-control text-fg-3 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:bg-panel-2 hover:text-fg active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent motion-reduce:transition-none"
          >
            <PanelLeftClose aria-hidden className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {!ui.minimized ? (
        <div
          data-layers-scroll=""
          className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-2.5 pt-2"
        >
          <LayerStudioContent idPrefix="studio-dock" defaultTab={defaultTab} {...settings} />
        </div>
      ) : null}
    </div>
  )
}
