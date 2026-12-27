import { GripHorizontal, Maximize2, Minus, Pin, RotateCcw, X } from 'lucide-react'
import type { ReactNode, RefObject } from 'react'

import { cn } from '@/lib/cn'
import type { Bounds, Point, ResizeEdge, Size, WindowLayer } from '@/lib/spatial'

import { useFloatingWindow } from './useFloatingWindow'

export interface FloatingWindowProps {
  id: string
  title: ReactNode
  /** Accessible name for the window region/dialog; defaults to string `title` or `id`. */
  ariaLabel?: string
  /** Optional leading micro-icon rendered inside the titlebar. */
  icon?: ReactNode
  /** Optional compact status badge/telemetry chip that stays visible when minimized into a pill. */
  badge?: ReactNode
  /** Extra micro-controls rendered on the right side of the titlebar (`data-no-drag`). */
  headerActions?: ReactNode
  /** Bounds container ref (e.g. `.map-viewport`); omit to bound against the browser viewport. */
  boundsRef?: RefObject<HTMLElement | null>
  /** Default `(x, y)` anchor computed from bounds and element size. */
  defaultPosition: (bounds: Bounds, size: Size) => Point
  defaultSize?: { width: number; height?: number }
  minSize?: Partial<Size>
  maxSize?: Partial<Size>
  /** Enabled resize edges on desktop (e.g. `['e', 'se']`). Default `[]`. */
  resizable?: readonly ResizeEdge[]
  /** Snap magnetically to horizontal center as well as edges (ideal for bottom docks). */
  snapCenterX?: boolean
  /** Persist coordinates, size and minimized pill state to `meteoml.spatial.v1`. Default true. */
  persist?: boolean
  /** Inner clamping margin in px. Default 12. */
  margin?: number
  /** Allow collapsing into a draggable pill via double-click or minus button. Default true. */
  minimizable?: boolean
  defaultMinimized?: boolean
  /** Optional close button handler. */
  onClose?: () => void
  /** Optional re-pin button handler (e.g. detached StationPopup springing back to marker). */
  onRepin?: () => void
  /** Show quiet reset-position micro-button once the user customizes the window. Default true. */
  showResetButton?: boolean
  /** External detach control for surfaces that start pinned to an anchor (e.g. map markers). */
  detached?: boolean
  onDetach?: (currentPos: Point) => void
  onResizeFrame?: (size: Size) => void
  /** Force non-draggable inline mode. */
  disabled?: boolean
  /** Custom element rendered automatically on `< 768px` viewports or coarse touch pointers. */
  mobileFallback?: ReactNode
  /** CSS positioning strategy (`absolute` inside `boundsRef`, `fixed` for viewport). */
  positionMode?: 'absolute' | 'fixed'
  layer?: WindowLayer
  role?: 'region' | 'dialog' | 'complementary'
  className?: string
  bodyClassName?: string
  children: ReactNode
}

const MICRO_BUTTON_CLASS =
  'inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-control text-fg-3 hover:bg-panel-2 hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent pointer-coarse:h-11 pointer-coarse:w-11'

/**
 * Editorial floating desktop window with zero-rerender 60-120 fps pointer-capture
 * `translate3d` dragging, 16 px magnetic edge/sibling snapping, interruptible
 * spring release, double-click pill minimization, optional edge/corner resize,
 * keyboard movement, and automatic mobile fallback.
 */
export function FloatingWindow({
  id,
  title,
  ariaLabel,
  icon,
  badge,
  headerActions,
  boundsRef,
  defaultPosition,
  defaultSize,
  minSize,
  maxSize,
  resizable = [],
  snapCenterX = false,
  persist = true,
  margin,
  minimizable = true,
  defaultMinimized = false,
  onClose,
  onRepin,
  showResetButton = true,
  detached,
  onDetach,
  onResizeFrame,
  disabled = false,
  mobileFallback,
  positionMode,
  layer = 'floating',
  role = 'region',
  className,
  bodyClassName,
  children,
}: FloatingWindowProps) {
  const win = useFloatingWindow({
    id,
    boundsRef,
    defaultPosition,
    defaultSize,
    minSize,
    maxSize,
    positioning: 'transform',
    snapCenterX,
    disabled,
    persist,
    margin,
    detached,
    onDetach,
    onResizeFrame,
    onClose,
    defaultMinimized,
    onTitlebarDoubleClick: minimizable ? undefined : () => win.reset({ animate: true }),
    layer,
  })

  const label = ariaLabel ?? (typeof title === 'string' ? title : id)

  /* Clean mobile/coarse fallback: never trap or clip touch users with floating windows. */
  if (win.isMobileFallback && mobileFallback !== undefined) {
    return <>{mobileFallback}</>
  }

  const interactive = !disabled && !win.isMobileFallback
  const mode = positionMode ?? (boundsRef ? 'absolute' : 'fixed')
  const showResize = interactive && !win.minimized && resizable.length > 0

  return (
    <div
      ref={win.windowRef}
      role={role}
      aria-label={label}
      tabIndex={interactive ? -1 : undefined}
      data-window-id={id}
      data-focused={win.isFocused ? 'true' : 'false'}
      data-minimized={win.minimized ? 'true' : 'false'}
      onPointerDownCapture={win.bringToFront}
      onFocusCapture={win.bringToFront}
      style={
        interactive
          ? {
              zIndex: win.zIndex,
              width: win.minimized ? undefined : defaultSize?.width,
              height: win.minimized ? undefined : defaultSize?.height,
            }
          : undefined
      }
      className={cn(
        'spatial-window flex flex-col rounded-panel border bg-panel shadow-window focus:outline-none',
        interactive ? (mode === 'fixed' ? 'fixed left-0 top-0' : 'absolute left-0 top-0') : 'relative w-full',
        win.isFocused ? 'border-line-strong' : 'border-line',
        win.minimized && interactive && 'w-auto max-w-[280px]',
        className,
      )}
    >
      <div
        data-spatial-titlebar="true"
        tabIndex={interactive ? 0 : undefined}
        aria-label={
          interactive
            ? `${label}: arrastra o usa flechas para mover, doble clic para ${win.minimized ? 'expandir' : 'minimizar'}, R para restaurar`
            : undefined
        }
        {...win.titlebarProps}
        className={cn(
          'flex h-8 shrink-0 items-center justify-between gap-2 bg-panel-2/60 px-2.5 select-none',
          !win.minimized && 'border-b border-line',
          interactive && 'cursor-grab touch-none active:cursor-grabbing',
          'focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent',
        )}
      >
        <div className="flex min-w-0 items-center gap-1.5">
          {interactive ? (
            <GripHorizontal aria-hidden="true" className="h-3.5 w-3.5 shrink-0 text-fg-3" />
          ) : null}
          {icon ? <span className="shrink-0 text-fg-3">{icon}</span> : null}
          <span className="truncate text-label font-semibold text-fg">{title}</span>
          {badge ? <span className="shrink-0">{badge}</span> : null}
        </div>

        <div data-no-drag="true" className="flex shrink-0 items-center gap-0.5">
          {headerActions}
          {onRepin ? (
            <button
              type="button"
              onClick={onRepin}
              aria-label="Fijar ventana"
              title="Fijar al marcador"
              className={MICRO_BUTTON_CLASS}
            >
              <Pin aria-hidden="true" className="h-3.5 w-3.5" />
            </button>
          ) : null}
          {interactive && showResetButton && win.customized ? (
            <button
              type="button"
              onClick={() => win.reset({ animate: true })}
              aria-label="Restaurar posición"
              title="Restaurar posición (R)"
              className={MICRO_BUTTON_CLASS}
            >
              <RotateCcw aria-hidden="true" className="h-3.5 w-3.5" />
            </button>
          ) : null}
          {minimizable ? (
            <button
              type="button"
              onClick={win.toggleMinimized}
              aria-label={win.minimized ? 'Expandir ventana' : 'Minimizar ventana'}
              aria-expanded={!win.minimized}
              title={win.minimized ? 'Expandir' : 'Minimizar (doble clic)'}
              className={MICRO_BUTTON_CLASS}
            >
              {win.minimized ? (
                <Maximize2 aria-hidden="true" className="h-3.5 w-3.5" />
              ) : (
                <Minus aria-hidden="true" className="h-3.5 w-3.5" />
              )}
            </button>
          ) : null}
          {onClose ? (
            <button
              type="button"
              onClick={onClose}
              aria-label="Cerrar ventana"
              title="Cerrar (Esc)"
              className={MICRO_BUTTON_CLASS}
            >
              <X aria-hidden="true" className="h-3.5 w-3.5" />
            </button>
          ) : null}
        </div>
      </div>

      {!win.minimized ? (
        <div className={cn('min-h-0 flex-1 overflow-auto overscroll-contain', bodyClassName)}>
          {children}
        </div>
      ) : null}

      {showResize && resizable.includes('e') ? (
        <div
          role="separator"
          tabIndex={0}
          aria-orientation="vertical"
          aria-label={`Redimensionar ancho de ${label}`}
          title="Arrastra para ajustar ancho · doble clic para restaurar"
          {...win.getResizeHandleProps('e')}
          className="absolute -right-1.5 top-2 bottom-2 z-20 w-3 cursor-ew-resize touch-none select-none"
        />
      ) : null}

      {showResize && resizable.includes('s') ? (
        <div
          role="separator"
          tabIndex={0}
          aria-orientation="horizontal"
          aria-label={`Redimensionar alto de ${label}`}
          title="Arrastra para ajustar alto · doble clic para restaurar"
          {...win.getResizeHandleProps('s')}
          className="absolute -bottom-1.5 left-2 right-2 z-20 h-3 cursor-ns-resize touch-none select-none"
        />
      ) : null}

      {showResize && resizable.includes('se') ? (
        <div
          role="separator"
          tabIndex={0}
          aria-label={`Redimensionar ${label}`}
          title="Arrastra para redimensionar · doble clic para restaurar"
          {...win.getResizeHandleProps('se')}
          className="absolute -bottom-1 -right-1 z-20 flex h-3.5 w-3.5 cursor-nwse-resize items-end justify-end touch-none select-none text-fg-3/70 hover:text-accent"
        >
          <svg aria-hidden="true" viewBox="0 0 10 10" className="h-2.5 w-2.5" fill="none">
            <path d="M9 3L3 9M9 6.5L6.5 9" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" />
          </svg>
        </div>
      ) : null}

      <p role="status" aria-live="polite" className="sr-only">
        {win.announcement}
      </p>
    </div>
  )
}
