import { GripHorizontal, RotateCcw, X } from 'lucide-react'
import {
  useEffect,
  useId,
  useRef,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
} from 'react'
import { createPortal } from 'react-dom'

import { cn } from '@/lib/cn'
import type { Size } from '@/lib/spatial'

import { useFloatingWindow } from './useFloatingWindow'

/** Every tabbable control the modal Tab trap cycles, in DOM order. */
const FOCUSABLE =
  'button:not([tabindex="-1"]), [href]:not([tabindex="-1"]), input:not([tabindex="-1"]), select:not([tabindex="-1"]), textarea:not([tabindex="-1"]), [tabindex]:not([tabindex="-1"])'

export interface DraggableDialogProps {
  id: string
  open: boolean
  onClose: () => void
  title: ReactNode
  subtitle?: ReactNode
  /** Optional accessible close button label (e.g. `"Cerrar clima"`). Default `"Cerrar"`. */
  closeLabel?: string
  /** Optional controlled dialog DOM id (matching the trigger's `aria-controls`). */
  panelId?: string
  /** Optional `data-testid` placed on the backdrop wrapper. */
  backdropTestId?: string
  /** Trigger element ref to restore focus to when the dialog closes. */
  returnFocusRef?: RefObject<HTMLElement | null>
  /** Extra controls placed inside the titlebar right cluster. */
  headerActions?: ReactNode
  /** Optional compact toolbar strip rendered directly under the titlebar. */
  toolbar?: ReactNode
  /** Tailwind max-width utility class. Default `'max-w-3xl'`. */
  maxWidthClassName?: string
  /** Enable corner `se` resize handle on desktop. Default true. */
  resizable?: boolean
  minSize?: Partial<Size>
  maxSize?: Partial<Size>
  /** Persist modal offset across sessions. Default false (re-opens centered). */
  persist?: boolean
  className?: string
  bodyClassName?: string
  children: ReactNode
}

const CENTER_ORIGIN = () => ({ x: 0, y: 0 })

/**
 * Reusable draggable & resizable modal shell:
 * - Uses CSS individual `translate` (`positioning="translate"`) so dragging
 *   composes cleanly with `@keyframes dialog-in` (`dialog-enter`) on `role="dialog"`.
 * - Double-clicking the grip titlebar smoothly springs the dialog back to center.
 * - Full modal contract: focus lands on the close button, Tab/Shift+Tab stay
 *   trapped inside, Escape and backdrop pointer-down close (ignoring post-drag
 *   releases), page scroll locks while open, and focus returns to the trigger.
 */
export function DraggableDialog({
  id,
  open,
  onClose,
  title,
  subtitle,
  closeLabel = 'Cerrar',
  panelId,
  backdropTestId,
  returnFocusRef,
  headerActions,
  toolbar,
  maxWidthClassName = 'max-w-3xl',
  resizable = true,
  minSize = { width: 420, height: 320 },
  maxSize,
  persist = false,
  className,
  bodyClassName,
  children,
}: DraggableDialogProps) {
  const generatedTitleId = useId()
  const generatedPanelId = useId()
  const closeRef = useRef<HTMLButtonElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose

  const win = useFloatingWindow({
    id,
    defaultPosition: CENTER_ORIGIN,
    positioning: 'translate',
    centered: true,
    persist,
    disabled: !open,
    minSize,
    maxSize,
    onClose,
    onTitlebarDoubleClick: () => win.reset({ animate: true }),
    layer: 'modal',
  })

  /* Scroll lock, Escape dismissal, initial focus on close button, and focus return. */
  useEffect(() => {
    if (!open) return
    const previousOverflow = document.body.style.overflow
    const previouslyFocused = document.activeElement as HTMLElement | null
    document.body.style.overflow = 'hidden'
    win.bringToFront()

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      if (document.querySelector('[data-command-palette-open="true"]')) return
      const modals = Array.from(
        document.querySelectorAll<HTMLElement>('[role="dialog"][aria-modal="true"]'),
      )
      if (modals.length > 1) {
        const self = win.windowRef.current
        const topModal = modals.reduce((best, node) => {
          const bestZ = Number(best.parentElement?.style.zIndex || 0)
          const nodeZ = Number(node.parentElement?.style.zIndex || 0)
          return nodeZ >= bestZ ? node : best
        })
        if (self && topModal !== self) return
      }
      event.preventDefault()
      onCloseRef.current()
    }
    window.addEventListener('keydown', onKeyDown)
    closeRef.current?.focus()

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      document.body.style.overflow = previousOverflow
      const target = returnFocusRef?.current ?? previouslyFocused
      target?.focus?.()
    }
  }, [open, returnFocusRef, win.bringToFront])

  if (!open) return null

  const interactive = !win.isMobileFallback
  const resolvedPanelId = panelId ?? generatedPanelId

  /* Keep Tab cycling strictly inside the modal dialog (including single-focusable and stray focus). */
  const onPanelKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Tab') return
    const root = win.windowRef.current
    if (!root) return
    const focusable = Array.from(root.querySelectorAll<HTMLElement>(FOCUSABLE)).filter(
      (node) => !node.hasAttribute('disabled') && node.tabIndex >= 0,
    )
    if (focusable.length === 0) {
      event.preventDefault()
      return
    }
    const first = focusable[0]
    const last = focusable[focusable.length - 1]
    if (focusable.length === 1) {
      event.preventDefault()
      first.focus()
      return
    }
    const active = document.activeElement as HTMLElement | null
    if (!active || !focusable.includes(active)) {
      event.preventDefault()
      ;(event.shiftKey ? last : first).focus()
      return
    }
    if (event.shiftKey && active === first) {
      event.preventDefault()
      last.focus()
    } else if (!event.shiftKey && active === last) {
      event.preventDefault()
      first.focus()
    }
  }

  const dialog = (
    <div
      data-testid={backdropTestId}
      style={{ zIndex: win.zIndex }}
      className="dialog-backdrop fixed inset-0 flex items-center justify-center bg-black/55 p-4 dark:bg-black/70"
      onPointerDown={(event) => {
        if (event.target === event.currentTarget && !win.wasDraggingRef.current) {
          onClose()
        }
      }}
    >
      <div
        ref={win.windowRef}
        id={resolvedPanelId}
        role="dialog"
        aria-modal="true"
        aria-labelledby={generatedTitleId}
        tabIndex={interactive ? -1 : undefined}
        data-window-id={id}
        data-focused={win.isFocused ? 'true' : 'false'}
        onPointerDownCapture={win.bringToFront}
        onFocusCapture={win.bringToFront}
        onKeyDown={onPanelKeyDown}
        className={cn(
          'spatial-window dialog-enter relative flex max-h-[calc(100svh-2rem)] w-full flex-col rounded-panel border border-line-strong bg-panel shadow-window focus:outline-none',
          maxWidthClassName,
          className,
        )}
      >
        <header
          data-spatial-titlebar="true"
          tabIndex={interactive ? 0 : undefined}
          aria-label={interactive ? 'Mover diálogo con flechas o R para centrar' : undefined}
          {...win.titlebarProps}
          className={cn(
            'flex shrink-0 items-start justify-between gap-3 border-b border-line bg-panel-2/40 px-4 py-2.5 select-none focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent',
            interactive && 'cursor-grab touch-none active:cursor-grabbing',
          )}
        >
          <div className="flex min-w-0 items-start gap-2">
            {interactive ? (
              <GripHorizontal
                aria-hidden="true"
                className="mt-1 h-3.5 w-3.5 shrink-0 text-fg-3"
              />
            ) : null}
            <div className="min-w-0">
              <h2 id={generatedTitleId} className="text-h2 font-display font-semibold text-fg">
                {title}
              </h2>
              {subtitle ? (
                <p className="mt-0.5 text-caption leading-tight text-fg-3">{subtitle}</p>
              ) : null}
            </div>
          </div>

          <div data-no-drag="true" className="-mr-2 flex shrink-0 items-center gap-1">
            {headerActions}
            <button
              ref={closeRef}
              type="button"
              onClick={onClose}
              aria-label={closeLabel}
              className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control text-fg-3 hover:bg-panel-2 hover:text-fg md:h-8 md:w-8 pointer-coarse:h-11 pointer-coarse:w-11"
            >
              <X aria-hidden="true" className="h-4 w-4" />
            </button>
            {interactive && win.customized ? (
              <button
                type="button"
                onClick={() => win.reset({ animate: true })}
                aria-label="Centrar ventana"
                title="Centrar ventana (doble clic en barra)"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-control text-fg-3 hover:bg-panel-2 hover:text-fg"
              >
                <RotateCcw aria-hidden="true" className="h-3.5 w-3.5" />
              </button>
            ) : null}
          </div>
        </header>

        {toolbar ? (
          <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line px-4 py-2">
            {toolbar}
          </div>
        ) : null}

        <div
          className={cn(
            'min-h-0 min-w-0 flex-1 overflow-x-hidden overflow-y-auto overscroll-contain px-4 py-3',
            bodyClassName,
          )}
        >
          {children}
        </div>

        {interactive && resizable ? (
          <div
            role="separator"
            tabIndex={0}
            aria-label="Redimensionar diálogo"
            title="Arrastra para redimensionar · doble clic para restaurar"
            {...win.getResizeHandleProps('se')}
            className="absolute -bottom-1 -right-1 z-20 flex h-3.5 w-3.5 cursor-nwse-resize items-end justify-end rounded-chip touch-none select-none text-fg-3/70 hover:text-accent focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
          >
            <svg aria-hidden="true" viewBox="0 0 10 10" className="h-2.5 w-2.5" fill="none">
              <path
                d="M9 3L3 9M9 6.5L6.5 9"
                stroke="currentColor"
                strokeWidth="1.25"
                strokeLinecap="round"
              />
            </svg>
          </div>
        ) : null}

        <p role="status" aria-live="polite" className="sr-only">
          {win.announcement}
        </p>
      </div>
    </div>
  )

  return typeof document !== 'undefined' ? createPortal(dialog, document.body) : dialog
}
