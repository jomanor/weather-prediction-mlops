import { Keyboard } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'

import { SPATIAL_SHORTCUTS_EVENT, type Bounds, type Size } from '@/lib/spatial'

import { FloatingWindow } from './FloatingWindow'

interface ShortcutEntry {
  keys?: readonly string[]
  /** Pointer/UI gesture label rendered as a neutral hint pill rather than a keyboard `<kbd>`. */
  gesture?: string
  description: string
}

interface ShortcutGroup {
  title: string
  items: readonly ShortcutEntry[]
}

const IS_MAC =
  typeof navigator !== 'undefined' &&
  /mac|iphone|ipad/i.test(`${navigator.platform} ${navigator.userAgent}`)

const CMD_KEY = IS_MAC ? '⌘K' : 'Ctrl+K'

const SHORTCUT_GROUPS: readonly ShortcutGroup[] = [
  {
    title: 'Búsqueda y comandos',
    items: [
      { keys: [CMD_KEY], description: 'Abrir paleta de comandos' },
      { keys: ['/'], description: 'Buscar estación o acción' },
      { keys: ['?'], description: 'Mostrar u ocultar atajos' },
      { keys: ['Esc'], description: 'Cerrar paleta o ventana activa' },
    ],
  },
  {
    title: 'Ventanas flotantes',
    items: [
      { gesture: 'Arrastrar', description: 'Mover ventana con imán de bordes' },
      { gesture: '2× clic', description: 'Minimizar barra en píldora flotante' },
      { keys: ['Alt'], description: 'Colocación libre sin imán' },
      { keys: ['Flechas', 'Shift'], description: 'Desplazar ventana con teclado' },
      { keys: ['R'], description: 'Restaurar posición por defecto' },
    ],
  },
  {
    title: 'Mapa 3D y tablas',
    items: [
      { gesture: 'Botón 3D', description: 'Alternar edificios 3D en mapa o paleta' },
      { keys: ['Alt', '← / →'], description: 'Reordenar columna enfocada' },
      { gesture: 'Borde', description: 'Ajustar ancho (2× clic autoajusta)' },
    ],
  },
]

function defaultShortcutsPosition(bounds: Bounds, size: Size) {
  return {
    x: Math.max(12, bounds.width - size.width - 16),
    y: Math.max(12, bounds.height - size.height - 48),
  }
}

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

export interface KeyboardShortcutsWindowProps {
  /** Optional controlled open state (defaults to internal state wired to `?` and `meteoml:shortcuts-toggle`). */
  open?: boolean
  onOpenChange?: (open: boolean) => void
}

/**
 * Linear/GitHub-inspired draggable `?` keyboard shortcuts mini-window.
 * Non-blocking so operators can keep it open and slide it aside while working.
 */
export function KeyboardShortcutsWindow({
  open: controlledOpen,
  onOpenChange,
}: KeyboardShortcutsWindowProps) {
  const [internalOpen, setInternalOpen] = useState(false)
  const open = controlledOpen ?? internalOpen

  const setOpen = useCallback(
    (next: boolean | ((previous: boolean) => boolean)) => {
      if (controlledOpen !== undefined) {
        const resolved = typeof next === 'function' ? next(controlledOpen) : next
        onOpenChange?.(resolved)
        return
      }
      setInternalOpen(next)
    },
    [controlledOpen, onOpenChange],
  )

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && open) {
        if (event.defaultPrevented) return
        if (
          document.querySelector(
            '[role="dialog"][aria-modal="true"], [data-command-palette-open="true"], #station-search-results[role="listbox"]',
          )
        ) {
          return
        }
        /* Desktop FloatingWindow closes itself in z-stack order; handle mobile fallback here. */
        if (document.querySelector('[data-window-id="shortcuts"][data-spatial-closable="true"]')) {
          return
        }
        event.preventDefault()
        setOpen(false)
        return
      }
      if (
        event.key !== '?' ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey ||
        event.isComposing ||
        event.defaultPrevented
      ) {
        return
      }
      if (isEditableElement(event.target)) return
      event.preventDefault()
      setOpen((current) => !current)
    }

    const onToggleEvent = () => setOpen((current) => !current)

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener(SPATIAL_SHORTCUTS_EVENT, onToggleEvent)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener(SPATIAL_SHORTCUTS_EVENT, onToggleEvent)
    }
  }, [open, setOpen])

  /* Focus the shortcuts titlebar on open when no modal is active so Arrow/R/Esc work immediately. */
  useEffect(() => {
    if (!open) return
    if (document.querySelector('[role="dialog"][aria-modal="true"]')) return
    const titlebar = document.querySelector<HTMLElement>(
      '[data-window-id="shortcuts"] [data-spatial-titlebar="true"]',
    )
    titlebar?.focus({ preventScroll: true })
  }, [open])

  if (!open) return null

  const content = (
    <div className="space-y-3 p-3">
      {SHORTCUT_GROUPS.map((group) => (
        <section key={group.title}>
          <h3 className="label mb-1.5">{group.title}</h3>
          <ul className="space-y-1.5">
            {group.items.map((item) => (
              <li
                key={item.description}
                className="flex items-center justify-between gap-2 text-caption text-fg-2"
              >
                <span className="min-w-0 leading-snug">{item.description}</span>
                <span className="flex shrink-0 items-center gap-1">
                  {item.keys?.map((key) => (
                    <kbd
                      key={key}
                      className="rounded-chip border border-line bg-panel-2 px-1.5 py-0.5 font-mono text-caption leading-none text-fg"
                    >
                      {key}
                    </kbd>
                  ))}
                  {item.gesture ? (
                    <span className="rounded-chip border border-line/80 bg-panel px-1.5 py-0.5 text-caption leading-none text-fg-3">
                      {item.gesture}
                    </span>
                  ) : null}
                </span>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </div>
  )

  return (
    <FloatingWindow
      id="shortcuts"
      title="Atajos de teclado"
      ariaLabel="Atajos de teclado"
      icon={<Keyboard aria-hidden="true" className="h-3.5 w-3.5" />}
      badge={
        <kbd className="rounded-chip border border-line bg-panel px-1 py-0.5 font-mono text-caption leading-none text-fg-3">
          ?
        </kbd>
      }
      positionMode="fixed"
      defaultPosition={defaultShortcutsPosition}
      defaultSize={{ width: 356 }}
      onClose={() => setOpen(false)}
      role="dialog"
      mobileFallback={
        <div
          className="fixed inset-0 z-50 flex items-end justify-center bg-black/55 p-3 dark:bg-black/70"
          onPointerDown={(event) => {
            if (event.target === event.currentTarget) setOpen(false)
          }}
        >
          <div
            role="dialog"
            aria-label="Atajos de teclado"
            className="w-full max-w-md rounded-panel border border-line-strong bg-panel shadow-window"
          >
            <div className="flex items-center justify-between border-b border-line px-3 py-2">
              <span className="text-label font-semibold text-fg">Atajos de teclado</span>
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Cerrar ventana"
                className="inline-flex h-11 w-11 items-center justify-center rounded-control text-fg-3 hover:text-fg"
              >
                ×
              </button>
            </div>
            {content}
          </div>
        </div>
      }
    >
      {content}
    </FloatingWindow>
  )
}
