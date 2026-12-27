import { LayoutGrid, Sparkles } from 'lucide-react'
import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { useCities } from '@/api/queries'
import { usePreferences } from '@/app/preferences'
import { Button } from '@/components/ui/Button'
import { Toast } from '@/components/ui/Feedback'
import { PageHeader } from '@/components/ui/PageHeader'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { AddWidgetDialog } from '@/features/dashboard/AddWidgetDialog'
import { createWidgetId, readDashboard, writeDashboard } from '@/features/dashboard/storage'
import {
  DASHBOARD_TEMPLATES,
  buildTemplateWidgets,
  describeTemplateWidgets,
  type DashboardTemplate,
} from '@/features/dashboard/templates'
import {
  MAX_WIDGETS,
  type DashboardWidget,
  type WidgetConfig,
  type WidgetType,
} from '@/features/dashboard/types'
import { WidgetCard } from '@/features/dashboard/WidgetCard'
import { WIDGET_REGISTRY } from '@/features/dashboard/widgets'
import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'

interface ToastState {
  id: number
  message: string
}

/**
 * `Mi panel`: the user-composable meteorological workspace stored strictly in
 * this browser (`meteoml.dashboard.v1`).
 *
 * Supports direct pointer drag-and-drop card reordering with FLIP settle
 * animation alongside accessible `Subir`/`Bajar` buttons, per-card `1× / 2×`
 * column span toggles, 4 curated starter templates, and a draggable visual
 * `+ Añadir vista` gallery modal.
 */
export function DashboardPage() {
  const { chartDefaults } = usePreferences()
  const reducedMotion = usePrefersReducedMotion()
  const { data: cityList } = useCities()
  const availableCities = useMemo(() => (cityList ?? []).map((city) => city.name), [cityList])

  const [widgets, setWidgets] = useState<DashboardWidget[]>(readDashboard)
  const [choosing, setChoosing] = useState(false)
  const [pickingTemplate, setPickingTemplate] = useState(false)
  const [confirmingReset, setConfirmingReset] = useState(false)
  const [draggingId, setDraggingId] = useState<string | null>(null)
  const [dropTargetId, setDropTargetId] = useState<string | null>(null)
  const [toast, setToast] = useState<ToastState | null>(null)

  const addButtonRef = useRef<HTMLButtonElement>(null)
  const cardNodesRef = useRef<Map<string, HTMLLIElement>>(new Map())
  const prevRectsRef = useRef<Map<string, DOMRect>>(new Map())
  const chooserId = useId()
  const toastId = useId()

  useEffect(() => {
    writeDashboard(widgets)
  }, [widgets])

  const registerCardRef = useCallback((id: string, node: HTMLLIElement | null) => {
    if (node) cardNodesRef.current.set(id, node)
    else cardNodesRef.current.delete(id)
  }, [])

  const captureRects = useCallback(() => {
    if (reducedMotion) return
    const next = new Map<string, DOMRect>()
    for (const [id, node] of cardNodesRef.current.entries()) {
      next.set(id, node.getBoundingClientRect())
    }
    prevRectsRef.current = next
  }, [reducedMotion])

  /* FLIP settle: animate only GPU `transform` after a drag or button reorder. */
  useLayoutEffect(() => {
    if (reducedMotion || prevRectsRef.current.size === 0) {
      prevRectsRef.current.clear()
      return
    }
    const previous = prevRectsRef.current
    prevRectsRef.current = new Map()

    const animated: HTMLLIElement[] = []
    for (const [id, node] of cardNodesRef.current.entries()) {
      const before = previous.get(id)
      if (!before) continue
      const after = node.getBoundingClientRect()
      const dx = before.left - after.left
      const dy = before.top - after.top
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) continue
      node.style.transition = 'none'
      node.style.transform = `translate3d(${dx}px, ${dy}px, 0)`
      animated.push(node)
    }

    if (animated.length === 0) return

    /* Flush the inverted transform so the next rAF always transitions smoothly. */
    void animated[0].offsetWidth

    let rafId = 0
    let fallbackTimer = 0
    const endHandlers: Array<{ node: HTMLLIElement; onEnd: (event: TransitionEvent) => void }> = []

    const clearNode = (node: HTMLLIElement) => {
      node.style.removeProperty('transition')
      node.style.removeProperty('transform')
    }

    const clearAll = () => {
      for (const { node, onEnd } of endHandlers) {
        node.removeEventListener('transitionend', onEnd)
      }
      endHandlers.length = 0
      for (const node of animated) {
        clearNode(node)
      }
    }

    rafId = requestAnimationFrame(() => {
      rafId = 0
      for (const node of animated) {
        const onEnd = (event: TransitionEvent) => {
          if (event.target !== node || event.propertyName !== 'transform') return
          node.removeEventListener('transitionend', onEnd)
          clearNode(node)
        }
        endHandlers.push({ node, onEnd })
        node.addEventListener('transitionend', onEnd)
        node.style.transition = 'transform var(--motion-base) var(--ease-ui)'
        node.style.transform = ''
      }
      fallbackTimer = window.setTimeout(clearAll, 260)
    })

    return () => {
      if (rafId) cancelAnimationFrame(rafId)
      if (fallbackTimer) window.clearTimeout(fallbackTimer)
      clearAll()
    }
  }, [widgets, reducedMotion])

  const notify = useCallback((message: string) => {
    setToast({ id: Date.now(), message })
  }, [])

  const atCapacity = widgets.length >= MAX_WIDGETS

  const addWidget = (type: WidgetType, keepOpen = false) => {
    const definition = WIDGET_REGISTRY.find((entry) => entry.type === type)
    if (!definition) return
    setWidgets((current) =>
      current.length >= MAX_WIDGETS
        ? current
        : [
            ...current,
            {
              id: createWidgetId(),
              type,
              ...definition.defaultConfig,
              ...(type === 'series' ? { hours: chartDefaults.hours } : {}),
            },
          ],
    )
    if (!keepOpen) setChoosing(false)
    else notify(`Vista añadida: ${definition.title}`)
  }

  const applyTemplate = (template: DashboardTemplate) => {
    const next = buildTemplateWidgets(template, availableCities).slice(0, MAX_WIDGETS)
    setWidgets(next)
    setChoosing(false)
    setPickingTemplate(false)
    setConfirmingReset(false)
    notify(`Plantilla cargada: ${template.title}`)
  }

  const removeWidget = useCallback(
    (id: string) => {
      captureRects()
      setWidgets((current) => current.filter((widget) => widget.id !== id))
    },
    [captureRects],
  )

  const moveWidget = useCallback(
    (id: string, delta: -1 | 1) => {
      captureRects()
      setWidgets((current) => {
        const from = current.findIndex((widget) => widget.id === id)
        const to = from + delta
        if (from < 0 || to < 0 || to >= current.length) return current
        const next = [...current]
        const moved = next[from]
        next[from] = next[to]
        next[to] = moved
        return next
      })
    },
    [captureRects],
  )

  const reorderWidgets = useCallback(
    (sourceId: string, targetId: string) => {
      if (sourceId === targetId) return
      captureRects()
      setWidgets((current) => {
        const from = current.findIndex((widget) => widget.id === sourceId)
        const to = current.findIndex((widget) => widget.id === targetId)
        if (from < 0 || to < 0 || from === to) return current
        const next = [...current]
        const [moved] = next.splice(from, 1)
        next.splice(to, 0, moved)
        return next
      })
    },
    [captureRects],
  )

  const handleDragStart = useCallback((id: string) => {
    setDraggingId(id)
    setDropTargetId(null)
  }, [])

  const handleDragOver = useCallback((targetId: string | null) => {
    setDropTargetId(targetId)
  }, [])

  const handleDragEnd = useCallback(
    (sourceId: string, targetId: string | null) => {
      setDraggingId(null)
      setDropTargetId(null)
      if (targetId && targetId !== sourceId) {
        reorderWidgets(sourceId, targetId)
      }
    },
    [reorderWidgets],
  )

  const configureWidget = useCallback((id: string, patch: WidgetConfig) => {
    setWidgets((current) =>
      current.map((widget) => (widget.id === id ? { ...widget, ...patch } : widget)),
    )
  }, [])

  const reset = () => {
    setWidgets([])
    setChoosing(false)
    setPickingTemplate(false)
    setConfirmingReset(false)
    notify('Panel restablecido')
  }

  const resetCopy =
    widgets.length === 1
      ? 'Se quitará 1 vista de este navegador. No hay copia en el servidor.'
      : `Se quitarán las ${widgets.length} vistas de este navegador. No hay copia en el servidor.`

  return (
    <div className="space-y-4 pb-8">
      <PageHeader
        title="Mi panel"
        actions={
          <>
            {widgets.length > 0 ? (
              <>
                <Button
                  variant="outline"
                  aria-expanded={pickingTemplate}
                  onClick={() => {
                    setConfirmingReset(false)
                    setPickingTemplate((open) => !open)
                  }}
                >
                  <Sparkles aria-hidden="true" className="h-3.5 w-3.5" />
                  Plantillas
                </Button>
                <Button
                  onClick={() => {
                    setPickingTemplate(false)
                    setConfirmingReset(true)
                  }}
                >
                  Restablecer
                </Button>
              </>
            ) : null}
            <Button
              ref={addButtonRef}
              variant="primary"
              aria-haspopup="dialog"
              aria-expanded={choosing}
              aria-controls={choosing ? chooserId : undefined}
              disabled={atCapacity}
              onClick={() => setChoosing((open) => !open)}
            >
              Añadir vista
            </Button>
          </>
        }
      />

      {atCapacity ? (
        <p className="px-4 text-body text-fg-3 sm:px-6">
          Máximo de {MAX_WIDGETS} vistas: quita una para añadir otra.
        </p>
      ) : null}

      {confirmingReset ? (
        <div className="px-4 sm:px-6">
          <Panel>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="text-body text-fg-2">{resetCopy}</p>
              <div className="flex items-center gap-2">
                <Button size="sm" onClick={() => setConfirmingReset(false)}>
                  Cancelar
                </Button>
                <Button size="sm" variant="danger" onClick={reset}>
                  Sí, restablecer
                </Button>
              </div>
            </div>
          </Panel>
        </div>
      ) : null}

      {pickingTemplate && widgets.length > 0 ? (
        <div className="px-4 sm:px-6">
          <Panel flush>
            <PanelHeader
              compact
              title="Cambiar a una plantilla inicial"
              subtitle="Sustituye las vistas actuales."
              actions={
                <Button size="sm" variant="ghost" onClick={() => setPickingTemplate(false)}>
                  Cerrar
                </Button>
              }
            />
            <TemplateList availableCities={availableCities} onApply={applyTemplate} />
          </Panel>
        </div>
      ) : null}

      <AddWidgetDialog
        open={choosing && !atCapacity}
        onClose={() => setChoosing(false)}
        onAdd={addWidget}
        existingWidgets={widgets}
        atCapacity={atCapacity}
        returnFocusRef={addButtonRef}
        panelId={chooserId}
      />

      {widgets.length === 0 ? (
        <div className="px-4 sm:px-6">
          <Panel flush>
            <PanelHeader
              title={
                <span className="flex items-center gap-2">
                  <LayoutGrid aria-hidden="true" className="h-4 w-4 shrink-0 text-fg-3" />
                  Tu panel está vacío
                </span>
              }
              subtitle="Elige una plantilla o añade vistas. Se guarda en este navegador."
              actions={
                <Button onClick={() => setChoosing(true)}>Añadir la primera vista</Button>
              }
            />
            <TemplateList availableCities={availableCities} onApply={applyTemplate} />
          </Panel>
        </div>
      ) : (
        <div className="px-4 sm:px-6">
          <ol aria-label="Vistas del panel" className="grid items-start gap-4 lg:grid-cols-2">
            {widgets.map((widget, index) => (
              <WidgetCard
                key={widget.id}
                widget={widget}
                index={index}
                total={widgets.length}
                isDragging={draggingId === widget.id}
                isDropTarget={dropTargetId === widget.id}
                registerCardRef={registerCardRef}
                onChange={configureWidget}
                onMove={moveWidget}
                onRemove={removeWidget}
                onDragStart={handleDragStart}
                onDragOver={handleDragOver}
                onDragEnd={handleDragEnd}
              />
            ))}
          </ol>
        </div>
      )}

      {toast ? (
        <div className="pointer-events-none fixed right-4 bottom-[calc(var(--nav-h)+var(--safe-bottom)+1rem)] z-50 md:bottom-4">
          <div key={`${toastId}-${toast.id}`}>
            <Toast message={toast.message} onDismiss={() => setToast(null)} />
          </div>
        </div>
      ) : null}
    </div>
  )
}

function TemplateList({
  availableCities,
  onApply,
}: {
  availableCities: readonly string[]
  onApply: (template: DashboardTemplate) => void
}) {
  return (
    <ul aria-label="Plantillas iniciales" className="divide-y divide-line">
      {DASHBOARD_TEMPLATES.map((template) => {
        const summary = describeTemplateWidgets(template, availableCities)
        const count = template.widgets.length
        return (
          <li
            key={template.id}
            className="flex flex-col gap-3 px-4 py-3.5 sm:flex-row sm:items-center sm:justify-between sm:px-5"
          >
            <div className="min-w-0 space-y-1">
              <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                <h3 className="text-body font-semibold text-fg">{template.title}</h3>
                <span className="nums text-caption text-fg-3">
                  {count === 1 ? '1 vista' : `${count} vistas`}
                </span>
              </div>
              <p className="text-caption text-fg-2">{template.description}</p>
              <ul
                aria-label={`Vistas incluidas en ${template.title}`}
                className="flex flex-wrap gap-1.5 pt-1"
              >
                {summary.map((item, idx) => (
                  <li
                    key={`${template.id}-${idx}`}
                    className="nums rounded-chip border border-line bg-panel-2 px-2 py-0.5 text-caption text-fg-2"
                  >
                    {item}
                  </li>
                ))}
              </ul>
            </div>
            <div className="shrink-0">
              <Button
                size="sm"
                aria-label={`Cargar plantilla ${template.title}`}
                onClick={() => onApply(template)}
              >
                Cargar plantilla
              </Button>
            </div>
          </li>
        )
      })}
    </ul>
  )
}
