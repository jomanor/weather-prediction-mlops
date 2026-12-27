import { useState, type RefObject } from 'react'

import { DraggableDialog } from '@/components/spatial'
import { Badge } from '@/components/ui/Badge'
import {
  WIDGET_CATEGORIES,
  WIDGET_REGISTRY,
  type WidgetCategory,
  type WidgetDefinition,
} from '@/features/dashboard/widgets'
import type { DashboardWidget, WidgetType } from '@/features/dashboard/types'
import { cn } from '@/lib/cn'
import { formatInteger } from '@/lib/format'

interface AddWidgetDialogProps {
  open: boolean
  onClose: () => void
  onAdd: (type: WidgetType, keepOpen: boolean) => void
  existingWidgets: readonly DashboardWidget[]
  atCapacity: boolean
  returnFocusRef?: RefObject<HTMLElement | null>
  panelId?: string
}

/** 44x30 px inline SVG wireframe preview for each view type. */
function WidgetWireframe({ type }: { type: WidgetType }) {
  switch (type) {
    case 'meteogram':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <rect x="4" y="3" width="6" height="3" fill="var(--fg-3)" fillOpacity={0.35} />
          <rect x="13" y="3" width="9" height="4" fill="var(--fg-3)" fillOpacity={0.5} />
          <path d="M 4 17 L 12 13 L 22 15 L 30 11" fill="none" stroke="var(--obs)" strokeWidth={1.4} />
          <path d="M 30 11 L 40 14" fill="none" stroke="var(--model)" strokeWidth={1.4} strokeDasharray="2 1.5" />
          <rect x="16" y="21" width="3" height="5" fill="var(--rain-4)" />
          <rect x="21" y="23" width="3" height="3" fill="var(--rain-4)" />
          <rect x="33" y="20" width="3" height="6" fill="var(--rain-3)" fillOpacity={0.55} />
        </svg>
      )
    case 'wind-rose':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <circle cx="22" cy="15" r="10" fill="none" stroke="var(--line-strong)" strokeWidth={0.7} />
          <circle cx="22" cy="15" r="5.5" fill="none" stroke="var(--line)" strokeWidth={0.7} />
          <path d="M 22 15 L 19 5 L 25 5 Z" fill="var(--rain-3)" />
          <path d="M 22 15 L 30 12 L 30 18 Z" fill="var(--warn)" />
          <path d="M 22 15 L 15 21 L 19 24 Z" fill="var(--wind-1)" />
          <circle cx="22" cy="15" r="3" fill="var(--panel)" stroke="var(--line-strong)" strokeWidth={0.75} />
        </svg>
      )
    case 'diurnal':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          {[0, 1, 2].map((row) =>
            [0, 1, 2, 3, 4, 5].map((col) => {
              const step = Math.min(7, Math.max(1, col + row + 1))
              return (
                <rect
                  key={`${row}-${col}`}
                  x={4 + col * 6}
                  y={5 + row * 7}
                  width={5}
                  height={5}
                  rx={1}
                  fill={`var(--temp-${step})`}
                />
              )
            }),
          )}
        </svg>
      )
    case 'comfort':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <rect x="4" y="4" width="11" height="3" fill="var(--rain-3)" fillOpacity={0.55} />
          <rect x="16" y="4" width="9" height="3" fill="var(--ok)" fillOpacity={0.65} />
          <rect x="26" y="4" width="6" height="3" fill="var(--warn)" fillOpacity={0.55} />
          <rect x="33" y="4" width="7" height="3" fill="var(--bad)" fillOpacity={0.55} />
          <path d="M 4 19 L 15 14 L 28 16 L 40 12" fill="none" stroke="var(--obs)" strokeWidth={1.3} />
          <path d="M 4 24 L 15 21 L 28 22 L 40 20" fill="none" stroke="var(--rain-4)" strokeWidth={1.2} />
        </svg>
      )
    case 'barometer':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <path d="M 10 23 A 13 13 0 1 1 34 23" fill="none" stroke="var(--line-strong)" strokeWidth={2.5} />
          <path d="M 27 8 A 13 13 0 0 1 34 23" fill="none" stroke="var(--accent)" strokeWidth={2.5} />
          <line x1="22" y1="20" x2="30" y2="11" stroke="var(--fg)" strokeWidth={1.6} strokeLinecap="round" />
          <circle cx="22" cy="20" r="2" fill="var(--fg)" />
        </svg>
      )
    case 'solar':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <line x1="4" y1="20" x2="40" y2="20" stroke="var(--line-strong)" strokeWidth={0.9} />
          <path d="M 6 24 Q 22 0 38 24" fill="none" stroke="var(--warn)" strokeWidth={1.6} />
          <circle cx="27" cy="11" r="2.6" fill="var(--warn)" stroke="var(--panel)" strokeWidth={0.8} />
        </svg>
      )
    case 'range-bars':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <rect x="6" y="6" width="32" height="3.5" rx={1} fill="var(--line)" />
          <rect x="12" y="6" width="18" height="3.5" rx={1} fill="var(--temp-5)" />
          <circle cx="24" cy="7.75" r="2" fill="var(--fg)" />
          <rect x="6" y="13.5" width="32" height="3.5" rx={1} fill="var(--line)" />
          <rect x="17" y="13.5" width="17" height="3.5" rx={1} fill="var(--temp-6)" />
          <circle cx="30" cy="15.25" r="2" fill="var(--fg)" />
          <rect x="6" y="21" width="32" height="3.5" rx={1} fill="var(--line)" />
          <rect x="8" y="21" width="14" height="3.5" rx={1} fill="var(--temp-3)" />
          <circle cx="15" cy="22.75" r="2" fill="var(--fg)" />
        </svg>
      )
    case 'ml-accuracy':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <rect x="6" y="6" width="16" height="3.5" rx={1} fill="var(--model)" />
          <line x1="28" y1="5" x2="28" y2="10.5" stroke="var(--fg-2)" strokeWidth={1.2} />
          <rect x="6" y="13.5" width="22" height="3.5" rx={1} fill="var(--model)" />
          <line x1="34" y1="12.5" x2="34" y2="18" stroke="var(--fg-2)" strokeWidth={1.2} />
          <rect x="6" y="21" width="27" height="3.5" rx={1} fill="var(--ok)" />
        </svg>
      )
    case 'series':
      return (
        <svg aria-hidden="true" viewBox="0 0 44 30" className="h-8 w-11 shrink-0 rounded-chip border border-line bg-panel-2/60">
          <line x1="5" y1="24" x2="39" y2="24" stroke="var(--line-strong)" strokeWidth={0.8} />
          <path d="M 6 20 L 14 14 L 22 17 L 31 9 L 38 12" fill="none" stroke="var(--obs)" strokeWidth={1.6} />
        </svg>
      )
  }
}

/**
 * Draggable visual gallery modal for adding meteorological views to `/panel`.
 * Offers category filters, inline SVG wireframes, active-count badges, and an
 * optional "Seguir añadiendo" mode for batch-composing a dashboard.
 */
export function AddWidgetDialog({
  open,
  onClose,
  onAdd,
  existingWidgets,
  atCapacity,
  returnFocusRef,
  panelId,
}: AddWidgetDialogProps) {
  const [category, setCategory] = useState<'all' | WidgetCategory>('all')
  const [keepOpen, setKeepOpen] = useState(false)

  const countsByType = new Map<WidgetType, number>()
  for (const widget of existingWidgets) {
    countsByType.set(widget.type, (countsByType.get(widget.type) ?? 0) + 1)
  }

  const visibleDefinitions: readonly WidgetDefinition[] =
    category === 'all'
      ? WIDGET_REGISTRY
      : WIDGET_REGISTRY.filter((def) => def.category === category)

  return (
    <DraggableDialog
      id="panel-add-widget"
      open={open}
      onClose={onClose}
      title="Añadir vista al panel"
      closeLabel="Cerrar galería de vistas"
      panelId={panelId}
      backdropTestId="add-widget-backdrop"
      returnFocusRef={returnFocusRef}
      maxWidthClassName="max-w-3xl"
      resizable
      minSize={{ width: 460, height: 360 }}
      toolbar={
        <div className="flex w-full flex-wrap items-center justify-between gap-2">
          <div
            role="group"
            aria-label="Filtrar vistas por categoría"
            className="flex flex-wrap items-center gap-1"
          >
            <button
              type="button"
              aria-pressed={category === 'all'}
              onClick={() => setCategory('all')}
              className={cn(
                'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11',
                category === 'all'
                  ? 'border-accent bg-accent-soft text-fg'
                  : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
              )}
            >
              Todas
            </button>
            {WIDGET_CATEGORIES.map((cat) => (
              <button
                key={cat.id}
                type="button"
                aria-pressed={category === cat.id}
                onClick={() => setCategory(cat.id)}
                className={cn(
                  'motion-ui min-h-7 cursor-pointer rounded-chip border px-2 py-0.5 text-caption font-medium pointer-coarse:min-h-11',
                  category === cat.id
                    ? 'border-accent bg-accent-soft text-fg'
                    : 'border-line bg-panel text-fg-2 hover:border-line-strong hover:text-fg',
                )}
              >
                {cat.label}
              </button>
            ))}
          </div>

          <label className="inline-flex min-h-7 cursor-pointer items-center gap-1.5 text-caption text-fg-2 pointer-coarse:min-h-11">
            <input
              type="checkbox"
              checked={keepOpen}
              onChange={(event) => setKeepOpen(event.target.checked)}
              className="h-3.5 w-3.5 accent-accent"
            />
            <span>Seguir añadiendo</span>
          </label>
        </div>
      }
    >
      <div className="grid gap-2.5 sm:grid-cols-2">
        {visibleDefinitions.map((definition) => {
          const count = countsByType.get(definition.type) ?? 0
          return (
            <button
              key={definition.type}
              type="button"
              disabled={atCapacity}
              onClick={() => onAdd(definition.type, keepOpen)}
              className={cn(
                'motion-ui flex min-h-20 cursor-pointer items-start gap-3 rounded-panel border border-line bg-panel p-3 text-left',
                'hover:border-accent hover:bg-panel-2/40 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                'disabled:pointer-events-none disabled:opacity-45',
              )}
            >
              <WidgetWireframe type={definition.type} />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-body font-semibold text-fg">{definition.title}</span>
                  <Badge tone="neutral" dense className="nums">
                    {definition.defaultSpan}×
                  </Badge>
                  {count > 0 ? (
                    <Badge tone="accent" dense className="nums">
                      En panel: {formatInteger(count)}
                    </Badge>
                  ) : null}
                </div>
                <p className="text-caption leading-snug text-fg-2">{definition.description}</p>
              </div>
            </button>
          )
        })}
      </div>
    </DraggableDialog>
  )
}
