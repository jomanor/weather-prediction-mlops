import { Check, RotateCcw, SlidersHorizontal } from 'lucide-react'

import type { SectionDefinition } from '@/features/system/lib/view-prefs'
import { cn } from '@/lib/cn'

interface SectionCustomizerProps<Id extends string> {
  sections: readonly SectionDefinition<Id>[]
  visibility: Record<Id, boolean>
  onToggle: (id: Id) => void
  onReset: () => void
  isCustomized: boolean
  className?: string
}

/**
 * Compact per-tab "Personalizar vista" chip strip so users can hide or reveal
 * deep MLOps diagnostic panels on demand (persisted in localStorage).
 */
export function SectionCustomizer<Id extends string>({
  sections,
  visibility,
  onToggle,
  onReset,
  isCustomized,
  className,
}: SectionCustomizerProps<Id>) {
  return (
    <div
      role="group"
      aria-label="Personalizar vista"
      className={cn(
        'flex flex-wrap items-center gap-1.5 rounded-control border border-line bg-panel-2/40 px-2.5 py-1.5',
        className,
      )}
    >
      <span className="inline-flex items-center gap-1 pr-1 text-caption font-medium text-fg-3">
        <SlidersHorizontal aria-hidden="true" className="h-3 w-3" />
        Personalizar vista
      </span>

      {sections.map((section) => {
        const active = visibility[section.id]
        return (
          <button
            key={section.id}
            type="button"
            aria-pressed={active}
            onClick={() => onToggle(section.id)}
            className={cn(
              'inline-flex h-7 items-center gap-1 rounded-control border px-2 text-caption font-medium transition-colors',
              'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
              'pointer-coarse:min-h-11 pointer-coarse:px-3',
              active
                ? 'border-accent/40 bg-accent-soft text-accent'
                : 'border-line bg-panel text-fg-3 hover:border-line-strong hover:text-fg-2',
            )}
          >
            {active ? <Check aria-hidden="true" className="h-3 w-3" /> : null}
            <span>{section.label}</span>
          </button>
        )
      })}

      {isCustomized ? (
        <button
          type="button"
          onClick={onReset}
          className="ml-auto inline-flex h-7 items-center gap-1 rounded-control px-2 text-caption text-fg-3 hover:bg-panel hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent pointer-coarse:min-h-11"
        >
          <RotateCcw aria-hidden="true" className="h-3 w-3" />
          Restablecer
        </button>
      ) : null}
    </div>
  )
}
