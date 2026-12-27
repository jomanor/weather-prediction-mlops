import { cn } from '@/lib/cn'

export interface LegendItem {
  /** Stable identity; defaults to `label`. */
  id?: string
  label: string
  color: string
  /** Visual geometry preview: solid/dashed line, histogram bars or shaded corridor. */
  kind?: 'line' | 'bar' | 'area'
  /** Dash pattern preview, matching the series line style. */
  dash?: string
  /** Show a ringed forecast marker dot on line swatches. */
  dot?: boolean
  /** Only used when the legend is interactive. */
  active?: boolean
}

interface SeriesLegendProps {
  items: LegendItem[]
  className?: string
  /** When provided the legend becomes a row of toggles (`aria-pressed`). */
  onToggle?: (id: string) => void
  /** Accessible name for the toggle group. */
  label?: string
}

function LegendSwatch({ item, active }: { item: LegendItem; active: boolean }) {
  const kind = item.kind ?? 'line'

  if (kind === 'bar') {
    return (
      <svg
        width="14"
        height="10"
        viewBox="0 0 14 10"
        aria-hidden
        className={cn('shrink-0', !active && 'opacity-40')}
      >
        <rect x="1" y="5" width="3" height="5" rx="1" fill={item.color} fillOpacity="0.65" />
        <rect x="5.5" y="1" width="3" height="9" rx="1" fill={item.color} fillOpacity="0.85" />
        <rect x="10" y="3.5" width="3" height="6.5" rx="1" fill={item.color} fillOpacity="0.7" />
      </svg>
    )
  }

  if (kind === 'area') {
    return (
      <svg
        width="16"
        height="10"
        viewBox="0 0 16 10"
        aria-hidden
        className={cn('shrink-0', !active && 'opacity-40')}
      >
        <rect
          x="0.5"
          y="1.5"
          width="15"
          height="7"
          rx="1"
          fill={item.color}
          fillOpacity="0.22"
          stroke={item.color}
          strokeOpacity="0.55"
          strokeWidth="1"
        />
      </svg>
    )
  }

  return (
    <svg
      width="16"
      height="10"
      viewBox="0 0 16 10"
      aria-hidden
      className={cn('shrink-0', !active && 'opacity-40')}
    >
      <line
        x1="0"
        y1="5"
        x2="16"
        y2="5"
        stroke={item.color}
        strokeWidth="2"
        strokeDasharray={item.dash}
        strokeLinecap="round"
      />
      {item.dot ? (
        <circle
          cx="8"
          cy="5"
          r="2.4"
          fill="var(--panel)"
          stroke={item.color}
          strokeWidth="1.5"
        />
      ) : null}
    </svg>
  )
}

/**
 * Chart series legend. Static by default; with `onToggle` every entry is a
 * real button, so hiding or showing a series is reachable by keyboard and its
 * state is announced (`aria-pressed`) instead of being colour-only.
 */
export function SeriesLegend({ items, className, onToggle, label }: SeriesLegendProps) {
  const interactive = Boolean(onToggle)

  return (
    <ul
      className={cn('flex flex-wrap items-center gap-1.5', className)}
      aria-label={interactive ? label : undefined}
    >
      {items.map((item) => {
        const id = item.id ?? item.label
        const active = item.active ?? true
        const content = (
          <>
            <LegendSwatch item={item} active={active} />
            <span
              className={cn(
                'text-caption font-medium',
                active ? 'text-fg' : 'text-fg-3 line-through',
              )}
            >
              {item.label}
            </span>
          </>
        )

        return (
          <li key={id} className="flex items-center">
            {onToggle ? (
              <button
                type="button"
                aria-pressed={active}
                onClick={() => onToggle(id)}
                className={cn(
                  'motion-ui flex min-h-7 cursor-pointer items-center gap-1.5 rounded-control border px-2 py-1 text-left pointer-coarse:min-h-11',
                  'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
                  /* Pressed series stay crisp; hidden ones step back while keeping
                     their full hit area so any signal can be restored in one click. */
                  active
                    ? 'border-line bg-panel-2 hover:border-line-strong'
                    : 'border-line/50 bg-transparent opacity-80 hover:border-line hover:bg-panel-2/60 hover:opacity-100',
                )}
              >
                {content}
              </button>
            ) : (
              <span className="flex items-center gap-1.5 px-1 py-0.5">{content}</span>
            )}
          </li>
        )
      })}
    </ul>
  )
}
