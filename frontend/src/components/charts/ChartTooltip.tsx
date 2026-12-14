import type { ReactNode } from 'react'

export interface TooltipEntry {
  name?: string
  value?: number | string | null
  color?: string
  dataKey?: string | number
  payload?: Record<string, unknown>
}

export interface TooltipContentProps {
  active?: boolean
  label?: string | number
  payload?: TooltipEntry[]
  format?: (entry: TooltipEntry) => ReactNode
  title?: (label: string | number | undefined) => ReactNode
}

/**
 * The one tooltip shell: hairline border, single elevation, the hour in the
 * `label` style and the values in tabular numerals. Every chart uses it, so
 * hovering any plot looks the same.
 *
 * Rows are a two-column grid — series then value — so the hour, the series
 * names and the numbers (with their unit, as the formatters return them) line
 * up in the same fixed columns from row to row. `tabular-nums` keeps a digit
 * change from moving the value column.
 *
 * It appears in place, with opacity only: no translate and no chase of the
 * pointer (popover row, §3).
 */
export function ChartTooltip({ active, label, payload, format, title }: TooltipContentProps) {
  if (!active || !payload?.length) return null

  return (
    <div
      data-testid="chart-tooltip"
      className="shadow-ui min-w-36 rounded-control border border-line bg-panel px-3 py-2 transition-opacity duration-[var(--motion-fast)] ease-[var(--ease-ui)] starting:opacity-0"
    >
      <div className="label mb-2">{title ? title(label) : label}</div>
      <ul className="space-y-1">
        {payload.map((entry, index) => (
          <li
            key={`${entry.dataKey ?? entry.name ?? index}`}
            className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-3"
          >
            <span className="flex min-w-0 items-center gap-2 text-label text-fg-2">
              <span
                aria-hidden
                className="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
                style={{ background: entry.color }}
              />
              <span className="truncate">{entry.name}</span>
            </span>
            <span
              data-testid="chart-tooltip-value"
              className="nums text-right text-label font-medium tabular-nums text-fg"
            >
              {format ? format(entry) : entry.value}
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}
