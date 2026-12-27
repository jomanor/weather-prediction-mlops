import type { ReactNode } from 'react'

import { cn } from '@/lib/cn'

interface PageHeaderProps {
  title: ReactNode
  /** Muted one-liner shown under the title; keep it to a single sentence. */
  description?: ReactNode
  actions?: ReactNode
  /** Tighter vertical chrome for dense operational workbenches. */
  compact?: boolean
  className?: string
}

/**
 * Route heading: the one `h1` of a route. It is programmatically focusable so
 * navigation can move focus here (`AppShell`), without a visible change.
 */
export function PageHeader({
  title,
  description,
  actions,
  compact = false,
  className,
}: PageHeaderProps) {
  return (
    <header
      className={cn(
        'flex flex-wrap items-end justify-between gap-x-6 gap-y-2.5 px-4 sm:px-6',
        compact ? 'py-2.5' : 'py-3.5',
        className,
      )}
    >
      <div className="min-w-0">
        <h1
          tabIndex={-1}
          className="text-h1 font-display font-[650] text-fg focus:outline-none"
        >
          {title}
        </h1>
        {description ? (
          <p className="mt-0.5 max-w-[70ch] text-label text-fg-2">{description}</p>
        ) : null}
      </div>
      {actions ? (
        <div className="flex w-full min-w-0 max-w-full flex-wrap items-center gap-2 sm:w-auto">
          {actions}
        </div>
      ) : null}
    </header>
  )
}
