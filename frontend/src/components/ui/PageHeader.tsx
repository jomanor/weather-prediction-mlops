import type { ReactNode } from 'react'

import { cn } from '@/lib/cn'

interface PageHeaderProps {
  title: ReactNode
  /** Muted one-liner shown under the title; keep it to a single sentence. */
  description?: ReactNode
  actions?: ReactNode
  className?: string
}

/**
 * Route heading: the one `h1` of a route. It is programmatically focusable so
 * navigation can move focus here (`AppShell`), without a visible change.
 */
export function PageHeader({ title, description, actions, className }: PageHeaderProps) {
  return (
    <header
      className={cn(
        'flex flex-wrap items-end justify-between gap-x-6 gap-y-3 px-4 py-5 sm:px-6',
        className,
      )}
    >
      <div className="min-w-0">
        <h1
          tabIndex={-1}
          className="text-h1 font-display font-semibold leading-tight text-fg focus:outline-none"
        >
          {title}
        </h1>
        {description ? <p className="mt-1 text-body leading-snug text-fg-2">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  )
}
