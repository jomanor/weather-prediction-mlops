import type { ReactNode } from 'react'

import { cn } from '@/lib/cn'

interface PanelProps {
  children: ReactNode
  className?: string
  /** Removes the inner padding, e.g. for tables or full-bleed charts. */
  flush?: boolean
}

/** The only container primitive: hairline edge, 4 px radius, density padding. */
export function Panel({ children, className, flush = false }: PanelProps) {
  return (
    <section
      className={cn(
        'rounded-panel border border-line bg-panel',
        !flush && 'density-panel',
        className,
      )}
    >
      {children}
    </section>
  )
}

interface PanelHeaderProps {
  title: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  /** Tighter header padding and gap for high-density workbench cards. */
  compact?: boolean
  className?: string
}

export function PanelHeader({
  title,
  subtitle,
  actions,
  compact = false,
  className,
}: PanelHeaderProps) {
  return (
    <header
      className={cn(
        'flex flex-wrap items-start justify-between border-b border-line',
        compact ? 'gap-2 px-3.5 py-2' : 'gap-2.5 px-4 py-2.5',
        className,
      )}
    >
      <div className="min-w-0">
        <h2 className="text-h2 font-display font-semibold text-fg">{title}</h2>
        {subtitle ? <p className="mt-0.5 text-caption text-fg-3">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex shrink-0 items-center gap-2">{actions}</div> : null}
    </header>
  )
}

export function PanelBody({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn('p-4', className)}>{children}</div>
}
