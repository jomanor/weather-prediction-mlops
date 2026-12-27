import type { ReactNode } from 'react'

import { cn } from '@/lib/cn'

/**
 * Readout steps from §2. `compact` renders a crisp 16 px tabular KPI for dense
 * strips; `md` is the standard 20 px numeric readout; `lg` and `hero` are the
 * one protagonist figure a view may carry (32 px, semibold).
 */
export type ReadoutSize = 'compact' | 'sm' | 'md' | 'lg' | 'hero'

const VALUE_SIZES: Record<ReadoutSize, string> = {
  compact: 'text-h2 font-semibold',
  sm: 'text-body font-medium',
  md: 'text-numeric font-semibold',
  lg: 'text-display font-semibold',
  hero: 'text-display font-semibold',
}

interface ReadoutProps {
  label: ReactNode
  value: ReactNode
  unit?: ReactNode
  hint?: ReactNode
  trailing?: ReactNode
  size?: ReadoutSize
  /** Shorthand for `size="compact"` (16 px crisp tabular value with tighter spacing). */
  compact?: boolean
  className?: string
}

/** A single readout: quiet label, tabular value, optional unit. */
export function Readout({
  label,
  value,
  unit,
  hint,
  trailing,
  size,
  compact = false,
  className,
}: ReadoutProps) {
  const resolvedSize: ReadoutSize = size ?? (compact ? 'compact' : 'md')
  const isCompact = compact || resolvedSize === 'compact'
  return (
    <div className={cn('min-w-0', className)}>
      <div className="label">{label}</div>
      <div className={cn('flex items-baseline', isCompact ? 'mt-0.5 gap-1.5' : 'mt-1 gap-2')}>
        <span className={cn('nums text-fg', VALUE_SIZES[resolvedSize])}>
          {value}
        </span>
        {unit ? (
          <span className={cn('nums text-fg-3', isCompact ? 'text-caption' : 'text-label')}>
            {unit}
          </span>
        ) : null}
        {trailing ? <span className="ml-auto self-center">{trailing}</span> : null}
      </div>
      {hint ? <div className="mt-0.5 text-caption text-fg-3">{hint}</div> : null}
    </div>
  )
}
