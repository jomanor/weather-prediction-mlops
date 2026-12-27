import { AlertTriangle, Inbox, Loader2, X, type LucideIcon } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'

import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'
import { cn } from '@/lib/cn'

/**
 * U7: shimmer skeleton. The shimmer is a CSS animation gated by the OS motion
 * preference (reduce → a static block, no animation).
 */
export function Skeleton({ className }: { className?: string }) {
  const reduced = usePrefersReducedMotion()
  return (
    <div
      aria-hidden="true"
      className={cn('rounded-chip bg-panel-2', !reduced && 'shimmer', className)}
    />
  )
}

/** Chart placeholder: a title line, a plot block and an axis strip. */
export function ChartSkeleton({ height = 260, className }: { height?: number; className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={cn('flex flex-col gap-2 p-3', className)}
      style={{ height }}
    >
      <Skeleton className="h-3 w-1/3" />
      <Skeleton className="min-h-0 flex-1" />
      <div className="flex gap-2">
        <Skeleton className="h-2 flex-1" />
        <Skeleton className="h-2 flex-1" />
        <Skeleton className="h-2 flex-1" />
      </div>
    </div>
  )
}

/** Table placeholder: evenly spaced rows, sized like the real table. */
export function TableSkeleton({ rows = 6, className }: { rows?: number; className?: string }) {
  return (
    <div aria-hidden="true" className={cn('space-y-2 p-4', className)}>
      {Array.from({ length: rows }, (_, index) => (
        <Skeleton key={index} className="h-8 w-full" />
      ))}
    </div>
  )
}

/** Map placeholder: a graticule over a flat block. */
export function MapSkeleton({ className }: { className?: string }) {
  return (
    <div aria-hidden="true" className={cn('relative h-full w-full overflow-hidden', className)}>
      <Skeleton className="absolute inset-0 rounded-none" />
      <div className="absolute inset-0 grid grid-cols-4 grid-rows-3">
        {Array.from({ length: 12 }, (_, index) => (
          <div key={index} className="border border-line/40" />
        ))}
      </div>
    </div>
  )
}

/**
 * How long a request may take before the block explains itself. The API runs on
 * Render's free tier and sleeps after ~15 min idle; the first request of the day
 * can take half a minute, which looked like a hung page. 6 s is longer than any
 * warm request (measured p95 < 2 s) and short enough to be useful.
 */
export const SLOW_START_MS = 6_000

export function LoadingBlock({ label = 'Cargando…' }: { label?: string }) {
  const [slow, setSlow] = useState(false)

  useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), SLOW_START_MS)
    return () => window.clearTimeout(timer)
  }, [])

  return (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-col items-center justify-center gap-2 py-10 text-body text-fg-3"
    >
      <span className="flex items-center gap-2">
        <Loader2 aria-hidden="true" className="h-4 w-4 animate-spin" />
        {label}
      </span>
      {slow ? (
        <span className="max-w-sm px-6 text-center text-label text-fg-3">
          El servidor está arrancando; el primer arranque puede tardar hasta un minuto.
        </span>
      ) : null}
    </div>
  )
}

interface StateProps {
  icon?: LucideIcon
  title: string
  description?: ReactNode
  action?: ReactNode
  className?: string
}

export function EmptyState({ icon: Icon = Inbox, title, description, action, className }: StateProps) {
  return (
    <div className={cn('flex flex-col items-center justify-center px-6 py-12 text-center', className)}>
      <Icon aria-hidden="true" className="h-5 w-5 text-fg-3" />
      <p className="mt-3 text-h2 font-display font-semibold text-fg-2">{title}</p>
      {description ? (
        <p className="mt-1 max-w-sm text-body leading-relaxed text-fg-3">{description}</p>
      ) : null}
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  )
}

export function ErrorState({ title, description, action, className }: Omit<StateProps, 'icon'>) {
  return (
    <EmptyState
      icon={AlertTriangle}
      title={title}
      description={description}
      action={action}
      className={className}
    />
  )
}

interface ToastProps {
  message: string
  onDismiss: () => void
  /** Auto-dismiss delay; hover/focus pauses it. */
  duration?: number
}

/**
 * Non-blocking feedback (§3/§6 item 9): polite live region, enter via
 * `@starting-style`, exit with WAAPI (opacity only). Hover or focus pauses the
 * timer so the message can actually be read.
 */
export function Toast({ message, onDismiss, duration = 4000 }: ToastProps) {
  const ref = useRef<HTMLDivElement>(null)
  const [paused, setPaused] = useState(false)
  const [hidden, setHidden] = useState(() =>
    typeof document !== 'undefined' ? document.hidden : false,
  )

  useEffect(() => {
    const onVisibility = () => setHidden(document.hidden)
    document.addEventListener('visibilitychange', onVisibility)
    return () => document.removeEventListener('visibilitychange', onVisibility)
  }, [])

  const dismissNow = () => {
    const node = ref.current
    const motionOff =
      typeof document !== 'undefined' && document.documentElement.dataset.motion === 'off'
    if (!motionOff && node && typeof node.animate === 'function') {
      const exit = node.animate([{ opacity: 1 }, { opacity: 0 }], {
        duration: 120,
        easing: 'cubic-bezier(0.22, 1, 0.36, 1)',
        fill: 'forwards',
      })
      exit.onfinish = onDismiss
    } else {
      onDismiss()
    }
  }

  useEffect(() => {
    if (paused || hidden) return
    const timer = window.setTimeout(dismissNow, duration)
    return () => window.clearTimeout(timer)
  }, [duration, hidden, onDismiss, paused])

  return (
    <div
      ref={ref}
      role="status"
      aria-live="polite"
      data-leaving="false"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
      className="toast-surface pointer-events-auto flex items-center gap-2 rounded-panel border border-line bg-panel py-2.5 pl-4 pr-2 text-body text-fg shadow-ui"
    >
      <span>{message}</span>
      <button
        type="button"
        aria-label="Cerrar aviso"
        onClick={dismissNow}
        className="motion-ui press-tactile inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-control text-fg-3 hover:bg-panel-2 hover:text-fg active:scale-[0.97] motion-reduce:active:scale-100 pointer-coarse:h-11 pointer-coarse:w-11"
      >
        <X aria-hidden="true" className="h-3.5 w-3.5" />
      </button>
    </div>
  )
}
