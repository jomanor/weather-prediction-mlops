import type { ReactNode } from 'react'

import { cn } from '@/lib/cn'

type Tone = 'neutral' | 'accent' | 'ok' | 'warn' | 'bad' | 'model' | 'aemet' | 'obs'

const TONES: Record<Tone, string> = {
  neutral: 'border-line text-fg-2',
  accent: 'border-accent/35 text-accent bg-accent-soft',
  ok: 'border-ok/35 text-ok',
  warn: 'border-warn/35 text-warn',
  bad: 'border-bad/35 text-bad',
  model: 'border-model/40 text-model',
  aemet: 'border-aemet/40 text-aemet',
  obs: 'border-line-strong text-fg',
}

/**
 * A short status chip. Tone is decorative reinforcement only — the label always
 * carries the meaning (never colour alone).
 */
export function Badge({
  children,
  tone = 'neutral',
  dense = false,
  className,
  title,
}: {
  children: ReactNode
  tone?: Tone
  dense?: boolean
  className?: string
  title?: string
}) {
  return (
    <span
      title={title}
      className={cn(
        'inline-flex items-center gap-1 rounded-control border font-sans text-caption font-semibold tracking-normal',
        dense ? 'px-1 py-0.5 leading-none' : 'px-1.5 py-0.5',
        TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}
