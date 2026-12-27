import { useRef, type KeyboardEvent, type ReactNode } from 'react'

import { cn } from '@/lib/cn'

export interface SegmentedOption<T extends string | number> {
  value: T
  label: ReactNode
  title?: string
}

interface SegmentedProps<T extends string | number> {
  value: T
  onChange: (value: T) => void
  options: readonly SegmentedOption<T>[]
  label?: string
  className?: string
  'data-nav-layout-toggle'?: string
}

export function Segmented<T extends string | number>({
  value,
  onChange,
  options,
  label,
  className,
  'data-nav-layout-toggle': dataNavLayoutToggle,
}: SegmentedProps<T>) {
  const buttons = useRef<(HTMLButtonElement | null)[]>([])
  const selectedIndex = Math.max(
    0,
    options.findIndex((option) => option.value === value),
  )

  /* ARIA radiogroup pattern: arrows move and select, Home/End jump to the
   * ends, and exactly one option stays in the tab order. */
  const move = (index: number) => {
    const next = (index + options.length) % options.length
    onChange(options[next].value)
    buttons.current[next]?.focus()
  }

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
      event.preventDefault()
      move(index + 1)
    } else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
      event.preventDefault()
      move(index - 1)
    } else if (event.key === 'Home') {
      event.preventDefault()
      move(0)
    } else if (event.key === 'End') {
      event.preventDefault()
      move(options.length - 1)
    }
  }

  return (
    <div
      role="radiogroup"
      aria-label={label}
      data-nav-layout-toggle={dataNavLayoutToggle}
      className={cn(
        'inline-flex items-stretch gap-0.5 rounded-control border border-line bg-panel p-0.5',
        className,
      )}
    >
      {options.map((option, index) => {
        const active = option.value === value
        return (
          <button
            key={String(option.value)}
            ref={(node) => {
              buttons.current[index] = node
            }}
            type="button"
            role="radio"
            aria-checked={active}
            tabIndex={index === selectedIndex ? 0 : -1}
            /* An icon-only option has no text content: `title` is a tooltip, not
               an accessible name, so the radio was announced as just "radio". */
            aria-label={option.title}
            title={option.title}
            onClick={() => onChange(option.value)}
            onKeyDown={(event) => onKeyDown(event, index)}
            className={cn(
              'nums motion-ui press-tactile inline-flex min-h-11 min-w-10 items-center justify-center rounded-chip border px-2 py-1.5 text-label font-semibold sm:min-w-11 sm:px-2.5 md:min-h-0 md:min-w-0 md:px-2 md:py-1 pointer-coarse:min-h-11',
              'focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
              active
                ? 'border-line-strong bg-panel-2 text-fg shadow-ui'
                : 'border-transparent text-fg-3 hover:text-fg active:scale-[0.97] motion-reduce:active:scale-100',
            )}
          >
            {option.title ? (
              <span aria-hidden className="inline-flex items-center justify-center">
                {option.label}
              </span>
            ) : (
              option.label
            )}
          </button>
        )
      })}
    </div>
  )
}
