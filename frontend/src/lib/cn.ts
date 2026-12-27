import { clsx, type ClassValue } from 'clsx'
import { extendTailwindMerge } from 'tailwind-merge'

/**
 * The custom type scale uses the same `text-*` prefix as colour utilities.
 * Stock `tailwind-merge` classifies `text-label`/`text-body`/… as colours, so
 * `cn('text-label', 'text-fg-2')` silently dropped the size and every control
 * inherited the 16 px root. Registering the scale as font sizes keeps both.
 *
 * `title` is the deprecated step the map/chart worktrees still use; it goes
 * away with the last of those usages (docs/design/ui-v2.md §2).
 */
export const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      'font-size': [
        { text: ['display', 'h1', 'h2', 'body', 'label', 'numeric', 'caption', 'title'] },
      ],
      shadow: [{ shadow: ['ui', 'sheet', 'window'] }],
    },
  },
})

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}
