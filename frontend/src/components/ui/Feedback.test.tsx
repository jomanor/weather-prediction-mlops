import { act, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { LoadingBlock, Skeleton, SLOW_START_MS } from '@/components/ui/Feedback'

function setReducedMotion(reduce: boolean) {
  vi.spyOn(window, 'matchMedia').mockImplementation(
    () =>
      ({
        matches: reduce,
        media: '(prefers-reduced-motion: reduce)',
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }) as unknown as MediaQueryList,
  )
}

afterEach(() => vi.restoreAllMocks())

describe('Skeleton reduced-motion gating', () => {
  it('shimmers when motion is allowed', () => {
    setReducedMotion(false)
    const { container } = render(<Skeleton className="h-3" />)
    expect(container.firstElementChild).toHaveClass('shimmer')
  })

  it('renders a static block when reduced motion is requested', () => {
    setReducedMotion(true)
    const { container } = render(<Skeleton className="h-3" />)
    expect(container.firstElementChild).not.toHaveClass('shimmer')
  })
})

describe('LoadingBlock cold-start hint', () => {
  afterEach(() => vi.useRealTimers())

  it('stays quiet for a warm request and explains a slow one', () => {
    vi.useFakeTimers()
    render(<LoadingBlock label="Cargando sección…" />)

    expect(screen.getByRole('status')).toHaveTextContent('Cargando sección…')
    expect(screen.queryByText(/primer arranque/)).not.toBeInTheDocument()

    act(() => vi.advanceTimersByTime(SLOW_START_MS - 1))
    expect(screen.queryByText(/primer arranque/)).not.toBeInTheDocument()

    act(() => vi.advanceTimersByTime(1))
    expect(screen.getByText(/primer arranque/)).toBeInTheDocument()
  })
})
