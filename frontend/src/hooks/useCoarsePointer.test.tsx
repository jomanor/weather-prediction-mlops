import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useCoarsePointer } from '@/hooks/useCoarsePointer'

/** One mutable media-query stub, so a listener can observe the switch. */
function stubMatchMedia(matches: boolean) {
  const state = { matches }
  const listeners: Array<() => void> = []
  vi.spyOn(window, 'matchMedia').mockImplementation(
    (query: string) =>
      ({
        get matches() {
          return query === '(pointer: coarse)' ? state.matches : false
        },
        media: query,
        onchange: null,
        addEventListener: (_: string, listener: () => void) => listeners.push(listener),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }) as unknown as MediaQueryList,
  )
  return { state, listeners }
}

describe('useCoarsePointer', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('reads the pointer media query on first render', () => {
    stubMatchMedia(true)
    expect(renderHook(() => useCoarsePointer()).result.current).toBe(true)
  })

  it('updates when the device switches pointer type', () => {
    const { state, listeners } = stubMatchMedia(false)
    const { result } = renderHook(() => useCoarsePointer())
    expect(result.current).toBe(false)

    /* A convertible that gains a mouse, or a tablet docking a keyboard. */
    state.matches = true
    act(() => listeners.forEach((listener) => listener()))
    expect(result.current).toBe(true)
  })
})
