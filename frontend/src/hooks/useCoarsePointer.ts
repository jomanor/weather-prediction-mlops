import { useEffect, useState } from 'react'

const QUERY = '(pointer: coarse)'

/**
 * True on a touch-first device (phone, tablet), where the chart hint must not
 * talk about a wheel or a double click that the device does not have.
 *
 * `matchMedia` is read once and kept in sync with `change`, so a device that
 * gains a mouse (or a tablet switching to a trackpad) updates without a reload.
 */
export function useCoarsePointer(): boolean {
  const [coarse, setCoarse] = useState(
    () => typeof window !== 'undefined' && window.matchMedia?.(QUERY).matches === true,
  )

  useEffect(() => {
    const media = window.matchMedia?.(QUERY)
    if (!media) return
    const update = () => setCoarse(media.matches)
    update()
    media.addEventListener?.('change', update)
    return () => media.removeEventListener?.('change', update)
  }, [])

  return coarse
}
