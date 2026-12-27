import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'

import { useCoarsePointer } from '@/hooks/useCoarsePointer'
import {
  clearSpatialStore,
  FLOATING_Z_BASE,
  FLOATING_Z_MAX,
  LEGACY_WINDOWS_RESET_EVENT,
  MODAL_Z_BASE,
  MODAL_Z_MAX,
  readSpatialStore,
  removeWindowState,
  SPATIAL_RESET_EVENT,
  type Rect,
  type WindowLayer,
} from '@/lib/spatial'

const DESKTOP_QUERY = '(min-width: 768px)'

function useNarrowViewport(): boolean {
  const [narrow, setNarrow] = useState(
    () => typeof window !== 'undefined' && window.matchMedia?.(DESKTOP_QUERY).matches === false,
  )
  useEffect(() => {
    const media = window.matchMedia?.(DESKTOP_QUERY)
    if (!media) return
    const update = () => setNarrow(!media.matches)
    update()
    media.addEventListener?.('change', update)
    return () => media.removeEventListener?.('change', update)
  }, [])
  return narrow
}

export interface SpatialWorkspaceValue {
  /** Returns deterministic z-index: floating `25..44`, modal `55..69`. */
  zIndexOf: (id: string, layer?: WindowLayer) => number
  focusedId: string | null
  bringToFront: (id: string, layer?: WindowLayer) => void
  /** Register a live rect getter for magnetic sibling snapping; returns cleanup fn. */
  registerWindow: (id: string, getRect: () => Rect | null, layer?: WindowLayer) => () => void
  /** Live bounding rects of sibling windows on the same layer (excluding `excludeId`). */
  siblingRects: (excludeId: string, layer?: WindowLayer) => Rect[]
  /** True on `< 768px` viewports or coarse pointers (automatic clean mobile fallback). */
  isMobileFallback: boolean
  /** True when at least one window has a persisted custom position/size/minimized state. */
  hasCustomLayout: boolean
  customWindowIds: readonly string[]
  markCustomized: (id: string, custom: boolean) => void
  /** Global reset epoch counter bumped by `resetAllWindows()`. */
  resetEpoch: number
  /** Per-window reset epoch bumped by `resetWindow(id)`. */
  windowResetEpoch: (id: string) => number
  resetWindow: (id: string) => void
  resetAllWindows: () => void
}

const SpatialWorkspaceContext = createContext<SpatialWorkspaceValue | null>(null)

interface RegisteredEntry {
  layer: WindowLayer
  getRect: () => Rect | null
}

/**
 * Shared spatial desktop manager: deterministic z-index bands (`25..44`
 * floating, `55..69` modal), zero-rerender sibling rect lookup for 16 px
 * magnetic snapping, global `resetAllWindows()`, and automatic mobile/coarse
 * fallback.
 */
export function SpatialWorkspaceProvider({ children }: { children: ReactNode }) {
  const coarse = useCoarsePointer()
  const narrow = useNarrowViewport()
  const isMobileFallback = coarse || narrow

  const [floatingStack, setFloatingStack] = useState<string[]>([])
  const [modalStack, setModalStack] = useState<string[]>([])
  const [focusedId, setFocusedId] = useState<string | null>(null)
  const [customIds, setCustomIds] = useState<string[]>(() =>
    Object.keys(readSpatialStore().windows),
  )
  const [resetEpoch, setResetEpoch] = useState(0)
  const [windowEpochs, setWindowEpochs] = useState<Record<string, number>>({})

  const registryRef = useRef(new Map<string, RegisteredEntry>())

  const bringToFront = useCallback((id: string, layer: WindowLayer = 'floating') => {
    const updateStack = (previous: string[]) => {
      if (previous.length > 0 && previous[previous.length - 1] === id) return previous
      return [...previous.filter((entry) => entry !== id), id]
    }
    if (layer === 'modal') {
      setModalStack(updateStack)
    } else {
      setFloatingStack(updateStack)
    }
    setFocusedId((current) => (current === id ? current : id))
  }, [])

  const registerWindow = useCallback(
    (id: string, getRect: () => Rect | null, layer: WindowLayer = 'floating') => {
      registryRef.current.set(id, { layer, getRect })
      const appendIfMissing = (previous: string[]) =>
        previous.includes(id) ? previous : [...previous, id]
      if (layer === 'modal') {
        setModalStack(appendIfMissing)
      } else {
        setFloatingStack(appendIfMissing)
      }
      return () => {
        registryRef.current.delete(id)
        const remove = (previous: string[]) =>
          previous.includes(id) ? previous.filter((entry) => entry !== id) : previous
        if (layer === 'modal') {
          setModalStack(remove)
        } else {
          setFloatingStack(remove)
        }
        setFocusedId((current) => (current === id ? null : current))
      }
    },
    [],
  )

  const zIndexOf = useCallback(
    (id: string, layer: WindowLayer = 'floating') => {
      const stack = layer === 'modal' ? modalStack : floatingStack
      const base = layer === 'modal' ? MODAL_Z_BASE : FLOATING_Z_BASE
      const max = layer === 'modal' ? MODAL_Z_MAX : FLOATING_Z_MAX
      const index = stack.indexOf(id)
      if (index < 0) return base
      return Math.min(max, base + index)
    },
    [floatingStack, modalStack],
  )

  const siblingRects = useCallback((excludeId: string, layer: WindowLayer = 'floating'): Rect[] => {
    const rects: Rect[] = []
    for (const [id, entry] of registryRef.current.entries()) {
      if (id === excludeId || entry.layer !== layer) continue
      const rect = entry.getRect()
      if (rect && rect.width > 0 && rect.height > 0) rects.push(rect)
    }
    return rects
  }, [])

  const markCustomized = useCallback((id: string, custom: boolean) => {
    setCustomIds((previous) => {
      const exists = previous.includes(id)
      if (custom && !exists) return [...previous, id]
      if (!custom && exists) return previous.filter((entry) => entry !== id)
      return previous
    })
  }, [])

  const resetWindow = useCallback((id: string) => {
    removeWindowState(id)
    setCustomIds((previous) =>
      previous.includes(id) ? previous.filter((entry) => entry !== id) : previous,
    )
    setWindowEpochs((previous) => ({ ...previous, [id]: (previous[id] ?? 0) + 1 }))
  }, [])

  const resetAllWindows = useCallback(() => {
    clearSpatialStore()
    setCustomIds([])
    setResetEpoch((epoch) => epoch + 1)
  }, [])

  const windowResetEpoch = useCallback(
    (id: string) => windowEpochs[id] ?? 0,
    [windowEpochs],
  )

  useEffect(() => {
    const onExternalReset = () => {
      clearSpatialStore()
      setCustomIds([])
      setResetEpoch((epoch) => epoch + 1)
    }
    window.addEventListener(SPATIAL_RESET_EVENT, onExternalReset)
    window.addEventListener(LEGACY_WINDOWS_RESET_EVENT, onExternalReset)
    return () => {
      window.removeEventListener(SPATIAL_RESET_EVENT, onExternalReset)
      window.removeEventListener(LEGACY_WINDOWS_RESET_EVENT, onExternalReset)
    }
  }, [])

  const value = useMemo<SpatialWorkspaceValue>(
    () => ({
      zIndexOf,
      focusedId,
      bringToFront,
      registerWindow,
      siblingRects,
      isMobileFallback,
      hasCustomLayout: customIds.length > 0,
      customWindowIds: customIds,
      markCustomized,
      resetEpoch,
      windowResetEpoch,
      resetWindow,
      resetAllWindows,
    }),
    [
      zIndexOf,
      focusedId,
      bringToFront,
      registerWindow,
      siblingRects,
      isMobileFallback,
      customIds,
      markCustomized,
      resetEpoch,
      windowResetEpoch,
      resetWindow,
      resetAllWindows,
    ],
  )

  return (
    <SpatialWorkspaceContext.Provider value={value}>{children}</SpatialWorkspaceContext.Provider>
  )
}

export function useSpatialWorkspace(): SpatialWorkspaceValue {
  const context = useContext(SpatialWorkspaceContext)
  if (!context) {
    throw new Error('useSpatialWorkspace must be used within SpatialWorkspaceProvider')
  }
  return context
}

/** Optional reader so floating windows and shell triggers also work standalone in tests. */
export function useOptionalSpatialWorkspace(): SpatialWorkspaceValue | null {
  return useContext(SpatialWorkspaceContext)
}
