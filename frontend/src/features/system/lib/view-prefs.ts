import { useCallback, useEffect, useState } from 'react'

export const SISTEMA_SECTIONS_KEY = 'meteoml.sistema.sections.v1'

export interface SectionDefinition<Id extends string = string> {
  id: Id
  label: string
  defaultVisible: boolean
}

type StoredVisibility = Record<string, Record<string, boolean>>

function readStore(): StoredVisibility {
  try {
    const raw = localStorage.getItem(SISTEMA_SECTIONS_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as unknown
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {}
    return parsed as StoredVisibility
  } catch {
    return {}
  }
}

function writeStore(store: StoredVisibility): void {
  try {
    localStorage.setItem(SISTEMA_SECTIONS_KEY, JSON.stringify(store))
  } catch {
    /* Private browsing / quota full: keep in-memory state working cleanly. */
  }
}

function defaultMap<Id extends string>(
  sections: readonly SectionDefinition<Id>[],
): Record<Id, boolean> {
  const result = {} as Record<Id, boolean>
  for (const section of sections) {
    result[section.id] = section.defaultVisible
  }
  return result
}

function resolveTabState<Id extends string>(
  tabId: string,
  sections: readonly SectionDefinition<Id>[],
): Record<Id, boolean> {
  const base = defaultMap(sections)
  const stored = readStore()[tabId]
  if (!stored || typeof stored !== 'object') return base
  for (const section of sections) {
    if (typeof stored[section.id] === 'boolean') {
      base[section.id] = stored[section.id]
    }
  }
  return base
}

/**
 * Per-tab ad-hoc panel visibility persisted in `localStorage`.
 * Keeps at least one section visible so a user can never hide the entire tab.
 */
export function useSectionPrefs<Id extends string>(
  tabId: string,
  sections: readonly SectionDefinition<Id>[],
) {
  const [visibility, setVisibility] = useState<Record<Id, boolean>>(() =>
    resolveTabState(tabId, sections),
  )

  useEffect(() => {
    setVisibility(resolveTabState(tabId, sections))
  }, [tabId, sections])

  const persist = useCallback(
    (next: Record<Id, boolean>) => {
      const store = readStore()
      store[tabId] = next
      writeStore(store)
    },
    [tabId],
  )

  const toggle = useCallback(
    (id: Id) => {
      setVisibility((current) => {
        const visibleCount = sections.filter((section) => current[section.id]).length
        if (current[id] && visibleCount <= 1) return current
        const next = { ...current, [id]: !current[id] }
        persist(next)
        return next
      })
    },
    [persist, sections],
  )

  const show = useCallback(
    (id: Id) => {
      setVisibility((current) => {
        if (current[id]) return current
        const next = { ...current, [id]: true }
        persist(next)
        return next
      })
    },
    [persist],
  )

  const reset = useCallback(() => {
    const next = defaultMap(sections)
    setVisibility(next)
    const store = readStore()
    delete store[tabId]
    writeStore(store)
  }, [sections, tabId])

  const isCustomized = sections.some(
    (section) => visibility[section.id] !== section.defaultVisible,
  )

  return {
    visibility,
    isVisible: (id: Id) => visibility[id] ?? true,
    toggle,
    show,
    reset,
    isCustomized,
  }
}
