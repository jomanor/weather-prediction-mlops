import { Search, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'

import { useCities } from '@/api/queries'
import type { City } from '@/api/schemas'
import { cn } from '@/lib/cn'

/* The hint inside the field names the shortcut of this platform: a Mac or an
 * iPad reads ⌘K, everything else Ctrl K. */
const IS_MAC =
  typeof navigator !== 'undefined' &&
  /mac|iphone|ipad/i.test(`${navigator.platform} ${navigator.userAgent}`)
const SHORTCUT_HINT = IS_MAC ? '⌘K' : 'Ctrl K'

/**
 * The one station lookup in the shell: a combobox over the cities the backend
 * knows, focused from anywhere by bare `/` or by ⌘K / Ctrl-K.
 */
export function StationSearch() {
  const navigate = useNavigate()
  const location = useLocation()
  const { data: cities, isLoading } = useCities()
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)
  const [highlight, setHighlight] = useState(0)
  const containerRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  /* Escape closes the list and focuses the field; that focus must not be read
     as "the user just arrived here" and reopen what Escape just closed. */
  const skipFocusOpen = useRef(false)

  const results = useMemo(() => {
    const term = query.trim().toLowerCase()
    const list = cities ?? []
    if (!term) return list.slice(0, 8)
    return list.filter((city) => city.name.toLowerCase().includes(term)).slice(0, 8)
  }, [cities, query])

  useEffect(() => setHighlight(0), [query])

  /* The result count is announced, not just painted: a screen reader only
     reads the options when it is asked to. */
  const countLabel =
    results.length === 1
      ? '1 estación'
      : results.length === 0
        ? 'Sin coincidencias'
        : `${results.length} estaciones`

  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      if (!containerRef.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [])

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      /* ⌘K / Ctrl-K is a global command for this search: it wins over the
       * browser's own binding, so it works from any focus position. */
      if ((event.metaKey || event.ctrlKey) && !event.altKey && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        inputRef.current?.focus()
        inputRef.current?.select()
        return
      }
      /* Bare `/` only: modifiers belong to the browser, and typing in any field
       * (including select/contenteditable) must not lose focus to the search. */
      if (event.key !== '/' || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
        return
      }
      const target = event.target as HTMLElement | null
      if (
        !target ||
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'SELECT' ||
        target.isContentEditable
      ) {
        return
      }
      event.preventDefault()
      inputRef.current?.focus()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const choose = (city: City) => {
    setQuery('')
    setOpen(false)
    /* Only `city` changes: the current surface's params (hours, var, range…) survive. */
    const params = new URLSearchParams(location.search)
    params.set('city', city.name)
    navigate({ pathname: '/stations', search: params.toString() })
  }

  /* Escape is handled on the container, so it also works from an option that
     has focus: the list closes and focus goes back to the field. */
  const onContainerKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Escape') return
    event.preventDefault()
    skipFocusOpen.current = true
    setOpen(false)
    inputRef.current?.focus()
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (!results.length) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setHighlight((index) => (index + 1) % results.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setHighlight((index) => (index - 1 + results.length) % results.length)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      choose(results[highlight])
    }
  }

  return (
    <div
      ref={containerRef}
      className="relative w-full max-w-xs"
      onKeyDown={onContainerKeyDown}
    >
      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-fg-3" />
      <input
        ref={inputRef}
        type="text"
        role="combobox"
        aria-expanded={open}
        aria-controls="station-search-results"
        aria-activedescendant={
          open && results.length > 0 ? `station-search-option-${highlight}` : undefined
        }
        aria-label="Buscar estación"
        title={`Buscar estación · atajos: / o ${SHORTCUT_HINT}`}
        placeholder={isLoading ? 'Cargando estaciones…' : 'Buscar estación…'}
        value={query}
        onChange={(event) => {
          setQuery(event.target.value)
          setOpen(true)
        }}
        onFocus={() => {
          if (skipFocusOpen.current) {
            skipFocusOpen.current = false
            return
          }
          setOpen(true)
        }}
        onClick={() => {
          skipFocusOpen.current = false
          setOpen(true)
        }}
        onKeyDown={onKeyDown}
        className={cn(
          /* The shortcut hint sits where the clear button appears, so the field
             keeps one trailing slot and never changes width. `pr-14` is the
             width of the widest hint ("Ctrl K") plus its inset; the shell's rail
             is 224 px, so a second `/` chip would push into the search icon. */
          'h-8 w-full rounded-[3px] border border-line bg-panel pl-8 pr-14 text-caption text-fg focus:border-accent focus:bg-panel-2 focus:outline-none',
          'placeholder:text-fg-3 focus:border-accent focus:outline-none',
        )}
      />
      {!query ? (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute right-2 top-1/2 flex -translate-y-1/2 items-center text-caption font-medium whitespace-nowrap text-fg-3"
        >
          {/* One chip only: the rail is 224 px and two chips overlapped the
              search icon. `/` stays in the field's `title` and is still bound. */}
          <kbd className="rounded-chip border border-line bg-panel-2 px-1 font-mono leading-4">
            {SHORTCUT_HINT}
          </kbd>
        </span>
      ) : null}
      <p role="status" aria-live="polite" className="sr-only">
        {open ? countLabel : ''}
      </p>
      {query ? (
        <button
          type="button"
          aria-label="Limpiar búsqueda"
          onClick={() => {
            setQuery('')
            inputRef.current?.focus()
          }}
          className="absolute right-2 top-1/2 -translate-y-1/2 text-fg-3 hover:text-fg"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      ) : null}

      {open && results.length > 0 ? (
        <ul
          id="station-search-results"
          role="listbox"
          /* Popover row (§3): a 4 px rise plus opacity at --motion-fast. The
             pointer never animates the list itself. */
          className="motion-flat absolute left-0 right-0 top-full z-50 mt-1 max-h-64 overflow-y-auto rounded-[3px] border border-line bg-panel py-1 transition-[opacity,transform] duration-[var(--motion-fast)] ease-[var(--ease-ui)] starting:translate-y-1 starting:opacity-0"
        >
          {results.map((city, index) => (
            <li
              key={city.name}
              id={`station-search-option-${index}`}
              role="option"
              aria-selected={index === highlight}
            >
              <button
                type="button"
                onPointerEnter={() => setHighlight(index)}
                onClick={() => choose(city)}
                /* An instant background swap: arrow keys must not animate the
                   highlight. */
                className={cn(
                  'flex w-full items-center px-3 py-1.5 text-left text-xs',
                  index === highlight ? 'bg-panel-2 text-fg' : 'text-fg-2',
                )}
              >
                {city.name}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}
