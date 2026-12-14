import { useEffect, useRef } from 'react'
import { NavLink, Outlet, useLocation, useNavigationType } from 'react-router-dom'

import { NAV_ITEMS } from '@/app/registry'
import { StationSearch } from '@/components/shell/StationSearch'
import { ThemeToggle } from '@/components/shell/ThemeToggle'
import { UnitToggle } from '@/components/shell/UnitToggle'
import { cn } from '@/lib/cn'

/**
 * The shell — rail ≥1280, two-row header 768–1279, compact header + bottom nav
 * below that (docs/design/ui-v2.md §4). One search instance, one navigation
 * tree; CSS decides where each sits, so there are no duplicate comboboxes or
 * global key listeners.
 *
 * Route changes scroll to the top only on PUSH (`POP` restores the browser's
 * position) and move focus to the new `h1`; filter/city changes keep focus.
 */
export function AppShell() {
  const location = useLocation()
  const navigationType = useNavigationType()
  const main = useRef<HTMLElement>(null)
  const previousPath = useRef(location.pathname)

  useEffect(() => {
    if (previousPath.current === location.pathname) return
    previousPath.current = location.pathname

    if (navigationType === 'PUSH') window.scrollTo({ top: 0, left: 0 })
    /* The route is lazy, so on a first visit the heading is often not in the DOM
       yet when this effect runs: focusing `main` moves the caret into the new
       page either way, and the heading takes over once it exists. */
    const target = main.current?.querySelector('h1') ?? main.current
    target?.focus?.({ preventScroll: navigationType === 'POP' })
  }, [location.pathname, navigationType])

  return (
    <div className="min-h-screen bg-bg">
      {/* Keyboard entry point: the rail has eleven focusable items before the
          content, so a skip link is the difference between usable and hostile. */}
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-control focus:border focus:border-line focus:bg-panel focus:px-3 focus:py-2 focus:text-body focus:text-fg"
      >
        Saltar al contenido
      </a>
      <aside
        aria-label="MeteoML"
        className={cn(
          'sticky top-0 z-40 grid border-b border-line bg-panel',
          'grid-cols-[minmax(0,1fr)_auto] grid-rows-[3.5rem_3rem]',
          'md:grid-cols-[auto_minmax(0,1fr)_auto] md:grid-rows-[4rem_2.75rem]',
          'xl:fixed xl:inset-y-0 xl:left-0 xl:w-56 xl:grid-cols-1 xl:grid-rows-[auto_auto_1fr_auto] xl:border-r xl:border-b-0',
        )}
      >
        <div className="col-start-1 row-start-1 flex min-w-0 items-center px-4 xl:px-4">
          <NavLink
            to="/"
            aria-label="MeteoML, inicio"
            className="brand-mark flex min-h-11 items-center gap-2 text-body font-semibold text-fg xl:min-h-14"
          >
            <BrandMark />
            <span>meteoml</span>
          </NavLink>
        </div>

        <div className="col-start-2 row-start-1 flex items-center gap-2 pr-3 md:pr-4 xl:col-start-1 xl:row-start-4 xl:mt-auto xl:flex-col xl:items-stretch xl:gap-3 xl:border-t xl:border-line xl:p-4">
          <div className="hidden text-caption text-fg-3 xl:block">Unidades</div>
          <UnitToggle />
          <div className="hidden text-caption text-fg-3 xl:mt-2 xl:block">Tema</div>
          <ThemeToggle />
        </div>

        <div className="col-span-2 row-start-2 min-w-0 border-t border-line px-4 py-2 md:col-span-1 md:col-start-2 md:row-start-1 md:flex md:items-center md:border-0 md:px-0 md:py-0 xl:col-span-1 xl:row-start-2 xl:block xl:px-4 xl:py-0">
          <StationSearch />
        </div>

        <nav
          aria-label="Secciones"
          className={cn(
            'fixed inset-x-0 bottom-0 z-40 grid h-[calc(var(--nav-h)+var(--safe-bottom))] grid-cols-4 border-t border-line bg-panel pb-[var(--safe-bottom)]',
            'md:static md:col-span-3 md:row-start-2 md:flex md:h-11 md:items-stretch md:justify-center md:border-t md:border-b-0 md:pb-0',
            'xl:col-span-1 xl:row-start-3 xl:flex-col xl:items-stretch xl:justify-start xl:gap-0.5 xl:self-start xl:border-t-0 xl:px-2 xl:pt-2',
          )}
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onPointerEnter={() => void item.load?.()}
                onFocus={() => void item.load?.()}
                className={({ isActive }) =>
                  cn(
                    'nav-indicator nav-indicator--bar nav-indicator--rail flex min-h-16 flex-col items-center justify-center gap-1 px-2 text-caption',
                    'md:min-h-0 md:flex-row md:gap-2 md:px-3 md:text-label',
                    'xl:min-h-11 xl:justify-start xl:gap-2.5 xl:rounded-control xl:px-3 xl:text-label',
                    isActive ? 'bg-accent-soft text-fg' : 'text-fg-2 hover:text-fg',
                  )
                }
              >
                {Icon ? <Icon aria-hidden className="h-4 w-4 shrink-0 xl:h-4 xl:w-4" /> : null}
                <span>{item.label}</span>
              </NavLink>
            )
          })}
        </nav>
      </aside>

      <div className="flex min-h-screen flex-col xl:pl-56">
        <main id="main" ref={main} tabIndex={-1} className="min-w-0 flex-1 focus:outline-none">
          <div key={location.pathname} className="route-enter mx-auto w-full max-w-[90rem]">
            <Outlet />
          </div>
        </main>

        <footer className="border-t border-line px-4 pt-2.5 pb-[calc(var(--nav-h)+var(--safe-bottom)+0.5rem)] text-caption text-fg-3 md:pb-2.5">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-4 gap-y-1">
            <span>Datos: Open-Meteo · AEMET OpenData · Radar: RainViewer · Relieve: AWS Terrain</span>
            <span className="nums">
              meteoml · {new Date().getFullYear()} · {__BUILD__}
            </span>
          </div>
        </footer>
      </div>
    </div>
  )
}

/** Three isobars; they shift 2 px once on hover/focus (CSS `brand-isobars`). */
function BrandMark() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 20 20"
      className="h-5 w-5 shrink-0 text-accent"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
    >
      <path className="brand-isobar origin-center" d="M2 6.5c2.5-2 5.5 2 8 0s5.5 2 8 0" />
      <path className="brand-isobar origin-center" d="M2 10c2.5-2 5.5 2 8 0s5.5 2 8 0" />
      <path className="brand-isobar origin-center" d="M2 13.5c2.5-2 5.5 2 8 0s5.5 2 8 0" />
    </svg>
  )
}
