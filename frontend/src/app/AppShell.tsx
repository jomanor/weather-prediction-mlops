import { PanelLeft, PanelLeftClose, PanelTop } from 'lucide-react'
import { useEffect, useMemo, useRef } from 'react'
import { NavLink, Outlet, useLocation, useNavigationType } from 'react-router-dom'

import { ErrorBoundary } from '@/app/ErrorBoundary'
import { buildShellNavItems } from '@/app/nav'
import { usePreferences, type NavLayout } from '@/app/preferences'
import { NAV_ITEMS } from '@/app/registry'
import { StationSearch } from '@/components/shell/StationSearch'
import { ThemeToggle } from '@/components/shell/ThemeToggle'
import { KeyboardShortcutsWindow, SpatialWorkspaceProvider } from '@/components/spatial'
import { Segmented, type SegmentedOption } from '@/components/ui/Segmented'
import { cn } from '@/lib/cn'
import { dispatchShortcutsToggle } from '@/lib/spatial'

const LAYOUT_OPTIONS: readonly SegmentedOption<NavLayout>[] = [
  {
    value: 'sidebar',
    label: <PanelLeft aria-hidden="true" className="h-3.5 w-3.5" />,
    title: 'Distribución: Barra lateral',
  },
  {
    value: 'compact',
    label: <PanelLeftClose aria-hidden="true" className="h-3.5 w-3.5" />,
    title: 'Distribución: Barra compacta',
  },
  {
    value: 'topbar',
    label: <PanelTop aria-hidden="true" className="h-3.5 w-3.5" />,
    title: 'Distribución: Barra superior',
  },
]

/**
 * The shell — supports three ad-hoc desktop layouts (`Barra lateral`, `Barra
 * superior`, `Barra compacta`) from `lg` (`1024px+`) upward, while keeping the
 * two-row tablet header (`768–1023`) and compact header + bottom nav below that.
 * One search instance, one navigation tree (with `Mi panel` promoted as a
 * first-class destination); CSS decides where each sits, so there are never
 * duplicate comboboxes or global key listeners.
 */
export function AppShell() {
  const location = useLocation()
  const navigationType = useNavigationType()
  const { navLayout, setNavLayout } = usePreferences()
  const main = useRef<HTMLElement>(null)
  const previousPath = useRef(location.pathname)
  const navItems = useMemo(() => buildShellNavItems(NAV_ITEMS), [])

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

  const isTopbar = navLayout === 'topbar'
  const isCompact = navLayout === 'compact'

  return (
    <SpatialWorkspaceProvider>
      <div className="flex min-h-dvh flex-col bg-bg">
        {/* Keyboard entry point: skip straight to the active surface content. */}
        <a
          href="#main"
          className="fixed left-3 top-3 z-50 flex min-h-11 -translate-y-24 items-center rounded-control border border-line bg-panel px-3 py-2 text-body text-fg focus:translate-y-0"
        >
          Saltar al contenido
        </a>
        <aside
          aria-label="MeteoML"
          data-nav-layout={navLayout}
          className={cn(
            'pt-safe sticky top-0 z-40 grid shrink-0 border-b border-line bg-panel',
            'grid-cols-[minmax(0,1fr)_auto] grid-rows-[3.5rem_3rem]',
            'md:grid-cols-[auto_minmax(0,1fr)_auto] md:grid-rows-[4rem_2.75rem] md:gap-x-3',
            !isTopbar &&
              !isCompact &&
              'lg:fixed lg:inset-y-0 lg:left-0 lg:w-60 lg:grid-cols-1 lg:grid-rows-[auto_auto_1fr_auto] lg:gap-x-0 lg:border-r lg:border-b-0 lg:pt-0',
            isCompact &&
              'lg:fixed lg:inset-y-0 lg:left-0 lg:w-16 lg:grid-cols-1 lg:grid-rows-[auto_auto_1fr_auto] lg:gap-x-0 lg:border-r lg:border-b-0 lg:pt-0',
            isTopbar &&
              'lg:sticky lg:top-0 lg:h-14 lg:w-full lg:grid-cols-[auto_minmax(0,1fr)_10.5rem_auto] lg:grid-rows-1 lg:items-center lg:gap-2 lg:border-b lg:border-r-0 lg:px-3 lg:pt-0 xl:grid-cols-[auto_minmax(0,1fr)_16rem_auto] xl:gap-4 xl:px-6',
          )}
        >
          <div
            className={cn(
              'col-start-1 row-start-1 flex min-w-0 shrink-0 items-center px-3 sm:px-4',
              !isTopbar && !isCompact && 'lg:px-3',
              isCompact && 'lg:justify-center lg:px-0 lg:py-2',
              isTopbar && 'lg:px-0',
            )}
          >
            <NavLink
              to="/"
              aria-label="MeteoML, inicio"
              className={cn(
                'brand-mark inline-flex min-h-11 shrink-0 items-center gap-1.5 whitespace-nowrap text-body font-semibold text-fg sm:gap-2',
                isCompact ? 'lg:min-h-10 lg:w-10 lg:justify-center' : 'lg:min-h-12',
              )}
            >
              <BrandMark />
              <span className={cn(isCompact && 'lg:sr-only')}>meteoml</span>
            </NavLink>
          </div>

          <div
            className={cn(
              'col-start-2 row-start-1 flex shrink-0 items-center justify-end gap-1.5 pr-2 sm:gap-2 sm:pr-3 md:col-start-3 md:pr-4',
              !isTopbar &&
                !isCompact &&
                'lg:col-start-1 lg:row-start-4 lg:mt-auto lg:grid lg:grid-cols-[1fr_auto] lg:items-center lg:gap-x-2 lg:gap-y-1.5 lg:border-t lg:border-line lg:px-3 lg:py-2.5',
              isCompact &&
                'lg:col-start-1 lg:row-start-4 lg:mt-auto lg:flex-col lg:items-center lg:justify-center lg:gap-1.5 lg:border-t lg:border-line lg:px-1.5 lg:py-2.5',
              isTopbar &&
                'lg:col-start-4 lg:row-start-1 lg:flex-row lg:items-center lg:justify-end lg:gap-2 lg:pr-0',
            )}
          >
            <span
              className={cn(
                'hidden text-caption font-medium text-fg-3',
                !isTopbar && !isCompact && 'lg:inline',
              )}
            >
              Vista
            </span>
            {isCompact ? (
              <button
                type="button"
                data-nav-layout-toggle="true"
                onClick={() => setNavLayout('sidebar')}
                aria-label="Distribución: Barra compacta. Cambiar a Barra lateral"
                title="Distribución: Barra compacta · Cambiar a Barra lateral"
                className="motion-ui press-tactile hidden h-8 w-[2.375rem] shrink-0 cursor-pointer items-center justify-center rounded-control border border-line bg-panel text-fg-2 hover:border-line-strong hover:bg-panel-2 hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent lg:inline-flex"
              >
                <PanelLeft aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
              </button>
            ) : (
              <Segmented
                value={navLayout}
                onChange={setNavLayout}
                options={LAYOUT_OPTIONS}
                label="Distribución del menú"
                data-nav-layout-toggle="true"
                className="hidden lg:inline-flex"
              />
            )}
            <span
              className={cn(
                'hidden text-caption font-medium text-fg-3',
                !isTopbar && !isCompact && 'lg:inline',
              )}
            >
              Tema
            </span>
            <ThemeToggle compact={isCompact} />
          </div>

          <div
            className={cn(
              'col-span-2 row-start-2 min-w-0 border-t border-line px-3 py-0.5 sm:px-4 md:col-span-1 md:col-start-2 md:row-start-1 md:flex md:items-center md:border-0 md:px-0 md:py-0',
              !isTopbar && !isCompact && 'lg:col-span-1 lg:col-start-1 lg:row-start-2 lg:block lg:px-3 lg:py-0',
              isCompact &&
                'lg:col-span-1 lg:col-start-1 lg:row-start-2 lg:block lg:px-1.5 lg:py-0 lg:focus-within:relative lg:focus-within:z-50 lg:focus-within:w-64',
              isTopbar && 'lg:col-span-1 lg:col-start-3 lg:row-start-1 lg:block lg:w-full lg:px-0',
            )}
          >
            <StationSearch compact={isCompact} />
          </div>

          <nav
            aria-label="Secciones"
            className={cn(
              'fixed inset-x-0 bottom-0 z-40 grid h-[calc(var(--nav-h)+var(--safe-bottom))] grid-cols-5 border-t border-line bg-panel pb-[var(--safe-bottom)]',
              'md:static md:col-span-3 md:row-start-2 md:flex md:h-11 md:items-stretch md:justify-center md:border-t md:border-b-0 md:pb-0',
              !isTopbar &&
                !isCompact &&
                'lg:col-span-1 lg:col-start-1 lg:row-start-3 lg:h-auto lg:flex-col lg:items-stretch lg:justify-start lg:gap-0.5 lg:self-start lg:border-t-0 lg:px-2 lg:pt-2',
              isCompact &&
                'lg:col-span-1 lg:col-start-1 lg:row-start-3 lg:h-auto lg:flex-col lg:items-center lg:justify-start lg:gap-1 lg:self-start lg:border-t-0 lg:px-1.5 lg:pt-2',
              isTopbar &&
                'lg:col-span-1 lg:col-start-2 lg:row-start-1 lg:h-full lg:flex-row lg:items-center lg:justify-start lg:gap-0.5 lg:border-t-0 lg:px-0 xl:gap-1',
            )}
          >
            {navItems.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === '/'}
                  title={isCompact ? item.label : undefined}
                  onPointerEnter={() => void item.load?.()}
                  onFocus={() => void item.load?.()}
                  className={({ isActive }) =>
                    cn(
                      'nav-indicator flex min-h-16 flex-col items-center justify-center gap-1 px-1.5 text-caption',
                      isTopbar ? 'nav-indicator--bar' : 'nav-indicator--bar nav-indicator--rail',
                      'md:min-h-0 md:flex-row md:gap-2 md:px-3 md:text-label',
                      !isTopbar &&
                        !isCompact &&
                        'lg:min-h-10 lg:justify-start lg:gap-2.5 lg:rounded-control lg:px-3 lg:text-label',
                      isCompact &&
                        'lg:h-10 lg:w-10 lg:justify-center lg:rounded-control lg:px-0',
                      isTopbar &&
                        'lg:h-9 lg:gap-1.5 lg:whitespace-nowrap lg:rounded-control lg:px-2 lg:text-label xl:gap-2 xl:px-3',
                      isActive ? 'bg-accent-soft text-fg' : 'text-fg-2 hover:bg-panel-2 hover:text-fg',
                    )
                  }
                >
                  {Icon ? <Icon aria-hidden className="h-4 w-4 shrink-0" /> : null}
                  <span className={cn('truncate', isCompact && 'lg:sr-only')}>{item.label}</span>
                </NavLink>
              )
            })}
          </nav>
        </aside>

        <div
          className={cn(
            'flex flex-1 flex-col',
            !isTopbar && !isCompact && 'lg:pl-60',
            isCompact && 'lg:pl-16',
          )}
        >
          <main id="main" ref={main} tabIndex={-1} className="min-w-0 flex-1 focus:outline-none">
            <div key={location.pathname} className="route-enter mx-auto w-full max-w-[90rem]">
              <ErrorBoundary resetKey={`${location.pathname}${location.search}`}>
                <Outlet />
              </ErrorBoundary>
            </div>
          </main>

          <footer className="border-t border-line px-4 pt-2.5 pb-[calc(var(--nav-h)+var(--safe-bottom)+0.5rem)] text-caption text-fg-3 sm:px-6 md:pb-2.5">
            <div className="mx-auto flex max-w-[90rem] flex-wrap items-center justify-between gap-x-4 gap-y-1">
              <span>Datos: Open-Meteo, AEMET OpenData, RainViewer y AWS Terrain</span>
              <span className="inline-flex items-center gap-2">
                <span className="nums">meteoml {new Date().getFullYear()}</span>
                <span className="rounded-chip border border-line bg-panel px-1.5 py-0.5 font-mono text-caption text-fg-2">
                  {__BUILD__}
                </span>
                <button
                  type="button"
                  onClick={dispatchShortcutsToggle}
                  aria-label="Atajos de teclado"
                  title="Atajos de teclado (?)"
                  className="inline-flex h-6 min-w-6 items-center justify-center rounded-chip border border-line bg-panel px-1.5 font-mono text-caption text-fg-2 hover:border-line-strong hover:bg-panel-2 hover:text-fg pointer-coarse:hidden"
                >
                  <kbd className="font-mono leading-none">?</kbd>
                </button>
              </span>
            </div>
          </footer>
        </div>
        <KeyboardShortcutsWindow />
      </div>
    </SpatialWorkspaceProvider>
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
