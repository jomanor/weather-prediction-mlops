import { Suspense } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'

import { AppShell } from '@/app/AppShell'
import { ErrorBoundary } from '@/app/ErrorBoundary'
import { FEATURES, REDIRECTS } from '@/app/registry'
import { LoadingBlock } from '@/components/ui/Feedback'

/** Route table generated from the feature registry, one lazy chunk per route. */
export function AppRoutes() {
  const location = useLocation()
  return (
    <Routes>
      <Route element={<AppShell />}>
        {FEATURES.flatMap((feature) =>
          feature.routes.map((route) => {
            const Page = route.component
            return (
              <Route
                key={`${feature.id}:${route.path || 'index'}`}
                index={route.path === ''}
                path={route.path || undefined}
                element={
                  <ErrorBoundary resetKey={`${location.pathname}${location.search}`}>
                    <Suspense fallback={<LoadingBlock label="Cargando sección…" />}>
                      <Page />
                    </Suspense>
                  </ErrorBoundary>
                }
              />
            )
          }),
        )}
        {REDIRECTS.map((redirect) => (
          <Route
            key={redirect.from}
            path={redirect.from}
            element={<RegistryRedirect to={redirect.to} />}
          />
        ))}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}

function RegistryRedirect({ to }: { to: string }) {
  const location = useLocation()
  const [pathname, query = ''] = to.split('?')
  const params = new URLSearchParams(location.search)
  for (const [key, value] of new URLSearchParams(query)) params.set(key, value)
  const search = params.toString()
  return <Navigate to={`${pathname}${search ? `?${search}` : ''}`} replace />
}
