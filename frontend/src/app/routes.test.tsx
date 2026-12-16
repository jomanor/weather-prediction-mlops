import { render, screen } from '@testing-library/react'
import { MemoryRouter, Outlet, useLocation } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { AppRoutes } from '@/app/routes'

vi.mock('@/app/AppShell', () => ({
  AppShell: () => <Outlet />,
}))

vi.mock('@/features/station/StationPage', () => ({
  StationPage: () => {
    const location = useLocation()
    return <output data-testid="location">{location.pathname + location.search}</output>
  },
}))

describe('legacy route redirects', () => {
  it('keeps the selected station when opening an old station link', async () => {
    render(
      <MemoryRouter initialEntries={['/stations?city=Madrid']}>
        <AppRoutes />
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('location')).toHaveTextContent('/estaciones?city=Madrid')
  })
})
