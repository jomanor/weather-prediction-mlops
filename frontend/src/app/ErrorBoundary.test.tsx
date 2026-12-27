import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ErrorBoundary } from '@/app/ErrorBoundary'

function Exploding({ shouldThrow, message = 'boom' }: { shouldThrow: boolean; message?: string }) {
  if (shouldThrow) throw new Error(message)
  return <p>vista recuperada</p>
}

describe('ErrorBoundary', () => {
  let consoleSpy: { mockRestore: () => void }

  beforeEach(() => {
    consoleSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
  })

  afterEach(() => {
    consoleSpy.mockRestore()
  })

  it('catches render errors and recovers when the user clicks Reintentar', async () => {
    const onReset = vi.fn()

    function Harness() {
      const [broken, setBroken] = useState(true)
      return (
        <ErrorBoundary
          onReset={() => {
            onReset()
            setBroken(false)
          }}
        >
          <Exploding shouldThrow={broken} />
        </ErrorBoundary>
      )
    }

    render(<Harness />)

    expect(screen.getByText('Error al mostrar esta vista')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Reintentar' }))

    expect(onReset).toHaveBeenCalledTimes(1)
    expect(screen.getByText('vista recuperada')).toBeInTheDocument()
  })

  it('offers reload recovery and surfaces stale-chunk copy on dynamic import errors', async () => {
    const onReload = vi.fn()
    render(
      <ErrorBoundary onReload={onReload}>
        <Exploding
          shouldThrow
          message="Failed to fetch dynamically imported module: /assets/StationPage.js"
        />
      </ErrorBoundary>,
    )

    expect(screen.getByText('Se ha actualizado la aplicación')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Recargar página' }))
    expect(onReload).toHaveBeenCalledTimes(1)
  })

  it('clears the error automatically when resetKey changes', () => {
    const { rerender } = render(
      <ErrorBoundary resetKey="/estaciones">
        <Exploding shouldThrow />
      </ErrorBoundary>,
    )
    expect(screen.getByText('Error al mostrar esta vista')).toBeInTheDocument()

    rerender(
      <ErrorBoundary resetKey="/sistema">
        <Exploding shouldThrow={false} />
      </ErrorBoundary>,
    )
    expect(screen.getByText('vista recuperada')).toBeInTheDocument()
  })
})
