import { Component, type ErrorInfo, type ReactNode } from 'react'

import { Button } from '@/components/ui/Button'
import { ErrorState } from '@/components/ui/Feedback'
import { Panel } from '@/components/ui/Panel'

interface ErrorBoundaryProps {
  children: ReactNode
  /** Changing this key clears an active error state (e.g. on route navigation). */
  resetKey?: string | number
  title?: string
  description?: string
  compact?: boolean
  onReset?: () => void
  /** Override for tests; defaults to `window.location.reload()`. */
  onReload?: () => void
}

interface ErrorBoundaryState {
  error: Error | null
}

function isChunkLoadError(error: Error): boolean {
  const text = `${error.name} ${error.message}`
  return /ChunkLoadError|Failed to fetch dynamically imported module|Importing a module script failed/i.test(
    text,
  )
}

/**
 * Editorial React error boundary: isolates render/chunk/WebGL crashes inside a
 * recoverable panel so the navigation shell stays operable.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(_error: Error, _info: ErrorInfo) {
    /* State already captured by `getDerivedStateFromError`; avoid leaking
       unstructured console noise in production builds. */
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null })
    }
  }

  private handleReset = () => {
    this.props.onReset?.()
    this.setState({ error: null })
  }

  private handleReload = () => {
    if (this.props.onReload) {
      this.props.onReload()
      return
    }
    window.location.reload()
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children

    const chunkFailure = isChunkLoadError(error)
    const title =
      this.props.title ??
      (chunkFailure ? 'Se ha actualizado la aplicación' : 'Error al mostrar esta vista')
    const description =
      this.props.description ??
      (chunkFailure
        ? 'No se pudo cargar el módulo de esta sección. Recarga la página para obtener la última versión.'
        : 'Ha ocurrido un fallo inesperado al renderizar esta sección. Puedes reintentar o recargar la página.')

    const content = (
      <Panel>
        <ErrorState
          title={title}
          description={description}
          action={
            <div className="flex flex-wrap items-center justify-center gap-2">
              <Button variant="primary" size="sm" onClick={this.handleReset}>
                Reintentar
              </Button>
              <Button variant="outline" size="sm" onClick={this.handleReload}>
                Recargar página
              </Button>
            </div>
          }
        />
      </Panel>
    )

    if (this.props.compact) return content
    return <div className="px-4 py-6 sm:px-6">{content}</div>
  }
}
