import { act, fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useRef, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  DraggableDialog,
  FloatingWindow,
  KeyboardShortcutsWindow,
  SpatialWorkspaceProvider,
  useSpatialWorkspace,
} from '@/components/spatial'
import { dispatchShortcutsToggle, readWindowState } from '@/lib/spatial'

/** jsdom has no native PointerEvent constructor; attach pointer fields explicitly. */
function dispatchPointer(
  target: EventTarget,
  type: string,
  properties: Record<string, unknown>,
): void {
  const event = new Event(type, { bubbles: true, cancelable: true })
  for (const [key, value] of Object.entries(properties)) {
    Object.defineProperty(event, key, { value, configurable: true })
  }
  act(() => {
    target.dispatchEvent(event)
  })
}

function mockMedia({ coarse = false, desktop = true } = {}) {
  window.matchMedia = vi.fn().mockImplementation(
    (query: string) =>
      ({
        matches:
          query === '(pointer: coarse)'
            ? coarse
            : query === '(min-width: 768px)'
              ? desktop
              : /min-width/.test(query),
        media: query,
        onchange: null,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        addListener: vi.fn(),
        removeListener: vi.fn(),
        dispatchEvent: vi.fn(),
      }) as unknown as MediaQueryList,
  )
}

afterEach(() => {
  localStorage.clear()
  document.documentElement.dataset.motion = 'off'
  document.body.style.overflow = ''
  mockMedia({ coarse: false, desktop: true })
})

describe('FloatingWindow and SpatialWorkspaceProvider', () => {
  it('drags via pointer capture with GPU translate3d, snaps magnetically, and persists to meteoml.spatial.v1', () => {
    document.documentElement.dataset.motion = 'off'
    render(
      <SpatialWorkspaceProvider>
        <FloatingWindow
          id="map-inspector"
          title="Inspector"
          badge={<span>3 activas</span>}
          defaultPosition={() => ({ x: 100, y: 100 })}
          defaultSize={{ width: 280, height: 220 }}
        >
          <p>Contenido inspector</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    const win = screen.getByRole('region', { name: 'Inspector' })
    expect(win.style.transform).toBe('translate3d(100px, 100px, 0)')

    const titlebar = screen.getByText('Inspector').closest('[tabindex="0"]') as HTMLElement
    dispatchPointer(titlebar, 'pointerdown', { button: 0, pointerId: 1, clientX: 110, clientY: 110 })
    /* Move near left-top viewport edge (100 - 82 = 18 -> within 16px of margin 12 => snaps to 12!). */
    dispatchPointer(window, 'pointermove', { pointerId: 1, clientX: 28, clientY: 28 })
    expect(win.dataset.dragging).toBe('true')
    expect(win.dataset.snappedX).toBe('left')
    expect(win.dataset.snappedY).toBe('top')

    dispatchPointer(window, 'pointerup', { pointerId: 1, clientX: 28, clientY: 28 })
    expect(win.dataset.dragging).toBeUndefined()
    expect(win.style.transform).toBe('translate3d(12px, 12px, 0)')
    expect(readWindowState('map-inspector')).toEqual({ x: 12, y: 12, minimized: false })
  })

  it('bypasses magnetic snapping when Alt is held', () => {
    document.documentElement.dataset.motion = 'off'
    render(
      <SpatialWorkspaceProvider>
        <FloatingWindow
          id="free-win"
          title="Libre"
          defaultPosition={() => ({ x: 100, y: 100 })}
          defaultSize={{ width: 240, height: 180 }}
        >
          <p>Cuerpo</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    const win = screen.getByRole('region', { name: 'Libre' })
    const titlebar = screen.getByText('Libre').closest('[tabindex="0"]') as HTMLElement
    dispatchPointer(titlebar, 'pointerdown', { button: 0, pointerId: 2, clientX: 100, clientY: 100 })
    dispatchPointer(window, 'pointermove', { pointerId: 2, clientX: 20, clientY: 20, altKey: true })
    expect(win.dataset.snappedX).toBeUndefined()
    dispatchPointer(window, 'pointerup', { pointerId: 2, clientX: 20, clientY: 20, altKey: true })
    expect(win.style.transform).toBe('translate3d(20px, 20px, 0)')
  })

  it('manages multi-window z-index focus stack (25..44) and global resetAllWindows()', async () => {
    document.documentElement.dataset.motion = 'off'

    function ResetControl() {
      const { resetAllWindows, hasCustomLayout } = useSpatialWorkspace()
      return (
        <button type="button" onClick={resetAllWindows} data-custom={String(hasCustomLayout)}>
          Restaurar todo
        </button>
      )
    }

    render(
      <SpatialWorkspaceProvider>
        <ResetControl />
        <FloatingWindow id="win-a" title="Ventana A" defaultPosition={() => ({ x: 40, y: 40 })}>
          <p>A</p>
        </FloatingWindow>
        <FloatingWindow id="win-b" title="Ventana B" defaultPosition={() => ({ x: 200, y: 60 })}>
          <p>B</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    const winA = screen.getByRole('region', { name: 'Ventana A' })
    const winB = screen.getByRole('region', { name: 'Ventana B' })
    expect(Number(winA.style.zIndex)).toBeGreaterThanOrEqual(25)
    expect(Number(winB.style.zIndex)).toBeGreaterThan(Number(winA.style.zIndex))

    /* Clicking Ventana A brings it to the top of the floating stack. */
    fireEvent.pointerDown(winA)
    expect(Number(winA.style.zIndex)).toBeGreaterThan(Number(winB.style.zIndex))
    expect(winA.dataset.focused).toBe('true')
    expect(winB.dataset.focused).toBe('false')

    /* Move Ventana A with keyboard ArrowRight + Shift (+48px), then reset all windows. */
    const titlebarA = screen.getByText('Ventana A').closest('[tabindex="0"]') as HTMLElement
    act(() => {
      titlebarA.focus()
    })
    fireEvent.keyDown(titlebarA, { key: 'ArrowRight', shiftKey: true })
    expect(winA.style.transform).toBe('translate3d(88px, 40px, 0)')
    expect(screen.getByRole('button', { name: 'Restaurar todo' })).toHaveAttribute('data-custom', 'true')

    await userEvent.click(screen.getByRole('button', { name: 'Restaurar todo' }))
    expect(winA.style.transform).toBe('translate3d(40px, 40px, 0)')
    expect(readWindowState('win-a')).toBeNull()
  })

  it('minimizes into a pill on titlebar double-click while keeping badge visible, and supports resize handles', () => {
    document.documentElement.dataset.motion = 'off'
    render(
      <SpatialWorkspaceProvider>
        <FloatingWindow
          id="pill-win"
          title="Capas"
          badge={<span>2 activas</span>}
          defaultPosition={() => ({ x: 24, y: 24 })}
          defaultSize={{ width: 260, height: 200 }}
          minSize={{ width: 220, height: 140 }}
          maxSize={{ width: 420, height: 360 }}
          resizable={['e', 'se']}
        >
          <p>Lista de capas</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    const win = screen.getByRole('region', { name: 'Capas' })
    const titlebar = screen.getByText('Capas').closest('[tabindex="0"]') as HTMLElement

    /* Resize via right edge handle directly mutating style.width. */
    const resizeE = screen.getByRole('separator', { name: 'Redimensionar ancho de Capas' })
    dispatchPointer(resizeE, 'pointerdown', { button: 0, pointerId: 3, clientX: 284, clientY: 80 })
    dispatchPointer(window, 'pointermove', { pointerId: 3, clientX: 344, clientY: 80 })
    expect(win.style.width).toBe('320px')
    dispatchPointer(window, 'pointerup', { pointerId: 3, clientX: 344, clientY: 80 })
    expect(readWindowState('pill-win')?.width).toBe(320)

    /* Double-click titlebar collapses into pill while preserving title + badge. */
    fireEvent.doubleClick(titlebar)
    expect(win.dataset.minimized).toBe('true')
    expect(screen.queryByText('Lista de capas')).toBeNull()
    expect(screen.getByText('2 activas')).toBeInTheDocument()

    /* Double-click again restores body. */
    fireEvent.doubleClick(titlebar)
    expect(win.dataset.minimized).toBe('false')
    expect(screen.getByText('Lista de capas')).toBeInTheDocument()
  })

  it('renders clean mobileFallback automatically on narrow or coarse viewports', () => {
    mockMedia({ coarse: true, desktop: false })
    render(
      <SpatialWorkspaceProvider>
        <FloatingWindow
          id="mobile-win"
          title="Capas"
          defaultPosition={() => ({ x: 12, y: 12 })}
          mobileFallback={<div data-testid="mobile-sheet">Hoja móvil</div>}
        >
          <p>Escritorio</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    expect(screen.getByTestId('mobile-sheet')).toBeInTheDocument()
    expect(screen.queryByText('Escritorio')).toBeNull()
  })

  it('supports window-level R reset, root/titlebar Arrow+Shift movement, and z-ordered Escape without hijacking inputs or Ctrl+R', () => {
    document.documentElement.dataset.motion = 'off'
    const onCloseA = vi.fn()
    const onCloseB = vi.fn()

    function MultiClosableHarness() {
      const [openA, setOpenA] = useState(true)
      const [openB, setOpenB] = useState(true)
      return (
        <SpatialWorkspaceProvider>
          <input aria-label="Filtro externo" />
          {openA ? (
            <FloatingWindow
              id="win-kb-a"
              title="Ventana KB A"
              defaultPosition={() => ({ x: 60, y: 60 })}
              defaultSize={{ width: 260, height: 180 }}
              onClose={() => {
                onCloseA()
                setOpenA(false)
              }}
            >
              <button type="button">Acción A</button>
            </FloatingWindow>
          ) : null}
          {openB ? (
            <FloatingWindow
              id="win-kb-b"
              title="Ventana KB B"
              defaultPosition={() => ({ x: 220, y: 80 })}
              defaultSize={{ width: 260, height: 180 }}
              onClose={() => {
                onCloseB()
                setOpenB(false)
              }}
            >
              <button type="button">Acción B</button>
            </FloatingWindow>
          ) : null}
        </SpatialWorkspaceProvider>
      )
    }

    render(<MultiClosableHarness />)

    const winA = screen.getByRole('region', { name: 'Ventana KB A' })
    const titlebarA = screen.getByText('Ventana KB A').closest('[data-spatial-titlebar="true"]') as HTMLElement

    /* Pointer-down on titlebar focuses it so Arrow / Shift+Arrow work right after dragging/clicking. */
    dispatchPointer(titlebarA, 'pointerdown', { button: 0, pointerId: 11, clientX: 80, clientY: 70 })
    dispatchPointer(window, 'pointerup', { pointerId: 11, clientX: 80, clientY: 70 })
    expect(titlebarA).toHaveFocus()

    fireEvent.keyDown(titlebarA, { key: 'ArrowRight' })
    expect(winA.style.transform).toBe('translate3d(76px, 60px, 0)')

    /* Arrow + Shift also works when focus is on the window root container itself. */
    act(() => {
      winA.focus()
    })
    fireEvent.keyDown(winA, { key: 'ArrowDown', shiftKey: true })
    expect(winA.style.transform).toBe('translate3d(76px, 108px, 0)')

    /* Arrow keys on an inner button or outside on body must NOT move the window. */
    const innerBtn = screen.getByRole('button', { name: 'Acción A' })
    act(() => {
      innerBtn.focus()
    })
    fireEvent.keyDown(innerBtn, { key: 'ArrowRight' })
    expect(winA.style.transform).toBe('translate3d(76px, 108px, 0)')
    fireEvent.keyDown(document.body, { key: 'ArrowLeft' })
    expect(winA.style.transform).toBe('translate3d(76px, 108px, 0)')

    /* Ctrl+R must NEVER be hijacked (browser reload). */
    const ctrlREvent = new KeyboardEvent('keydown', {
      key: 'r',
      ctrlKey: true,
      bubbles: true,
      cancelable: true,
    })
    act(() => {
      innerBtn.dispatchEvent(ctrlREvent)
    })
    expect(ctrlREvent.defaultPrevented).toBe(false)
    expect(winA.style.transform).toBe('translate3d(76px, 108px, 0)')

    /* Typing R inside an input must NEVER reset the floating window. */
    const externalInput = screen.getByLabelText('Filtro externo')
    fireEvent.keyDown(externalInput, { key: 'r' })
    expect(winA.style.transform).toBe('translate3d(76px, 108px, 0)')

    /* Bare R resets the focused floating window even when focus is on an inner button (not titlebar). */
    fireEvent.keyDown(innerBtn, { key: 'r' })
    expect(winA.style.transform).toBe('translate3d(60px, 60px, 0)')

    /* Escape closes the topmost closable window (winA was brought to front), then winB on second Escape. */
    fireEvent.keyDown(innerBtn, { key: 'Escape' })
    expect(onCloseA).toHaveBeenCalledTimes(1)
    expect(onCloseB).not.toHaveBeenCalled()
    expect(screen.queryByRole('region', { name: 'Ventana KB A' })).toBeNull()

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(onCloseB).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('region', { name: 'Ventana KB B' })).toBeNull()
  })

  it('resets a persisted customized floating window with bare R even before any window is focused', () => {
    document.documentElement.dataset.motion = 'off'
    localStorage.setItem(
      'meteoml.spatial.v1',
      JSON.stringify({ version: 1, windows: { 'persisted-win': { x: 240, y: 180, minimized: false } } }),
    )

    render(
      <SpatialWorkspaceProvider>
        <FloatingWindow
          id="persisted-win"
          title="Persistida"
          defaultPosition={() => ({ x: 40, y: 40 })}
          defaultSize={{ width: 240, height: 160 }}
        >
          <p>Contenido</p>
        </FloatingWindow>
      </SpatialWorkspaceProvider>,
    )

    const win = screen.getByRole('region', { name: 'Persistida' })
    expect(win.style.transform).toBe('translate3d(240px, 180px, 0)')

    fireEvent.keyDown(document.body, { key: 'R' })
    expect(win.style.transform).toBe('translate3d(40px, 40px, 0)')
  })
})

describe('DraggableDialog', () => {
  it('uses CSS individual translate with dialog-enter, traps Tab, drags, double-click resets, and closes on Escape', async () => {
    document.documentElement.dataset.motion = 'off'

    function Harness() {
      const [open, setOpen] = useState(false)
      const triggerRef = useRef<HTMLButtonElement>(null)
      return (
        <SpatialWorkspaceProvider>
          <button ref={triggerRef} type="button" onClick={() => setOpen(true)}>
            Abrir modal
          </button>
          <DraggableDialog
            id="test-modal"
            open={open}
            onClose={() => setOpen(false)}
            title="Comparativa"
            subtitle="Madrid · 90 días"
            closeLabel="Cerrar modal"
            backdropTestId="modal-backdrop"
            returnFocusRef={triggerRef}
          >
            <button type="button">Acción interna</button>
          </DraggableDialog>
        </SpatialWorkspaceProvider>
      )
    }

    render(<Harness />)
    const trigger = screen.getByRole('button', { name: 'Abrir modal' })
    await userEvent.click(trigger)

    const dialog = screen.getByRole('dialog', { name: 'Comparativa' })
    expect(dialog.className).toContain('dialog-enter')
    expect(dialog.parentElement).toBe(screen.getByTestId('modal-backdrop'))
    expect(Number(dialog.parentElement?.style.zIndex)).toBeGreaterThanOrEqual(55)
    expect(screen.getByRole('button', { name: 'Cerrar modal' })).toHaveFocus()
    expect(document.body.style.overflow).toBe('hidden')

    /* Drag via titlebar updates CSS individual `translate` without touching `transform`. */
    const header = within(dialog).getByRole('heading', { level: 2 }).closest('header') as HTMLElement
    dispatchPointer(header, 'pointerdown', { button: 0, pointerId: 4, clientX: 400, clientY: 200 })
    dispatchPointer(window, 'pointermove', { pointerId: 4, clientX: 480, clientY: 240 })
    dispatchPointer(window, 'pointerup', { pointerId: 4, clientX: 480, clientY: 240 })
    expect(dialog.style.translate).toBe('80px 40px')
    expect(dialog.style.transform).toBe('')

    /* Double-click titlebar resets to center (0px 0px). */
    fireEvent.doubleClick(header)
    expect(dialog.style.translate).toBe('0px 0px')

    /* Drag again, move focus to close button, and verify bare R resets without needing header focus. */
    dispatchPointer(header, 'pointerdown', { button: 0, pointerId: 5, clientX: 400, clientY: 200 })
    dispatchPointer(window, 'pointermove', { pointerId: 5, clientX: 460, clientY: 230 })
    dispatchPointer(window, 'pointerup', { pointerId: 5, clientX: 460, clientY: 230 })
    expect(dialog.style.translate).toBe('60px 30px')

    const closeBtn = screen.getByRole('button', { name: 'Cerrar modal' })
    act(() => {
      closeBtn.focus()
    })
    fireEvent.keyDown(closeBtn, { key: 'r' })
    expect(dialog.style.translate).toBe('0px 0px')

    /* Escape closes and restores focus to trigger and scroll overflow. */
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(trigger).toHaveFocus()
    expect(document.body.style.overflow).toBe('')
  })

  it('portals into document.body, exposes keyboard-focusable titlebar/resize handle, removes maxWidth on resize, and traps single-focusable/stray focus', async () => {
    document.documentElement.dataset.motion = 'off'

    const { container } = render(
      <SpatialWorkspaceProvider>
        <div className="route-enter" data-testid="transformed-parent">
          <DraggableDialog
            id="portal-modal"
            open
            onClose={() => {}}
            title="Galería"
            closeLabel="Cerrar galería"
            backdropTestId="portal-backdrop"
            maxWidthClassName="max-w-3xl"
            minSize={{ width: 420, height: 320 }}
          >
            <p>Sin controles extra</p>
          </DraggableDialog>
        </div>
      </SpatialWorkspaceProvider>,
    )

    const backdrop = screen.getByTestId('portal-backdrop')
    const dialog = screen.getByRole('dialog', { name: 'Galería' })
    /* Portaled straight into document.body, never trapped inside .route-enter. */
    expect(backdrop.parentElement).toBe(document.body)
    expect(container.querySelector('[data-testid="portal-backdrop"]')).toBeNull()

    const header = within(dialog).getByRole('heading', { level: 2 }).closest('header') as HTMLElement
    const resizeHandle = within(dialog).getByRole('separator', { name: 'Redimensionar diálogo' })
    expect(header).toHaveAttribute('tabindex', '0')
    expect(resizeHandle).toHaveAttribute('tabindex', '0')

    /* Keyboard resize widens past max-w-* by setting style.maxWidth = 'none', and reset clears it. */
    act(() => {
      resizeHandle.focus()
    })
    fireEvent.keyDown(resizeHandle, { key: 'ArrowRight', shiftKey: true })
    expect(dialog.style.width).not.toBe('')
    expect(dialog.style.maxWidth).toBe('none')

    fireEvent.doubleClick(resizeHandle)
    expect(dialog.style.maxWidth).toBe('')

    /* Stray focus inside dialog is pulled back into focusable controls on Tab. */
    dialog.tabIndex = -1
    act(() => {
      dialog.focus()
    })
    fireEvent.keyDown(dialog, { key: 'Tab' })
    expect(header).toHaveFocus()
  })

  it('traps Tab when only one focusable element exists (mobile non-interactive dialog)', () => {
    mockMedia({ coarse: true, desktop: false })

    render(
      <SpatialWorkspaceProvider>
        <DraggableDialog
          id="single-focus-modal"
          open
          onClose={() => {}}
          title="Aviso"
          closeLabel="Cerrar aviso"
        >
          <p>Solo texto</p>
        </DraggableDialog>
      </SpatialWorkspaceProvider>,
    )

    const closeBtn = screen.getByRole('button', { name: 'Cerrar aviso' })
    expect(closeBtn).toHaveFocus()
    const tabEvent = new KeyboardEvent('keydown', { key: 'Tab', bubbles: true, cancelable: true })
    act(() => {
      closeBtn.dispatchEvent(tabEvent)
    })
    expect(tabEvent.defaultPrevented).toBe(true)
    expect(closeBtn).toHaveFocus()
  })

  it('shrinks custom window dimensions inside reclamp() when the viewport shrinks and detaches drag listeners on unmount', () => {
    document.documentElement.dataset.motion = 'off'
    const originalWidth = window.innerWidth
    const originalHeight = window.innerHeight
    Object.defineProperty(window, 'innerWidth', { value: 1440, configurable: true })
    Object.defineProperty(window, 'innerHeight', { value: 900, configurable: true })

    const removeSpy = vi.spyOn(window, 'removeEventListener')
    try {
      const { unmount } = render(
        <SpatialWorkspaceProvider>
          <FloatingWindow
            id="shrink-win"
            title="Redimensionable"
            defaultPosition={() => ({ x: 40, y: 40 })}
            defaultSize={{ width: 900, height: 600 }}
            minSize={{ width: 320, height: 240 }}
            resizable={['se']}
          >
            <p>Contenido</p>
          </FloatingWindow>
        </SpatialWorkspaceProvider>,
      )

      const win = screen.getByRole('region', { name: 'Redimensionable' })
      const handle = screen.getByRole('separator', { name: 'Redimensionar Redimensionable' })
      dispatchPointer(handle, 'pointerdown', { button: 0, pointerId: 9, clientX: 940, clientY: 640 })
      dispatchPointer(window, 'pointermove', { pointerId: 9, clientX: 1140, clientY: 740 })
      dispatchPointer(window, 'pointerup', { pointerId: 9, clientX: 1140, clientY: 740 })
      expect(Number.parseInt(win.style.width, 10)).toBeGreaterThan(950)

      /* Viewport shrinks to 820x500 -> reclamp shrinks custom size to stay onscreen. */
      Object.defineProperty(window, 'innerWidth', { value: 820, configurable: true })
      Object.defineProperty(window, 'innerHeight', { value: 500, configurable: true })
      act(() => {
        window.dispatchEvent(new Event('resize'))
      })
      expect(Number.parseInt(win.style.width, 10)).toBeLessThanOrEqual(820 - 24)
      expect(Number.parseInt(win.style.height, 10)).toBeLessThanOrEqual(500 - 24)

      /* Start a drag and unmount mid-drag -> window pointer listeners must be detached. */
      const titlebar = screen.getByText('Redimensionable').closest('[tabindex="0"]') as HTMLElement
      removeSpy.mockClear()
      dispatchPointer(titlebar, 'pointerdown', { button: 0, pointerId: 10, clientX: 100, clientY: 100 })
      unmount()

      const removedTypes = removeSpy.mock.calls.map(([type]) => type)
      expect(removedTypes).toContain('pointermove')
      expect(removedTypes).toContain('pointerup')
      expect(removedTypes).toContain('pointercancel')
    } finally {
      removeSpy.mockRestore()
      Object.defineProperty(window, 'innerWidth', { value: originalWidth, configurable: true })
      Object.defineProperty(window, 'innerHeight', { value: originalHeight, configurable: true })
    }
  })
})

describe('KeyboardShortcutsWindow', () => {
  it('toggles on bare ? (ignoring inputs), responds to dispatchShortcutsToggle, and closes on Escape', () => {
    document.documentElement.dataset.motion = 'off'
    render(
      <SpatialWorkspaceProvider>
        <input aria-label="Campo" />
        <KeyboardShortcutsWindow />
      </SpatialWorkspaceProvider>,
    )

    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()

    /* Typing ? inside an input must not open the window. */
    const input = screen.getByLabelText('Campo')
    fireEvent.keyDown(input, { key: '?' })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()

    /* Pressing ? with shiftKey:true (US Shift+/ and Spanish Shift+') opens the draggable cheatsheet. */
    fireEvent.keyDown(document.body, { key: '?', shiftKey: true })
    const dialog = screen.getByRole('dialog', { name: 'Atajos de teclado' })
    expect(dialog).toBeInTheDocument()
    expect(within(dialog).getByText('Abrir paleta de comandos')).toBeInTheDocument()
    expect(within(dialog).getByText('Reordenar columna enfocada')).toBeInTheDocument()

    /* Titlebar receives focus on open so Arrow + Shift and R work immediately without clicking. */
    const titlebar = dialog.querySelector('[data-spatial-titlebar="true"]') as HTMLElement
    expect(titlebar).toHaveFocus()
    const initialTransform = dialog.style.transform
    fireEvent.keyDown(titlebar, { key: 'ArrowLeft', shiftKey: true })
    expect(dialog.style.transform).not.toBe(initialTransform)
    fireEvent.keyDown(titlebar, { key: 'r' })
    expect(dialog.style.transform).toBe(initialTransform)

    /* Pressing ? with shiftKey:true again toggles it closed cleanly. */
    fireEvent.keyDown(titlebar, { key: '?', shiftKey: true })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()

    /* Reopen with ? and verify Escape closes cleanly. */
    fireEvent.keyDown(document.body, { key: '?', shiftKey: true })
    expect(screen.getByRole('dialog', { name: 'Atajos de teclado' })).toBeInTheDocument()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()

    /* Programmatic toggle event opens it from Command Palette or footer button. */
    act(() => {
      dispatchShortcutsToggle()
    })
    expect(screen.getByRole('dialog', { name: 'Atajos de teclado' })).toBeInTheDocument()
    act(() => {
      dispatchShortcutsToggle()
    })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()
  })

  it('coordinates Escape so a topmost DraggableDialog closes first and KeyboardShortcutsWindow closes on the next Escape', () => {
    document.documentElement.dataset.motion = 'off'

    function LayeredHarness() {
      const [modalOpen, setModalOpen] = useState(true)
      return (
        <SpatialWorkspaceProvider>
          <KeyboardShortcutsWindow />
          <DraggableDialog
            id="top-modal"
            open={modalOpen}
            onClose={() => setModalOpen(false)}
            title="Modal superior"
          >
            <p>Encima</p>
          </DraggableDialog>
        </SpatialWorkspaceProvider>
      )
    }

    render(<LayeredHarness />)
    act(() => {
      dispatchShortcutsToggle()
    })

    expect(screen.getByRole('dialog', { name: 'Atajos de teclado' })).toBeInTheDocument()
    expect(screen.getByRole('dialog', { name: 'Modal superior' })).toBeInTheDocument()

    /* First Escape dismisses only the modal dialog; shortcuts stays open. */
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Modal superior' })).toBeNull()
    expect(screen.getByRole('dialog', { name: 'Atajos de teclado' })).toBeInTheDocument()

    /* Second Escape dismisses the shortcuts window. */
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: 'Atajos de teclado' })).toBeNull()
  })
})
