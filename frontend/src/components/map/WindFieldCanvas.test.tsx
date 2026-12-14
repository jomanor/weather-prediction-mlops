import { act, render } from '@testing-library/react'
import type maplibregl from 'maplibre-gl'
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import { WindFieldCanvas } from '@/components/map/WindFieldCanvas'
import type { WindStation } from '@/components/map/wind-field'

/**
 * The canvas is the UI-10 engine: the assertions are lifecycle (RAF running or
 * not) and the frame budget, not pixels. jsdom has no 2D context, so the frame
 * calls are recorded on a stub.
 */

const STATIONS: WindStation[] = [
  { lat: 40.4, lon: -3.7, speed: 12, direction: 210 },
  { lat: 39.5, lon: -0.4, speed: 7, direction: 90 },
]

const context = {
  setTransform: vi.fn(),
  clearRect: vi.fn(),
  fillRect: vi.fn(),
  beginPath: vi.fn(),
  moveTo: vi.fn(),
  lineTo: vi.fn(),
  stroke: vi.fn(),
  arc: vi.fn(),
  fill: vi.fn(),
  globalCompositeOperation: 'source-over',
  globalAlpha: 1,
  fillStyle: '',
  strokeStyle: '',
  lineWidth: 1,
  lineCap: 'round',
}

const frames = new Map<number, FrameRequestCallback>()
let nextFrameId = 1
let visibility: DocumentVisibilityState = 'visible'
const originalMatchMedia = window.matchMedia
let contextSpy: MockInstance | null = null
let rectSpy: MockInstance | null = null
let rafSpy: MockInstance | null = null

Object.defineProperty(document, 'visibilityState', {
  configurable: true,
  get: () => visibility,
})

function createMap() {
  const handlers = new Map<string, Array<() => void>>()
  return {
    getCenter: () => ({ lng: -3.9, lat: 39.9 }),
    getZoom: () => 5,
    getPitch: () => 0,
    /* A flat, linear stand-in for the camera: the viewport covers the wind
     * grid (13.5 deg lon x 8.5 deg lat around Iberia), so a seeded particle
     * lands where the field has support and can actually advance. */
    project: ([lng, lat]: [number, number]) => ({
      x: ((lng + 9.5) / 13.5) * 800,
      y: ((44 - lat) / 8.5) * 600,
    }),
    unproject: ([px, py]: [number, number]) => ({
      lng: -9.5 + (px / 800) * 13.5,
      lat: 44 - (py / 600) * 8.5,
    }),
    on(event: string, callback: () => void) {
      const list = handlers.get(event) ?? []
      list.push(callback)
      handlers.set(event, list)
    },
    off(event: string, callback: () => void) {
      handlers.set(
        event,
        (handlers.get(event) ?? []).filter((entry) => entry !== callback),
      )
    },
    emit(event: string) {
      for (const callback of handlers.get(event) ?? []) callback()
    },
  }
}

function runFrames(time: number) {
  const pending = [...frames.values()]
  frames.clear()
  for (const callback of pending) callback(time)
}

function renderField(overrides: { visible?: boolean } = {}) {
  const map = createMap()
  const view = render(
    <WindFieldCanvas
      map={map as unknown as maplibregl.Map}
      stations={STATIONS}
      visible={overrides.visible ?? true}
      opacity={0.35}
    />,
  )
  return { map, view }
}

beforeEach(() => {
  visibility = 'visible'
  frames.clear()
  nextFrameId = 1
  vi.clearAllMocks()
  rafSpy = vi.fn((callback: FrameRequestCallback) => {
    const id = nextFrameId
    nextFrameId += 1
    frames.set(id, callback)
    return id
  })
  vi.stubGlobal('requestAnimationFrame', rafSpy)
  vi.stubGlobal('cancelAnimationFrame', (id: number) => {
    frames.delete(id)
  })
  contextSpy = vi
    .spyOn(HTMLCanvasElement.prototype, 'getContext')
    .mockReturnValue(context as unknown as CanvasRenderingContext2D)
  rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    width: 800,
    height: 600,
    x: 0,
    y: 0,
    top: 0,
    left: 0,
    right: 800,
    bottom: 600,
    toJSON: () => ({}),
  } as DOMRect)
})

afterEach(() => {
  window.matchMedia = originalMatchMedia
  contextSpy?.mockRestore()
  rectSpy?.mockRestore()
  contextSpy = null
  rectSpy = null
  rafSpy = null
  vi.unstubAllGlobals()
})

describe('WindFieldCanvas lifecycle', () => {
  it('draws at most every 24 fps and keeps requesting frames while visible', () => {
    renderField()
    expect(frames.size).toBe(1)

    act(() => runFrames(16))
    /* 16 ms < 41.7 ms: the frame is scheduled but nothing is drawn. */
    expect(context.stroke).not.toHaveBeenCalled()
    expect(frames.size).toBe(1)

    act(() => runFrames(50))
    expect(context.stroke).toHaveBeenCalled()
    expect(frames.size).toBe(1)
  })

  it('stops the animation loop when the tab is hidden and resumes on return', () => {
    renderField()
    expect(frames.size).toBe(1)

    visibility = 'hidden'
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(frames.size).toBe(0)

    visibility = 'visible'
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(frames.size).toBe(1)
  })

  it('never starts requestAnimationFrame under reduced motion', () => {
    window.matchMedia = vi.fn((query: string) => ({
      matches: query.includes('prefers-reduced-motion'),
      media: query,
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }))

    renderField()

    expect(rafSpy).not.toHaveBeenCalled()
    /* One static streamline frame is still drawn… */
    expect(context.clearRect).toHaveBeenCalled()
    expect(context.stroke).toHaveBeenCalled()
    /* …and nothing is left scheduled. */
    expect(frames.size).toBe(0)
  })

  it('spends nothing while the layer is off', () => {
    renderField({ visible: false })
    expect(rafSpy).not.toHaveBeenCalled()
    expect(context.stroke).not.toHaveBeenCalled()
  })

  it('clears while the camera moves and reseeds on moveend', () => {
    const { map } = renderField()
    act(() => runFrames(50))
    const drawn = context.stroke.mock.calls.length
    expect(frames.size).toBe(1)

    act(() => map.emit('movestart'))
    /* A cleared canvas is the cheapest correct frame while moving: nothing on
       screen can be a projection that is a frame behind the camera, and the
       whole field is not re-projected on every move event. */
    expect(frames.size).toBe(0)
    expect(context.clearRect.mock.calls.length).toBeGreaterThan(0)
    expect(context.stroke.mock.calls.length).toBe(drawn)

    act(() => map.emit('moveend'))
    expect(frames.size).toBe(1)
  })
})
