import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { MapAnimationPacer, type MapAnimationPacerState } from '@/components/map/map-animation-pacer'

function setVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state })
}

const BASE_STATE: MapAnimationPacerState = {
  animated: true,
  windVisible: true,
  cloudsVisible: false,
  hasClouds: false,
  weatherFxVisible: false,
  hasAnimatedFx: false,
  buildingsVisible: false,
}

describe('MapAnimationPacer', () => {
  let nextId = 1
  const callbacks = new Map<number, FrameRequestCallback>()

  beforeEach(() => {
    nextId = 1
    callbacks.clear()
    setVisibility('visible')
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      const id = nextId++
      callbacks.set(id, cb)
      return id
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      callbacks.delete(id)
    })
  })

  afterEach(() => {
    setVisibility('visible')
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  function flushFrame(nowMs: number) {
    const entries = [...callbacks.entries()]
    callbacks.clear()
    for (const [, cb] of entries) cb(nowMs)
  }

  it('skips extra triggerRepaint while map.isMoving() and stops rAF when idle or hidden', () => {
    const triggerRepaint = vi.fn()
    let moving = false
    const map = {
      triggerRepaint,
      isMoving: () => moving,
      getZoom: () => 5.2,
      getPitch: () => 0,
    }

    const pacer = new MapAnimationPacer()
    pacer.start(map)
    expect(pacer.isRunning()).toBe(false)

    pacer.updateState(BASE_STATE)
    expect(pacer.isRunning()).toBe(true)

    flushFrame(100)
    expect(triggerRepaint).toHaveBeenCalledTimes(1)

    /* Active pan/zoom: ZERO extra triggerRepaint calls! */
    moving = true
    flushFrame(116.7)
    flushFrame(133.4)
    expect(triggerRepaint).toHaveBeenCalledTimes(1)

    /* Camera settles: repaints resume cleanly. */
    moving = false
    flushFrame(150)
    expect(triggerRepaint).toHaveBeenCalledTimes(2)

    /* Hidden tab cancels rAF completely; visibilitychange restores cleanly. */
    setVisibility('hidden')
    document.dispatchEvent(new Event('visibilitychange'))
    expect(pacer.isRunning()).toBe(false)

    triggerRepaint.mockClear()
    setVisibility('visible')
    document.dispatchEvent(new Event('visibilitychange'))
    expect(pacer.isRunning()).toBe(true)
    expect(triggerRepaint).toHaveBeenCalledTimes(1)

    /* Turning off all animated layers stops the rAF loop completely. */
    pacer.updateState({ ...BASE_STATE, windVisible: false })
    expect(pacer.isRunning()).toBe(false)

    pacer.stop()
  })

  it('adapts 60Hz -> 30Hz when EMA > 22ms, caps 3D urban to 30Hz, and caps clouds-only to 24Hz', () => {
    const triggerRepaint = vi.fn()
    let zoom = 5.2
    let pitch = 0
    const map = {
      triggerRepaint,
      isMoving: () => false,
      getZoom: () => zoom,
      getPitch: () => pitch,
    }

    const pacer = new MapAnimationPacer()
    pacer.start(map)
    pacer.updateState(BASE_STATE)
    expect(pacer.getTargetHz()).toBe(60)

    /* Feed slow 40 ms frames until rolling EMA crosses > 22 ms -> steps down to 30 Hz. */
    let t = 100
    for (let i = 0; i < 12; i += 1) {
      t += 40
      flushFrame(t)
    }
    expect(pacer.getEmaMs()).toBeGreaterThan(22)
    expect(pacer.getTargetHz()).toBe(30)

    /* Feed fast 16 ms frames until EMA recovers < 16.8 ms -> restores 60 Hz. */
    for (let i = 0; i < 25; i += 1) {
      t += 16
      flushFrame(t)
    }
    expect(pacer.getEmaMs()).toBeLessThan(16.8)
    expect(pacer.getTargetHz()).toBe(60)

    /* 3D pitched urban zoom caps to 30 Hz. */
    zoom = 15.0
    pitch = 48
    expect(pacer.getTargetHz()).toBe(30)

    /* Slow-drifting clouds-only caps to 24 Hz. */
    zoom = 6.0
    pitch = 0
    pacer.updateState({
      ...BASE_STATE,
      windVisible: false,
      cloudsVisible: true,
      hasClouds: true,
    })
    expect(pacer.getTargetHz()).toBe(24)

    /* Clear-sky weather-fx (hasAnimatedFx: false) schedules 0 animation frames! */
    pacer.updateState({
      ...BASE_STATE,
      windVisible: false,
      cloudsVisible: false,
      weatherFxVisible: true,
      hasAnimatedFx: false,
    })
    expect(pacer.needsAnimation()).toBe(false)
    expect(pacer.isRunning()).toBe(false)

    pacer.stop()
  })
})
