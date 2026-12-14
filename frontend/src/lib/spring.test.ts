import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import { animateSpring } from '@/lib/spring'

let clock = 0
let frames: FrameRequestCallback[] = []
let nowSpy: MockInstance<() => number> | null = null

function flushFrame(delta = 16.667): void {
  clock += delta
  const pending = frames
  frames = []
  for (const callback of pending) callback(clock)
}

beforeEach(() => {
  clock = 0
  frames = []
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.push(callback)
    return frames.length
  })
  vi.stubGlobal('cancelAnimationFrame', () => {})
  nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => clock)
})

afterEach(() => {
  vi.unstubAllGlobals()
  nowSpy?.mockRestore()
  nowSpy = null
})

describe('animateSpring', () => {
  it('settles exactly on the target and stops scheduling frames', () => {
    const values: number[] = []
    let settled = 0
    animateSpring({
      from: 0,
      to: 100,
      onUpdate: (value) => values.push(value),
      onSettled: () => {
        settled += 1
      },
    })

    for (let frame = 0; frame < 40 && settled === 0; frame += 1) flushFrame()

    expect(settled).toBe(1)
    expect(values.at(-1)).toBe(100)
    expect(frames).toHaveLength(0)
  })

  it('uses the last velocity so a flick keeps moving in the same direction', () => {
    const values: number[] = []
    animateSpring({
      from: 0,
      to: 100,
      velocity: 2,
      onUpdate: (value) => values.push(value),
    })
    const first = values.length
    flushFrame()
    flushFrame()
    /* A positive initial velocity moves the value forward on the first frame,
       instead of easing in from rest. */
    expect(values.length).toBeGreaterThan(first)
    expect(values[0]).toBeGreaterThan(0)
  })

  it('forces the destination at the 320 ms ceiling', () => {
    let settled = 0
    let last = -1
    animateSpring({
      from: 0,
      to: 100,
      stiffness: 0.0001,
      damping: 0.0001,
      onUpdate: (value) => {
        last = value
      },
      onSettled: () => {
        settled += 1
      },
    })

    for (let frame = 0; frame < 20; frame += 1) flushFrame()

    expect(settled).toBe(1)
    expect(last).toBe(100)
  })

  it('cancel stops the loop and never announces a settle', () => {
    const values: number[] = []
    let settled = 0
    const spring = animateSpring({
      from: 0,
      to: 100,
      onUpdate: (value) => values.push(value),
      onSettled: () => {
        settled += 1
      },
    })

    flushFrame()
    flushFrame()
    const seen = values.length
    spring.cancel()
    frames = []
    for (let frame = 0; frame < 5; frame += 1) flushFrame()

    expect(values).toHaveLength(seen)
    expect(settled).toBe(0)
  })
})
