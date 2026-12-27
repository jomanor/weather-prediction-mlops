import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest'

import { animateSpring, projectMomentum, rubberband } from '@/lib/spring'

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

    for (let frame = 0; frame < 60 && settled === 0; frame += 1) flushFrame()

    expect(settled).toBe(1)
    expect(values.at(-1)).toBe(100)
    expect(frames).toHaveLength(0)
  })

  it('converts px/ms velocity to px/s so a reverse flick moves strongly on frame 1', () => {
    const values: number[] = []
    animateSpring({
      from: 100,
      to: 100,
      velocity: -1.5,
      onUpdate: (value) => values.push(value),
    })

    flushFrame(16.667)
    /* At -1.5 px/ms (-1500 px/s) for 16.7 ms with damping 42, velocity handoff
       moves ~15.5 px negative on frame 1 (vs ~0.015 px under a 1000x unit bug). */
    expect(values[0]).toBeLessThan(88)
  })

  it('keeps identical trajectories across 60 Hz, 120 Hz and 144 Hz refresh rates', () => {
    const runAt = (frameDeltaMs: number, stepCount: number): number => {
      clock = 0
      frames = []
      let latest = 0
      animateSpring({
        from: 0,
        to: 240,
        velocity: 0.8,
        onUpdate: (value) => {
          latest = value
        },
      })
      for (let i = 0; i < stepCount; i += 1) flushFrame(frameDeltaMs)
      return latest
    }

    /* Exact shared wall-clock time t = 1/12 s (83.333 ms): 5@60Hz, 10@120Hz, 12@144Hz. */
    const at60 = runAt(1000 / 60, 5)
    const at120 = runAt(1000 / 120, 10)
    const at144 = runAt(1000 / 144, 12)

    expect(Math.abs(at60 - at120)).toBeLessThan(0.25)
    expect(Math.abs(at60 - at144)).toBeLessThan(0.25)
  })

  it('forces the destination at the safety ceiling', () => {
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

    for (let frame = 0; frame < 42; frame += 1) flushFrame()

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

describe('projectMomentum', () => {
  it('preserves velocity sign and scales with flick speed', () => {
    expect(projectMomentum(0)).toBe(0)
    expect(projectMomentum(1)).toBeGreaterThan(150)
    expect(projectMomentum(-1)).toBeLessThan(-150)
    expect(projectMomentum(2)).toBeCloseTo(projectMomentum(1) * 2, 6)
    expect(projectMomentum(Number.NaN)).toBe(0)
  })
})

describe('rubberband', () => {
  it('resists progressively, preserves sign and stays strictly below dimension', () => {
    expect(rubberband(0, 150)).toBe(0)
    const small = rubberband(20, 150)
    const large = rubberband(500, 150)
    const huge = rubberband(5000, 150)
    expect(small).toBeGreaterThan(0)
    expect(large).toBeGreaterThan(small)
    expect(huge).toBeGreaterThan(large)
    expect(huge).toBeLessThan(150)
    expect(rubberband(-80, 150)).toBeCloseTo(-rubberband(80, 150), 6)
    expect(rubberband(50, 0)).toBe(0)
  })
})
