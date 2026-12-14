/**
 * The one hand-rolled spring (map-v3 §7): no dependency, no framework, and no
 * RAF loop once the value has settled.
 *
 * The simulation uses a fixed 1/120 s step so the motion does not change with
 * the display's refresh rate; the wall clock only decides how many steps run
 * per frame, with the delta capped at 32 ms so a backgrounded tab cannot jump
 * straight to the end.
 */

export interface SpringOptions {
  from: number
  to: number
  /** Units per ms; the sheet passes px/ms. */
  velocity?: number
  /** Default 500. */
  stiffness?: number
  /** Default 45: practically critical for mass 1. */
  damping?: number
  /** Default 1. */
  mass?: number
  onUpdate: (value: number) => void
  onSettled?: () => void
}

export interface SpringAnimation {
  cancel(): void
}

const STEP_SECONDS = 1 / 120
const MAX_DELTA_MS = 32
/** A snap that would run longer is forced to its destination. */
const MAX_DURATION_MS = 320
const REST_DISTANCE = 0.1
const REST_VELOCITY = 0.01

export function animateSpring({
  from,
  to,
  velocity = 0,
  stiffness = 500,
  damping = 45,
  mass = 1,
  onUpdate,
  onSettled,
}: SpringOptions): SpringAnimation {
  let value = from
  let speed = velocity
  let frame: number | null = null
  let cancelled = false
  let previous = typeof performance !== 'undefined' ? performance.now() : Date.now()
  let elapsed = 0

  const settle = () => {
    if (cancelled) return
    /* Write the destination exactly: a spring that stops at 0.03 px leaves a
       half-pixel seam on the sheet's top edge. */
    onUpdate(to)
    onSettled?.()
  }

  const step = (timestamp: number) => {
    frame = null
    if (cancelled) return

    const delta = Math.min(MAX_DELTA_MS, Math.max(0, timestamp - previous))
    previous = timestamp
    elapsed += delta

    if (elapsed >= MAX_DURATION_MS) {
      settle()
      return
    }

    const steps = Math.max(1, Math.round(delta / (STEP_SECONDS * 1000)))
    for (let index = 0; index < steps && !cancelled; index += 1) {
      const acceleration = (-stiffness * (value - to) - damping * speed) / mass
      speed += acceleration * STEP_SECONDS
      value += speed * STEP_SECONDS
    }

    if (Math.abs(value - to) < REST_DISTANCE && Math.abs(speed) < REST_VELOCITY) {
      settle()
      return
    }

    onUpdate(value)
    frame = requestAnimationFrame(step)
  }

  frame = requestAnimationFrame(step)

  return {
    cancel() {
      cancelled = true
      if (frame !== null) cancelAnimationFrame(frame)
      frame = null
    },
  }
}
