/**
 * Hand-rolled physics engine for direct-manipulation map surfaces: no runtime
 * dependency, no framework, and no RAF loop once the value has settled.
 *
 * Integration runs at a fixed 1/240 s step with a fractional time accumulator,
 * so 60 Hz, 90 Hz, 120 Hz and 144 Hz panels produce identical trajectories.
 * Callers supply `velocity` in `px/ms` (matching PointerEvent timestamps) and
 * the solver converts once to `px/s` so spring stiffness/damping stay in
 * consistent SI units.
 */

export interface SpringOptions {
  from: number
  to: number
  /** Initial velocity in units per millisecond (e.g. `px/ms` from pointer drag). */
  velocity?: number
  /** Default 460. */
  stiffness?: number
  /** Default 42: critically damped for mass 1 (zero overshoot on button snaps). */
  damping?: number
  /** Default 1. */
  mass?: number
  /** Safety ceiling in milliseconds before snapping cleanly to `to` (default 650). */
  maxDurationMs?: number
  onUpdate: (value: number) => void
  onSettled?: () => void
}

export interface SpringAnimation {
  cancel(): void
}

/** Shared sheet presets: critically damped for buttons, lightly under-damped for flicks. */
export const SPRING_PRESETS = {
  sheetSnap: { stiffness: 460, damping: 42 },
  sheetFlick: { stiffness: 460, damping: 36 },
} as const

const STEP_SECONDS = 1 / 240
const MAX_DELTA_MS = 32
const DEFAULT_MAX_DURATION_MS = 650
const REST_DISTANCE = 0.1
/** 10 px/s === 0.01 px/ms. */
const REST_VELOCITY = 10

/**
 * Apple WWDC exponential-decay momentum projection: given a release velocity
 * in `px/ms`, returns the projected travel offset in `px` before friction
 * stops the surface. Used to choose the target detent from where the gesture
 * is headed rather than only where the finger lifted.
 */
export function projectMomentum(velocityPxPerMs: number, decelerationRate = 0.996): number {
  if (!Number.isFinite(velocityPxPerMs) || decelerationRate <= 0 || decelerationRate >= 1) {
    return 0
  }
  return (velocityPxPerMs * decelerationRate) / (1 - decelerationRate)
}

/**
 * Asymptotic rubber-band resistance at a boundary: progressive damping that
 * never hits a dead brick wall and stays strictly below `dimension`.
 */
export function rubberband(overshoot: number, dimension: number, constant = 0.55): number {
  if (!Number.isFinite(overshoot) || !Number.isFinite(dimension) || dimension <= 0) return 0
  return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot))
}

export function animateSpring({
  from,
  to,
  velocity = 0,
  stiffness = SPRING_PRESETS.sheetSnap.stiffness,
  damping = SPRING_PRESETS.sheetSnap.damping,
  mass = 1,
  maxDurationMs = DEFAULT_MAX_DURATION_MS,
  onUpdate,
  onSettled,
}: SpringOptions): SpringAnimation {
  let value = from
  /* Convert px/ms -> px/s once so integration against STEP_SECONDS is exact. */
  let speed = velocity * 1000
  let accumulator = 0
  let frame: number | null = null
  let cancelled = false
  let previous = typeof performance !== 'undefined' ? performance.now() : Date.now()
  let elapsed = 0

  const settle = () => {
    if (cancelled) return
    /* Write the destination exactly: a spring stopping at 0.03 px leaves a
       sub-pixel seam along the sheet's edge. */
    onUpdate(to)
    onSettled?.()
  }

  const step = (timestamp: number) => {
    frame = null
    if (cancelled) return

    const delta = Math.min(MAX_DELTA_MS, Math.max(0, timestamp - previous))
    previous = timestamp
    elapsed += delta

    if (elapsed >= maxDurationMs) {
      settle()
      return
    }

    accumulator += delta / 1000
    while (accumulator + 1e-9 >= STEP_SECONDS && !cancelled) {
      const acceleration = (-stiffness * (value - to) - damping * speed) / mass
      speed += acceleration * STEP_SECONDS
      value += speed * STEP_SECONDS
      accumulator = Math.max(0, accumulator - STEP_SECONDS)
    }

    if (Math.abs(value - to) < REST_DISTANCE && Math.abs(speed) < REST_VELOCITY) {
      settle()
      return
    }

    /* Sub-step linear interpolation eliminates refresh-rate phase jitter. */
    onUpdate(value + speed * accumulator)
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
