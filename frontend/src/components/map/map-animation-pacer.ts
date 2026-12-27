/**
 * Single coordinated WebGL animation pacer for MapLibre custom layers.
 *
 * Replaces independent self-looping `map.triggerRepaint()` calls inside
 * `WindGlLayer`, `CloudsGlLayer`, and `WeatherFxGlLayer` with one adaptive,
 * visibility-aware frame scheduler:
 * - Zero extra `triggerRepaint()` calls while `map.isMoving()` (MapLibre
 *   already repaints continuously during pan/zoom/pitch).
 * - Adaptive frame budget: 60 Hz while rolling EMA < 16.8 ms, smoothly stepping
 *   down to 30 Hz when EMA > 22 ms so weak/integrated GPUs stay responsive.
 * - 30 Hz cap in 3D pitched urban views (`pitch > 20 && zoom >= 13.5` or
 *   visible 3D buildings at `zoom >= 13.5`).
 * - 24 Hz cap when only slow-drifting `clouds` is animating.
 * - Zero rAF scheduling when idle (no active animated layers) or `document.hidden`.
 */

export interface PacerMapLike {
  triggerRepaint?: () => void
  isMoving?: () => boolean
  getZoom?: () => number
  getPitch?: () => number
}

export interface MapAnimationPacerState {
  animated: boolean
  windVisible: boolean
  cloudsVisible: boolean
  hasClouds: boolean
  weatherFxVisible: boolean
  hasAnimatedFx: boolean
  buildingsVisible: boolean
}

const EMA_ALPHA = 0.15
const STEP_DOWN_MS = 22
const STEP_UP_MS = 16.8
const INTERVAL_30HZ_MS = 1000 / 30
const INTERVAL_24HZ_MS = 1000 / 24

const DEFAULT_STATE: MapAnimationPacerState = {
  animated: false,
  windVisible: false,
  cloudsVisible: false,
  hasClouds: false,
  weatherFxVisible: false,
  hasAnimatedFx: false,
  buildingsVisible: false,
}

export class MapAnimationPacer {
  private map: PacerMapLike | null = null
  private state: MapAnimationPacerState = { ...DEFAULT_STATE }
  private rafId: number | null = null
  private lastTickMs = 0
  private lastRepaintMs = 0
  private emaMs = 16.67
  private throttled30 = false
  private visibilityListening = false

  private readonly handleVisibilityChange = (): void => {
    if (typeof document === 'undefined') return
    if (document.visibilityState === 'hidden') {
      this.cancelRaf()
      this.lastTickMs = 0
      return
    }
    this.lastTickMs = 0
    this.lastRepaintMs = 0
    if (this.needsAnimation()) {
      this.ensureScheduled()
      this.map?.triggerRepaint?.()
    }
  }

  private readonly tick = (now: number): void => {
    this.rafId = null
    const map = this.map
    if (!map || !this.needsAnimation() || this.isHidden()) {
      this.lastTickMs = 0
      return
    }

    if (this.lastTickMs > 0) {
      const dt = now - this.lastTickMs
      if (dt > 0 && dt < 250) {
        this.emaMs = this.emaMs + EMA_ALPHA * (dt - this.emaMs)
        if (!this.throttled30 && this.emaMs > STEP_DOWN_MS) {
          this.throttled30 = true
        } else if (this.throttled30 && this.emaMs < STEP_UP_MS) {
          this.throttled30 = false
        }
      }
    }
    this.lastTickMs = now

    this.rafId = requestAnimationFrame(this.tick)

    /* MapLibre already repaints every frame during active camera pan/zoom/pitch. */
    if (map.isMoving?.()) return

    const intervalMs = this.resolveTargetIntervalMs(map)
    if (intervalMs <= 0 || this.lastRepaintMs === 0 || now - this.lastRepaintMs >= intervalMs - 1) {
      this.lastRepaintMs = now
      map.triggerRepaint?.()
    }
  }

  start(map: PacerMapLike): void {
    this.stop()
    this.map = map
    this.lastTickMs = 0
    this.lastRepaintMs = 0
    this.emaMs = 16.67
    this.throttled30 = false
    if (!this.visibilityListening && typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibilityChange)
      this.visibilityListening = true
    }
    if (this.needsAnimation() && !this.isHidden()) {
      this.ensureScheduled()
    }
  }

  stop(): void {
    this.cancelRaf()
    if (this.visibilityListening && typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange)
      this.visibilityListening = false
    }
    this.map = null
    this.lastTickMs = 0
    this.lastRepaintMs = 0
  }

  updateState(next: MapAnimationPacerState): void {
    this.state = { ...next }
    if (!this.map) return
    if (this.needsAnimation() && !this.isHidden()) {
      this.ensureScheduled()
    } else {
      this.cancelRaf()
      this.lastTickMs = 0
    }
  }

  needsAnimation(): boolean {
    if (!this.state.animated) return false
    const cloudsActive = this.state.cloudsVisible && this.state.hasClouds
    const fxActive = this.state.weatherFxVisible && this.state.hasAnimatedFx
    return this.state.windVisible || cloudsActive || fxActive
  }

  getEmaMs(): number {
    return this.emaMs
  }

  getTargetHz(): number {
    if (!this.map || !this.needsAnimation()) return 0
    const interval = this.resolveTargetIntervalMs(this.map)
    if (interval <= 0) return 60
    return Math.round(1000 / interval)
  }

  isRunning(): boolean {
    return this.rafId !== null
  }

  private resolveTargetIntervalMs(map: PacerMapLike): number {
    const fastLayerActive =
      this.state.windVisible || (this.state.weatherFxVisible && this.state.hasAnimatedFx)

    /* Clouds drift slowly (~2 px/s): 24 Hz saves 60% GPU/battery with identical look. */
    if (!fastLayerActive && this.state.cloudsVisible && this.state.hasClouds) {
      return INTERVAL_24HZ_MS
    }

    const zoom = map.getZoom?.() ?? 5.1
    const pitch = map.getPitch?.() ?? 0
    const urban3D = zoom >= 13.5 && (pitch > 20 || this.state.buildingsVisible)
    if (urban3D || this.throttled30) {
      return INTERVAL_30HZ_MS
    }

    return 0
  }

  private isHidden(): boolean {
    return typeof document !== 'undefined' && document.visibilityState === 'hidden'
  }

  private ensureScheduled(): void {
    if (this.rafId !== null || typeof requestAnimationFrame !== 'function') return
    this.rafId = requestAnimationFrame(this.tick)
  }

  private cancelRaf(): void {
    if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this.rafId)
    }
    this.rafId = null
  }
}
