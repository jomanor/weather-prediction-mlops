import type maplibregl from 'maplibre-gl'
import { useEffect, useRef } from 'react'

import { cn } from '@/lib/cn'

import { MAP_WIND_DOMAIN } from './layer-catalog'
import { buildWindField, sampleWindInto, type WindStation } from './wind-field'

/**
 * UI-10: the wind as a continuous streamlet field, not one arrow per station.
 *
 * A separate transparent Canvas2D over MapLibre's canvas: MapLibre cannot draw
 * a particle field, and a raster overlay would quantise the interpolation back
 * into a grid. The canvas never takes pointer events, so pans, pins and the
 * zoom pair keep working underneath it.
 *
 * Geography is authoritative: every particle stores `lon/lat`, advects through
 * the interpolation, and is drawn at `map.project()`. That is the only way the
 * field survives bearing and pitch — a screen-space integrator with a single
 * `pxPerDeg` shears as soon as the map rotates, and model maths cannot express
 * a pitched horizon at all.
 *
 * Budget: 1 000 particles in typed arrays, no allocation inside the frame loop,
 * at most 24 fps, DPR capped at 1.5, paused while the tab is hidden, the layer
 * is off or the map is moving. Under reduced motion one static streamline frame
 * is drawn and `requestAnimationFrame` is never started.
 */

const PARTICLE_COUNT = 1000
const MAX_FPS = 24
const FRAME_MS = 1000 / MAX_FPS
/** Longest integration step, so a tab that wakes up cannot teleport a particle. */
const MAX_STEP_SECONDS = 0.08
const DPR_CAP = 1.5
/** Wind km/h -> degrees/s factor: makes a 10 km/h wind readable, not a blur. */
const ADVECTION_SCALE = 8
/** Floor for one on-screen step: below this the field reads as dust, not flow. */
const MIN_PIXEL_STEP = 3
/**
 * Ceiling for one on-screen step. Below it the step is geographic, so a slow
 * wind draws a short tick and a strong one a long stroke: speed stays visible,
 * and the cap only stops a fast wind from becoming a screen-wide slash.
 */
const MAX_PIXEL_STEP = 14
/** Particle lifetime, in seconds, before it is reseeded somewhere in the view. */
const MAX_AGE_SECONDS = 14
/** Reduced-motion streamlines: forward integration steps per particle. */
const STREAMLINE_STEPS = 18
/** Metres per degree; good enough for the geographic integration step. */
const KM_PER_DEG_LAT = 110.57
const KM_PER_DEG_LON = 111.32
/** Clear a disc aligned to the station icon offset (-18 px) when used as fallback. */
const STATION_CLEAR_RADIUS_PX = 20
const STATION_GLYPH_OFFSET_Y = -18
/** Above this pitch the far half of the viewport is compressed; stop drawing. */
const MAX_DRAW_PITCH = 60

/**
 * Speed ramp: width and alpha rise with speed, colour stays on the data ramp.
 * Chosen against CARTO Positron (light) and Dark Matter (dark); pure white
 * disappears on the light basemap, so neither palette uses it.
 */
const WIND_FALLBACK_LIGHT = ['#33445f', '#2b4f6c', '#174c6c', '#083f59'] as const
const WIND_FALLBACK_DARK = ['#8b9bb4', '#a4b6ca', '#bfd0df', '#dce8f2'] as const
/* Constant width: speed is encoded by colour only, never by a second visual
 * magnitude. Layer opacity (CSS) is the single alpha control, so the stroke is
 * drawn fully opaque and never multiplied twice. */
const STROKE_WIDTH = 1.25

export interface WindFieldCanvasProps {
  /** Live MapLibre instance; `null` until the map has been created. */
  map: maplibregl.Map | null
  stations: readonly WindStation[]
  visible: boolean
  opacity: number
  /** Flips with the theme so the palette is rebuilt after a repaint. */
  themeKey?: string
  className?: string
}

function prefersReducedMotion(): boolean {
  if (typeof document === 'undefined') return false
  const mode = document.documentElement.dataset.motion
  if (mode === 'subtle' || mode === 'off') return true
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  )
}

/**
 * Degrees per second for one wind vector, bounded so the field stays legible at
 * any zoom. `u` is east-positive, `v` north-positive, both km/h.
 */
function degreesPerStep(
  u: number,
  v: number,
  seconds: number,
  latDeg: number,
  out: Float32Array,
): void {
  const cosLat = Math.max(0.15, Math.cos((latDeg * Math.PI) / 180))
  out[0] = (u * seconds * ADVECTION_SCALE) / (KM_PER_DEG_LON * cosLat)
  out[1] = (v * seconds * ADVECTION_SCALE) / KM_PER_DEG_LAT
}

function readWindRamp(dark: boolean): readonly string[] {
  const fallback = dark ? WIND_FALLBACK_DARK : WIND_FALLBACK_LIGHT
  if (typeof document === 'undefined') return fallback
  const style = getComputedStyle(document.documentElement)
  const colors = fallback.map((value, index) => style.getPropertyValue(`--wind-${index + 1}`).trim() || value)
  return colors
}

/** Ramp index for a sampled speed, clamped to the four-step legend domain. */
function rampIndex(speed: number): number {
  const domain = MAP_WIND_DOMAIN
  const min = domain[0]
  const max = domain[domain.length - 1]
  if (!(max > min)) return 0
  const t = Math.max(0, Math.min(1, (speed - min) / (max - min)))
  return Math.min(3, Math.floor(t * 4))
}

export function WindFieldCanvas({
  map,
  stations,
  visible,
  opacity,
  themeKey = '',
  className,
}: WindFieldCanvasProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const visibleRef = useRef(visible)
  visibleRef.current = visible

  useEffect(() => {
    const canvas = canvasRef.current
    const host = hostRef.current
    if (!map || !canvas || !host || !visible) return

    const maybeContext = canvas.getContext('2d')
    if (!maybeContext) return
    const ctx = maybeContext

    const field = buildWindField(stations)
    if (field.cols === 0 || field.rows === 0) return
    const windStations = stations.filter(
      (station) =>
        Number.isFinite(station.lat) &&
        Number.isFinite(station.lon) &&
        Number.isFinite(station.speed) &&
        Number.isFinite(station.direction),
    )
    if (windStations.length === 0) return

    /* Typed arrays only: the frame loop must not allocate. */
    const x = new Float32Array(PARTICLE_COUNT)
    const y = new Float32Array(PARTICLE_COUNT)
    const lon = new Float32Array(PARTICLE_COUNT)
    const lat = new Float32Array(PARTICLE_COUNT)
    const age = new Float32Array(PARTICLE_COUNT)
    const sample = new Float32Array(2)
    const delta = new Float32Array(2)

    const windRamp = readWindRamp(
      typeof document !== 'undefined' && document.documentElement.classList.contains('dark'),
    )
    const width = { value: 0 }
    const height = { value: 0 }
    let reducedMotion = prefersReducedMotion()
    let hidden = document.visibilityState === 'hidden'
    let moving = false
    let disposed = false
    let frame = 0
    let lastDraw = 0

    /* Seed from the viewport in geography, then project back for the first dot. */
    const seed = (index: number) => {
      if (width.value === 0 || height.value === 0) return
      const px = Math.random() * width.value
      const py = Math.random() * height.value
      const point = map.unproject([px, py])
      lon[index] = point.lng
      lat[index] = Math.max(-85, Math.min(85, point.lat))
      x[index] = px
      y[index] = py
      age[index] = Math.random() * MAX_AGE_SECONDS
    }

    const resize = () => {
      const rect = host.getBoundingClientRect()
      const w = Math.max(0, rect.width || host.clientWidth)
      const h = Math.max(0, rect.height || host.clientHeight)
      const dpr = Math.min(
        typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
        DPR_CAP,
      )
      /* Assigning width/height already clears the bitmap; say so out loud
         because a stale field after a resize is the failure we are avoiding. */
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
      canvas.style.width = `${w}px`
      canvas.style.height = `${h}px`
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      width.value = w
      height.value = h
    }

    const clear = () => {
      ctx.clearRect(0, 0, width.value, height.value)
    }

    /** Restart the field: fresh geography for the current camera and size. */
    const reseed = () => {
      if (width.value === 0 || height.value === 0) return
      for (let index = 0; index < PARTICLE_COUNT; index += 1) seed(index)
    }

    const clearStationDiscs = () => {
      if (windStations.length === 0 || width.value === 0) return
      ctx.globalCompositeOperation = 'destination-out'
      ctx.globalAlpha = 1
      ctx.fillStyle = '#000'
      for (const station of windStations) {
        const point = map.project([station.lon, station.lat])
        if (
          point.x < -32 ||
          point.y < -32 ||
          point.x > width.value + 32 ||
          point.y > height.value + 32
        ) {
          continue
        }
        ctx.beginPath()
        ctx.arc(point.x, point.y + STATION_GLYPH_OFFSET_Y, STATION_CLEAR_RADIUS_PX, 0, Math.PI * 2)
        ctx.fill()
      }
      ctx.globalAlpha = 1
      ctx.globalCompositeOperation = 'source-over'
    }

    /** One static frame, used under reduced motion. */
    const drawStreamlines = () => {
      if (width.value === 0 || height.value === 0) return
      if (map.getPitch() > MAX_DRAW_PITCH) return
      clear()
      ctx.globalCompositeOperation = 'source-over'
      ctx.lineCap = 'round'

      for (let index = 0; index < PARTICLE_COUNT; index += 1) {
        let tLon = lon[index]
        let tLat = lat[index]
        let start = map.project([tLon, tLat])
        let cx = start.x
        let cy = start.y
        let step = rampIndex(0)
        ctx.beginPath()
        ctx.moveTo(cx, cy)
        for (let i = 0; i < STREAMLINE_STEPS; i += 1) {
          if (!sampleWindInto(field, tLat, tLon, sample)) break
          const speed = Math.hypot(sample[0], sample[1])
          if (speed === 0) break
          step = rampIndex(speed)
          degreesPerStep(sample[0], sample[1], 0.09, tLat, delta)
          tLon += delta[0]
          tLat += delta[1]
          const projected = map.project([tLon, tLat])
          if (
            projected.x < -16 ||
            projected.y < -16 ||
            projected.x > width.value + 16 ||
            projected.y > height.value + 16
          ) {
            break
          }
          ctx.lineTo(projected.x, projected.y)
        }
        ctx.strokeStyle = windRamp[step]
        ctx.lineWidth = STROKE_WIDTH
        ctx.globalAlpha = 1
        ctx.stroke()
      }
      ctx.globalAlpha = 1
      clearStationDiscs()
    }

    const stepParticles = (dtSeconds: number) => {
      if (width.value === 0 || height.value === 0) return
      if (map.getPitch() > MAX_DRAW_PITCH) {
        clear()
        return
      }
      /* Fade the previous frame to leave streamlet trails behind each particle. */
      ctx.globalCompositeOperation = 'destination-out'
      ctx.fillStyle = 'rgba(0,0,0,0.1)'
      ctx.fillRect(0, 0, width.value, height.value)
      ctx.globalCompositeOperation = 'source-over'
      ctx.lineCap = 'round'

      for (let index = 0; index < PARTICLE_COUNT; index += 1) {
        age[index] += dtSeconds
        if (
          age[index] > MAX_AGE_SECONDS ||
          !sampleWindInto(field, lat[index], lon[index], sample)
        ) {
          seed(index)
          continue
        }
        const speed = Math.hypot(sample[0], sample[1])
        if (speed === 0) {
          seed(index)
          continue
        }

        degreesPerStep(sample[0], sample[1], dtSeconds, lat[index], delta)
        /* One geographic step must stay a short segment on screen. At zoom 7 a
           0.05 deg step is tens of pixels: without this cap the trails became
           long slashes that read as rain, not wind. Shorten the step, never the
           direction. */
        const nextLon = lon[index] + delta[0]
        const nextLat = lat[index] + delta[1]
        let projected = map.project([nextLon, nextLat])
        const fromX = x[index]
        const fromY = y[index]
        const segment = Math.hypot(projected.x - fromX, projected.y - fromY)
        /* Keep the step inside a readable band. The geography decides the
           direction (so a rotated map stays correct); the band decides how far
           it travels on screen, which is what makes a 9 km/h wind look like
           flow at national zoom and not a 100 px slash at city zoom. Speed
           still shows inside the band: a calm wind sits at the floor, a strong
           one at the ceiling. */
        const bounded = Math.min(MAX_PIXEL_STEP, Math.max(MIN_PIXEL_STEP, segment))
        if (segment > 0 && bounded !== segment) {
          const fraction = bounded / segment
          lon[index] += delta[0] * fraction
          lat[index] += delta[1] * fraction
          projected = map.project([lon[index], lat[index]])
        } else {
          lon[index] = nextLon
          lat[index] = nextLat
        }
        /* A jump means the particle left the viewport or the camera changed
           under it: reseed instead of drawing a line across the map. */
        const jumped =
          Math.hypot(projected.x - fromX, projected.y - fromY) > MAX_PIXEL_STEP * 4
        if (
          jumped ||
          projected.x < -24 ||
          projected.y < -24 ||
          projected.x > width.value + 24 ||
          projected.y > height.value + 24
        ) {
          seed(index)
          continue
        }

        x[index] = projected.x
        y[index] = projected.y
        const step = rampIndex(speed)
        ctx.strokeStyle = windRamp[step]
        ctx.lineWidth = STROKE_WIDTH
        ctx.globalAlpha = 1
        ctx.beginPath()
        ctx.moveTo(fromX, fromY)
        ctx.lineTo(projected.x, projected.y)
        ctx.stroke()
      }

      ctx.globalAlpha = 1
      clearStationDiscs()
    }

    const shouldAnimate = () => !disposed && visibleRef.current && !hidden && !moving && !reducedMotion

    const stop = () => {
      if (frame) cancelAnimationFrame(frame)
      frame = 0
    }

    const tick = (time: number) => {
      frame = 0
      if (!shouldAnimate()) return
      /* <= 24 fps: rAF may fire at 60 or 120 Hz; draw on the slower cadence. */
      if (time - lastDraw >= FRAME_MS) {
        const dtSeconds = lastDraw
          ? Math.min(MAX_STEP_SECONDS, (time - lastDraw) / 1000)
          : FRAME_MS / 1000
        lastDraw = time
        stepParticles(dtSeconds)
      }
      frame = requestAnimationFrame(tick)
    }

    const start = () => {
      stop()
      if (!shouldAnimate()) return
      lastDraw = 0
      frame = requestAnimationFrame(tick)
    }

    /**
     * While the camera moves the field is cleared, not redrawn: projecting the
     * whole field on every `move` event was the expensive path, and a cleared
     * canvas cannot show a projection that is one frame stale.
     */
    const onMoveStart = () => {
      moving = true
      stop()
      clear()
    }
    /* Following the camera means re-projecting the whole field; doing that per
       `move` event was the cost that made panning stutter. One static frame per
       animation frame keeps the field attached without the pile-up. */
    let moveFrame = 0
    let lastMoveDraw = 0
    const onMove = () => {
      if (moveFrame) return
      moveFrame = requestAnimationFrame((time) => {
        moveFrame = 0
        if (disposed || !moving) return
        /* Same 24 fps budget as the advecting loop: a static frame is still
           1 000 x 18 samples + projections, and the camera gesture is the
           moment the main thread is busiest. */
        if (time - lastMoveDraw < FRAME_MS) {
          moveFrame = requestAnimationFrame((next) => {
            moveFrame = 0
            if (disposed || !moving) return
            lastMoveDraw = next
            drawStreamlines()
          })
          return
        }
        lastMoveDraw = time
        drawStreamlines()
      })
    }
    const onMoveEnd = () => {
      moving = false
      resize()
      reseed()
      if (reducedMotion) drawStreamlines()
      else start()
    }
    const onResize = () => {
      if (moving) return
      resize()
      reseed()
      if (reducedMotion) drawStreamlines()
      else start()
    }
    const onVisibility = () => {
      hidden = document.visibilityState === 'hidden'
      if (hidden) {
        stop()
        clear()
      } else {
        resize()
        reseed()
        if (reducedMotion) drawStreamlines()
        else start()
      }
    }
    const onMotion = () => {
      const next = prefersReducedMotion()
      if (next === reducedMotion) return
      reducedMotion = next
      stop()
      clear()
      reseed()
      if (reducedMotion) drawStreamlines()
      else start()
    }

    const motionQuery =
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null

    resize()
    reseed()
    if (reducedMotion) drawStreamlines()
    else start()

    /* The in-app intensity lives on `<html data-motion>`; a MediaQueryListener
       only sees the OS setting, so without this the RAF survives switching to
       "Sutil" or "Ninguna" until something remounts the layer. */
    const motionObserver =
      typeof MutationObserver === 'function'
        ? new MutationObserver(() => onMotion())
        : null
    motionObserver?.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-motion'],
    })

    map.on('movestart', onMoveStart)
    map.on('move', onMove)
    map.on('moveend', onMoveEnd)
    map.on('resize', onResize)
    document.addEventListener('visibilitychange', onVisibility)
    motionQuery?.addEventListener?.('change', onMotion)
    window.addEventListener('resize', onResize)

    return () => {
      disposed = true
      stop()
      /* Leaving the last frame on a detached canvas is a leak: the next
         instance starts from a clean bitmap. */
      clear()
      motionObserver?.disconnect()
      map.off('movestart', onMoveStart)
      map.off('move', onMove)
      if (moveFrame) cancelAnimationFrame(moveFrame)
      map.off('moveend', onMoveEnd)
      map.off('resize', onResize)
      document.removeEventListener('visibilitychange', onVisibility)
      motionQuery?.removeEventListener?.('change', onMotion)
      window.removeEventListener('resize', onResize)
    }
  }, [map, stations, themeKey, visible])

  /* Opacity is a CSS property: it never restarts the particle engine. */
  useEffect(() => {
    const canvas = canvasRef.current
    if (canvas) canvas.style.opacity = visible ? String(opacity) : '0'
  }, [visible, opacity])

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      data-wind-field=""
      className={cn('pointer-events-none absolute inset-0 overflow-hidden', className)}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
    </div>
  )
}
