import type maplibregl from 'maplibre-gl'
import { useEffect, useRef } from 'react'

import { readCssVar } from '@/lib/chart-theme'
import { cn } from '@/lib/cn'
import { rampStep } from '@/lib/ramps'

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
 * Budget: 1 000 particles in typed arrays, no allocation inside the frame
 * loop, at most 24 fps, DPR capped at 1.5, and paused while the tab is hidden,
 * the layer is off, the map is moving or reduced motion is on. Under reduced
 * motion one static streamline frame is drawn and `requestAnimationFrame` is
 * never started.
 */

const PARTICLE_COUNT = 1000
const MAX_FPS = 24
const FRAME_MS = 1000 / MAX_FPS
/** Longest integration step, so a tab that wakes up cannot teleport a particle. */
const MAX_STEP_SECONDS = 0.08
const DPR_CAP = 1.5
/** Wind km/h -> degrees/s factor: makes a 10 km/h wind readable, not a blur. */
const ADVECTION_SCALE = 8
/** A streamlet may not jump more than this per frame, whatever the zoom. */
const MAX_PIXEL_STEP = 4
/** Particle lifetime, in seconds, before it is reseeded somewhere in the view. */
const MAX_AGE_SECONDS = 14
/** Reduced-motion streamlines: forward integration steps per particle. */
const STREAMLINE_STEPS = 18
/** Metres per degree; good enough for screen-space advection at map zooms. */
const KM_PER_DEG_LAT = 110.57
const KM_PER_DEG_LON = 111.32
/** Clear a disc under each station so the glyphs stay above the field. */
const STATION_CLEAR_RADIUS_PX = 11

const WIND_FALLBACK = ['#aeb8c8', '#8593a8', '#5b6b85', '#33445f'] as const

export interface WindFieldCanvasProps {
  /** Live MapLibre instance; `null` until the map has been created. */
  map: maplibregl.Map | null
  stations: readonly WindStation[]
  visible: boolean
  opacity: number
  /** Flips with the theme so the token colours are re-read after a repaint. */
  themeKey?: string
  className?: string
}

interface View {
  width: number
  height: number
  worldSize: number
  centerX: number
  centerY: number
  pxPerDeg: number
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

/** Pixel step for one wind vector, bounded so the field stays legible at any zoom. */
function pixelStep(
  u: number,
  v: number,
  seconds: number,
  latDeg: number,
  pxPerDeg: number,
  out: Float32Array,
): void {
  const cosLat = Math.max(0.15, Math.cos((latDeg * Math.PI) / 180))
  const dx = ((u * seconds * ADVECTION_SCALE) / (KM_PER_DEG_LON * cosLat)) * pxPerDeg
  const dy = -((v * seconds * ADVECTION_SCALE) / KM_PER_DEG_LAT) * (pxPerDeg / cosLat)
  const magnitude = Math.hypot(dx, dy)
  const scale = magnitude > MAX_PIXEL_STEP ? MAX_PIXEL_STEP / magnitude : 1
  out[0] = dx * scale
  out[1] = dy * scale
}

/** World-pixel y for a latitude (Web Mercator, the projection MapLibre uses). */
function mercatorY(lat: number, worldSize: number): number {
  const clamped = Math.max(-85, Math.min(85, lat))
  const sin = Math.sin((clamped * Math.PI) / 180)
  return (0.5 - Math.log((1 + sin) / (1 - sin)) / (4 * Math.PI)) * worldSize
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

    /* Typed arrays only: the frame loop must not allocate. */
    const x = new Float32Array(PARTICLE_COUNT)
    const y = new Float32Array(PARTICLE_COUNT)
    const lon = new Float32Array(PARTICLE_COUNT)
    const lat = new Float32Array(PARTICLE_COUNT)
    const age = new Float32Array(PARTICLE_COUNT)
    const sample = new Float32Array(2)
    const stepPx = new Float32Array(2)

    const view: View = { width: 0, height: 0, worldSize: 0, centerX: 0, centerY: 0, pxPerDeg: 0 }
    const colors = WIND_FALLBACK.map((fallback, index) =>
      readCssVar(`--wind-${index + 1}`, fallback),
    )

    let reducedMotion = prefersReducedMotion()
    let hidden = document.visibilityState === 'hidden'
    let moving = false
    let disposed = false
    let frame = 0
    let lastDraw = 0

    /* Seed in screen space, then invert to geography once the view is known. */
    const seed = (index: number) => {
      const px = Math.random() * view.width
      const py = Math.random() * view.height
      x[index] = px
      y[index] = py
      const worldLon = ((px - view.width / 2 + view.centerX) / view.worldSize) * 360 - 180
      lon[index] = (((worldLon % 360) + 540) % 360) - 180
      const worldY = py - view.height / 2 + view.centerY
      const n = Math.PI - (2 * Math.PI * worldY) / view.worldSize
      lat[index] = Math.max(-85, Math.min(85, (Math.atan(Math.sinh(n)) * 180) / Math.PI))
      age[index] = Math.random() * MAX_AGE_SECONDS
    }

    /* Reproject every particle from its geography: on move, resize and reset. */
    const reproject = () => {
      for (let index = 0; index < PARTICLE_COUNT; index += 1) {
        x[index] = ((lon[index] + 180) / 360) * view.worldSize - view.centerX + view.width / 2
        y[index] = mercatorY(lat[index], view.worldSize) - view.centerY + view.height / 2
      }
    }

    const syncView = () => {
      const rect = host.getBoundingClientRect()
      const width = Math.max(0, rect.width || host.clientWidth)
      const height = Math.max(0, rect.height || host.clientHeight)
      const dpr = Math.min(
        typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
        DPR_CAP,
      )
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      canvas.style.width = `${width}px`
      canvas.style.height = `${height}px`
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

      const center = map.getCenter()
      const zoom = map.getZoom()
      const worldSize = 512 * 2 ** zoom
      view.width = width
      view.height = height
      view.worldSize = worldSize
      view.pxPerDeg = worldSize / 360
      view.centerX = ((center.lng + 180) / 360) * worldSize
      view.centerY = mercatorY(center.lat, worldSize)
    }

    const startField = () => {
      if (view.worldSize <= 0) return
      for (let index = 0; index < PARTICLE_COUNT; index += 1) seed(index)
      reproject()
    }

    const clearStationDiscs = () => {
      if (!windStations.length || view.width === 0) return
      ctx.globalCompositeOperation = 'destination-out'
      ctx.globalAlpha = 1
      ctx.fillStyle = '#000'
      for (const station of windStations) {
        const sx =
          ((station.lon + 180) / 360) * view.worldSize - view.centerX + view.width / 2
        const sy = mercatorY(station.lat, view.worldSize) - view.centerY + view.height / 2
        if (sx < -32 || sy < -32 || sx > view.width + 32 || sy > view.height + 32) continue
        ctx.beginPath()
        ctx.arc(sx, sy, STATION_CLEAR_RADIUS_PX, 0, Math.PI * 2)
        ctx.fill()
      }
      ctx.globalAlpha = 1
      ctx.globalCompositeOperation = 'source-over'
    }

    /** One static frame, used while moving and under reduced motion. */
    const drawStreamlines = () => {
      if (view.width === 0 || view.height === 0) return
      ctx.clearRect(0, 0, view.width, view.height)
      ctx.globalCompositeOperation = 'source-over'
      ctx.lineWidth = 1
      ctx.lineCap = 'round'

      for (let index = 0; index < PARTICLE_COUNT; index += 1) {
        let cx = x[index]
        let cy = y[index]
        let tLon = lon[index]
        let tLat = lat[index]
        let colour = colors[0]
        ctx.beginPath()
        ctx.moveTo(cx, cy)
        for (let step = 0; step < STREAMLINE_STEPS; step += 1) {
          if (!sampleWindInto(field, tLat, tLon, sample)) break
          const speed = Math.hypot(sample[0], sample[1])
          if (speed === 0) break
          colour = colors[rampStep('wind', speed, MAP_WIND_DOMAIN)]
          pixelStep(sample[0], sample[1], 0.09, tLat, view.pxPerDeg, stepPx)
          cx += stepPx[0]
          cy += stepPx[1]
          if (cx < -16 || cy < -16 || cx > view.width + 16 || cy > view.height + 16) break
          ctx.lineTo(cx, cy)
          const cosLat = Math.max(0.15, Math.cos((tLat * Math.PI) / 180))
          tLon += stepPx[0] / view.pxPerDeg
          tLat -= (stepPx[1] * cosLat) / view.pxPerDeg
        }
        ctx.strokeStyle = colour
        ctx.globalAlpha = 0.75
        ctx.stroke()
      }
      ctx.globalAlpha = 1
      clearStationDiscs()
    }

    const stepParticles = (dtSeconds: number) => {
      if (view.width === 0 || view.height === 0) return
      /* Fade the previous frame to leave streamlet trails behind each particle. */
      ctx.globalCompositeOperation = 'destination-out'
      ctx.fillStyle = 'rgba(0,0,0,0.055)'
      ctx.fillRect(0, 0, view.width, view.height)
      ctx.globalCompositeOperation = 'source-over'
      ctx.lineWidth = 1.2
      ctx.lineCap = 'round'
      ctx.globalAlpha = 0.85

      for (let index = 0; index < PARTICLE_COUNT; index += 1) {
        age[index] += dtSeconds
        if (
          age[index] > MAX_AGE_SECONDS ||
          x[index] < -24 ||
          y[index] < -24 ||
          x[index] > view.width + 24 ||
          y[index] > view.height + 24 ||
          !sampleWindInto(field, lat[index], lon[index], sample)
        ) {
          seed(index)
          continue
        }

        const speed = Math.hypot(sample[0], sample[1])
        const px = x[index]
        const py = y[index]
        const cosLat = Math.max(0.15, Math.cos((lat[index] * Math.PI) / 180))
        pixelStep(sample[0], sample[1], dtSeconds, lat[index], view.pxPerDeg, stepPx)
        x[index] = px + stepPx[0]
        y[index] = py + stepPx[1]
        lon[index] += stepPx[0] / view.pxPerDeg
        lat[index] -= (stepPx[1] * cosLat) / view.pxPerDeg

        ctx.strokeStyle = colors[rampStep('wind', speed, MAP_WIND_DOMAIN)]
        ctx.beginPath()
        ctx.moveTo(px, py)
        ctx.lineTo(x[index], y[index])
        ctx.stroke()
      }

      ctx.globalAlpha = 1
      clearStationDiscs()
    }

    const shouldAnimate = () =>
      !disposed && visibleRef.current && !hidden && !moving && !reducedMotion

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

    const onMove = () => {
      moving = true
      stop()
      syncView()
      reproject()
      drawStreamlines()
    }
    const onMoveEnd = () => {
      moving = false
      syncView()
      reproject()
      if (!reducedMotion) start()
    }
    const onResize = () => {
      syncView()
      reproject()
      if (reducedMotion || moving) drawStreamlines()
    }
    const onVisibility = () => {
      hidden = document.visibilityState === 'hidden'
      if (hidden) stop()
      else if (reducedMotion) drawStreamlines()
      else start()
    }
    const onMotion = () => {
      const next = prefersReducedMotion()
      if (next === reducedMotion) return
      reducedMotion = next
      stop()
      startField()
      if (reducedMotion) drawStreamlines()
      else start()
    }

    const motionQuery =
      typeof window !== 'undefined' && typeof window.matchMedia === 'function'
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null

    syncView()
    startField()
    if (reducedMotion) drawStreamlines()
    else start()

    map.on('move', onMove)
    map.on('moveend', onMoveEnd)
    map.on('resize', onResize)
    document.addEventListener('visibilitychange', onVisibility)
    motionQuery?.addEventListener?.('change', onMotion)
    window.addEventListener('resize', onResize)

    return () => {
      disposed = true
      stop()
      map.off('move', onMove)
      map.off('moveend', onMoveEnd)
      map.off('resize', onResize)
      document.removeEventListener('visibilitychange', onVisibility)
      motionQuery?.removeEventListener?.('change', onMotion)
      window.removeEventListener('resize', onResize)
    }
  }, [map, stations, themeKey, visible])

  /* Opacity is a CSS property: it never restarts the particle engine. Enabling
     the layer starts the RAF through the `visible` check in the frame loop;
     disabling it fades the last frame instead of leaving a frozen field. */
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
