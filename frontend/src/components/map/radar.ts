import { useCallback, useEffect, useRef, useState } from 'react'

import { usePrefersReducedMotion } from '@/hooks/usePrefersReducedMotion'

/**
 * RainViewer public radar (keyless).
 *
 * The index exposes a `past` loop and an optional `nowcast`. Frames are merged
 * into one ordered timeline; playback never autoplays, honours both OS
 * `prefers-reduced-motion` and the in-app `effectiveMotion` setting, and never
 * caches transient network failures permanently.
 */

export const RAINVIEWER_INDEX = 'https://api.rainviewer.com/public/weather-maps.json'

export type RadarSpeed = 0.5 | 1 | 2
export const RADAR_SPEEDS: readonly RadarSpeed[] = [0.5, 1, 2]
const BASE_INTERVAL_MS = 700

export interface RadarFrame {
  /** Frame time, epoch seconds. */
  time: number
  path: string
  kind: 'past' | 'nowcast'
}

export type RadarStatus = 'idle' | 'loading' | 'ready' | 'unavailable'

interface RainViewerIndex {
  host?: string
  radar?: {
    past?: Array<{ time?: number; path?: string }>
    nowcast?: Array<{ time?: number; path?: string }>
  }
}

/** Pure: merge `past` + `nowcast` into one chronological frame list. */
export function buildRadarFrames(index: unknown): RadarFrame[] {
  const parsed = (index ?? {}) as RainViewerIndex
  const frames: RadarFrame[] = []
  for (const [kind, list] of [
    ['past', parsed.radar?.past ?? []],
    ['nowcast', parsed.radar?.nowcast ?? []],
  ] as const) {
    for (const frame of list) {
      if (typeof frame.time === 'number' && Number.isFinite(frame.time) && frame.path) {
        frames.push({ time: frame.time, path: frame.path, kind })
      }
    }
  }
  return frames.sort((a, b) => a.time - b.time)
}

/** Tile template for a frame (`2` = universal blue, `1_1` = smooth, no snow). */
export function radarTileUrl(host: string, frame: RadarFrame): string {
  return `${host}${frame.path}/256/{z}/{x}/{y}/2/1_1.png`
}

let indexPromise: Promise<RadarIndex | null> | null = null

/** Clear cached index (used by tests and explicit recovery). */
export function resetRadarIndexCache(): void {
  indexPromise = null
}

/**
 * Fetches (and caches for the session on success) the keyless RainViewer index.
 * Transient failures clear `indexPromise` so the next enable recovers cleanly.
 */
export function loadRadarIndex(): Promise<RadarIndex | null> {
  if (indexPromise) return indexPromise
  const pending = (async (): Promise<RadarIndex | null> => {
    try {
      const response = await fetch(RAINVIEWER_INDEX, { signal: AbortSignal.timeout(8000) })
      if (!response.ok) return null
      const payload: unknown = await response.json()
      const host = (payload as RainViewerIndex)?.host
      const frames = buildRadarFrames(payload)
      if (!host || frames.length === 0) return null
      return { host, frames }
    } catch {
      return null
    }
  })().then((result) => {
    if (result === null && indexPromise === pending) indexPromise = null
    return result
  })
  indexPromise = pending
  return pending
}

export interface RadarIndex {
  host: string
  frames: RadarFrame[]
}

export interface RadarPlayback {
  status: RadarStatus
  frames: RadarFrame[]
  host: string | null
  index: number
  current: RadarFrame | null
  /** Next chronological frame, pre-warmed at opacity 0 for zero-flicker crossfade. */
  next: RadarFrame | null
  playing: boolean
  speed: RadarSpeed
  /** True when OS or in-app settings ask for reduced motion; playback is disabled. */
  reducedMotion: boolean
  setIndex: (index: number) => void
  togglePlay: () => void
  cycleSpeed: () => void
}

/** Frame timeline + manual playback for the radar raster layer. */
export function useRadar(
  enabled: boolean,
  loadIndex: () => Promise<RadarIndex | null> = loadRadarIndex,
  effectiveMotion: 'full' | 'subtle' | 'off' = 'full',
): RadarPlayback {
  const [status, setStatus] = useState<RadarStatus>('idle')
  const [host, setHost] = useState<string | null>(null)
  const [frames, setFrames] = useState<RadarFrame[]>([])
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<RadarSpeed>(1)
  const osReducedMotion = usePrefersReducedMotion()
  const reducedMotion = osReducedMotion || effectiveMotion !== 'full'

  /* The loader is kept in a ref so a caller passing an inline function cannot
     restart the fetch on every render. */
  const loadIndexRef = useRef(loadIndex)
  useEffect(() => {
    loadIndexRef.current = loadIndex
  }, [loadIndex])

  const startedRef = useRef(false)
  const mountedRef = useRef(true)
  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    if (!enabled) {
      /* Allow retrying on next enable if the prior attempt failed. */
      if (status === 'unavailable') startedRef.current = false
      return
    }
    if (startedRef.current) return
    startedRef.current = true
    setStatus('loading')
    void loadIndexRef.current().then((loaded) => {
      if (!mountedRef.current) return
      if (!loaded) {
        setStatus('unavailable')
        return
      }
      setHost(loaded.host)
      setFrames(loaded.frames)
      /* Open on the most recent observed frame, not the nowcast. */
      const lastPast = loaded.frames.reduce((last, frame, i) => (frame.kind === 'past' ? i : last), 0)
      setIndex(lastPast)
      setStatus('ready')
    })
  }, [enabled, status])

  useEffect(() => {
    if (!enabled) setPlaying(false)
  }, [enabled])

  useEffect(() => {
    if (reducedMotion) setPlaying(false)
  }, [reducedMotion])

  /* Reduced motion blocks the loop entirely — not just autoplay — so a manual
     Play cannot start frame stepping. The scrubber stays usable. */
  useEffect(() => {
    if (reducedMotion || !playing || frames.length < 2) return
    const intervalMs = Math.round(BASE_INTERVAL_MS / speed)
    const timer = window.setInterval(() => {
      setIndex((current) => (current + 1) % frames.length)
    }, intervalMs)
    return () => window.clearInterval(timer)
  }, [reducedMotion, playing, frames.length, speed])

  const togglePlay = useCallback(() => {
    if (reducedMotion) return
    setPlaying((value) => !value)
  }, [reducedMotion])

  const cycleSpeed = useCallback(() => {
    setSpeed((current) => {
      const pos = RADAR_SPEEDS.indexOf(current)
      return RADAR_SPEEDS[(pos + 1) % RADAR_SPEEDS.length]
    })
  }, [])

  const current = frames[index] ?? null
  const next = frames.length > 1 ? frames[(index + 1) % frames.length] ?? null : null

  return {
    status,
    frames,
    host,
    index,
    current,
    next,
    playing,
    speed,
    reducedMotion,
    setIndex,
    togglePlay,
    cycleSpeed,
  }
}
