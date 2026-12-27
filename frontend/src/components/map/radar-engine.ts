import type maplibregl from 'maplibre-gl'

import type { LayerPref, MapLayerSpec } from './layer-catalog'
import { opacityExpression, overlayLayerId, overlaySourceId } from './layer-engine'
import { radarTileUrl, type RadarFrame } from './radar'

/**
 * Flicker-free multi-source crossfading radar controller for MapLibre.
 *
 * Calling `RasterTileSource.setTiles()` evicts the GPU tile cache on every
 * frame, causing a visible blank flash every 700 ms during playback. Instead,
 * this controller maintains a bounded LRU pool of per-frame source/layer pairs,
 * pre-warms `index + 1` at opacity `0`, and switches frames purely via GPU
 * `raster-opacity` + `raster-opacity-transition` (180 ms ease-out).
 */

export const MAX_CACHED_RADAR_FRAMES = 8
export const RADAR_CROSSFADE_MS = 180

export function radarFrameSourceId(time: number): string {
  return `${overlaySourceId('radar')}-${time}`
}

export function radarFrameLayerId(time: number): string {
  return `${overlayLayerId('radar')}-${time}`
}

export interface RadarSyncParams {
  spec: MapLayerSpec
  pref: LayerPref
  host: string | null
  current: RadarFrame | null
  next: RadarFrame | null
  beforeId: string | undefined
  animated: boolean
}

export class RadarCrossfadeEngine {
  /** Frame timestamps ordered oldest -> most-recently-used. */
  private pool: number[] = []

  /** Call after a basemap `setStyle()` wipes custom sources and layers. */
  reset(): void {
    this.pool = []
  }

  get cachedTimes(): readonly number[] {
    return this.pool
  }

  private touch(time: number): void {
    const idx = this.pool.indexOf(time)
    if (idx >= 0) this.pool.splice(idx, 1)
    this.pool.push(time)
  }

  private ensureFrame(
    map: maplibregl.Map,
    spec: MapLayerSpec,
    host: string,
    frame: RadarFrame,
    beforeId: string | undefined,
    crossfadeMs: number,
  ): void {
    const sourceId = radarFrameSourceId(frame.time)
    const layerId = radarFrameLayerId(frame.time)

    if (!map.getSource(sourceId)) {
      map.addSource(sourceId, {
        type: 'raster',
        tiles: [radarTileUrl(host, frame)],
        tileSize: spec.source.tileSize ?? 256,
        maxzoom: spec.source.maxzoom,
        attribution: spec.source.attribution,
      })
    }

    if (!map.getLayer(layerId)) {
      map.addLayer(
        {
          id: layerId,
          type: 'raster',
          source: sourceId,
          minzoom: spec.minzoom,
          maxzoom: spec.maxzoom,
          layout: { visibility: 'visible' },
          paint: {
            'raster-opacity': 0,
            'raster-opacity-transition': { duration: crossfadeMs, delay: 0 },
          },
        },
        beforeId,
      )
    }

    this.touch(frame.time)
  }

  private evictOverflow(map: maplibregl.Map, keep: Set<number>): void {
    while (this.pool.length > MAX_CACHED_RADAR_FRAMES) {
      const victimIndex = this.pool.findIndex((time) => !keep.has(time))
      if (victimIndex < 0) break
      const [victim] = this.pool.splice(victimIndex, 1)
      const layerId = radarFrameLayerId(victim)
      const sourceId = radarFrameSourceId(victim)
      if (map.getLayer(layerId) && typeof map.removeLayer === 'function') {
        map.removeLayer(layerId)
      }
      if (map.getSource(sourceId) && typeof map.removeSource === 'function') {
        map.removeSource(sourceId)
      }
    }
  }

  /**
   * Synchronise pooled radar layers with the active frame, pre-warm the next
   * frame, update Z-order, and crossfade opacity without ever calling `setTiles`.
   */
  sync(map: maplibregl.Map, params: RadarSyncParams): void {
    const { spec, pref, host, current, next, beforeId, animated } = params
    const crossfadeMs = animated ? RADAR_CROSSFADE_MS : 0

    /* Drop stale pool entries that were wiped by a basemap style swap. */
    this.pool = this.pool.filter(
      (time) => Boolean(map.getLayer(radarFrameLayerId(time))) && Boolean(map.getSource(radarFrameSourceId(time))),
    )

    if (!pref.visible || !host || !current) {
      for (const time of this.pool) {
        const layerId = radarFrameLayerId(time)
        if (map.getLayer(layerId)) {
          map.setLayoutProperty(layerId, 'visibility', 'none')
          map.setPaintProperty(layerId, 'raster-opacity', 0)
        }
      }
      return
    }

    this.ensureFrame(map, spec, host, current, beforeId, crossfadeMs)
    if (next && next.time !== current.time) {
      this.ensureFrame(map, spec, host, next, beforeId, crossfadeMs)
    }

    const keep = new Set<number>([current.time])
    if (next) keep.add(next.time)
    this.evictOverflow(map, keep)

    const activeOpacity = opacityExpression(spec, pref.opacity)

    for (const time of this.pool) {
      const layerId = radarFrameLayerId(time)
      if (!map.getLayer(layerId)) continue
      const isCurrent = time === current.time
      const isPrewarm = next !== null && time === next.time

      map.setLayoutProperty(
        layerId,
        'visibility',
        isCurrent || isPrewarm ? 'visible' : 'none',
      )
      map.setPaintProperty(layerId, 'raster-opacity-transition', {
        duration: crossfadeMs,
        delay: 0,
      })
      map.setPaintProperty(layerId, 'raster-opacity', isCurrent ? activeOpacity : 0)
      map.setLayerZoomRange(layerId, spec.minzoom, spec.maxzoom)
      map.moveLayer(layerId, beforeId)
    }
  }
}
