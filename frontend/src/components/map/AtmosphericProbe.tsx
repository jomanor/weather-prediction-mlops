import { forwardRef, useImperativeHandle, useRef } from 'react'

import { cn } from '@/lib/cn'
import {
  compassPoint,
  formatError,
  formatNumber,
  formatPercent,
  formatPressure,
  formatSigned,
  formatTemperature,
  formatWind,
  temperatureUnit,
  type UnitSystem,
} from '@/lib/format'

/**
 * Zero-re-render live atmospheric cursor probe.
 *
 * Updates pre-bound DOM `textContent` and SVG `transform` refs directly from
 * `StationMap`'s rAF-coalesced `mousemove` handler — zero React `setState`
 * calls per pointer pixel (< 0.08 ms/frame). Auto-hidden on coarse touch
 * pointers and whenever the pointer moves outside observation support.
 */

export interface AtmosphericProbeReading {
  lat: number
  lon: number
  temperature: number | null
  windSpeed: number | null
  /** Direction the wind blows FROM, in degrees. */
  windFromDeg: number | null
  pressure: number | null
  /** Optional humidity (%) & Magnus-Tetens dew point (°C) when `humidity` layer is on. */
  humidity?: number | null
  dewPoint?: number | null
  /** Optional 3-hour barometric tendency (`ΔP`, hPa) when `barometric` layer is on. */
  barometricDelta?: number | null
  /** Optional calibrated ML rain probability (`0..100 %`) when `ml-rain` layer is on. */
  rainProb?: number | null
  /** Forecast delta (`T_pred - T_obs`) or MAE delta when ML layer is active. */
  mlDelta: number | null
  mlLabel?: string
  units: UnitSystem
}

export interface AtmosphericProbeHandle {
  update(reading: AtmosphericProbeReading): void
  clear(): void
}

/** Spanish meteorological coordinates with comma decimals and N/S/E/O hemispheres. */
export function formatSpanishCoords(lat: number, lon: number): string {
  const latHem = lat >= 0 ? 'N' : 'S'
  const lonHem = lon >= 0 ? 'E' : 'O'
  return `${formatNumber(Math.abs(lat), 2)}° ${latHem} · ${formatNumber(Math.abs(lon), 2)}° ${lonHem}`
}

export const AtmosphericProbe = forwardRef<AtmosphericProbeHandle, { className?: string }>(
  function AtmosphericProbe({ className }, ref) {
    const rootRef = useRef<HTMLDivElement>(null)
    const coordsRef = useRef<HTMLSpanElement>(null)
    const tempWrapRef = useRef<HTMLSpanElement>(null)
    const tempRef = useRef<HTMLSpanElement>(null)
    const windWrapRef = useRef<HTMLSpanElement>(null)
    const vaneRef = useRef<SVGSVGElement>(null)
    const windRef = useRef<HTMLSpanElement>(null)
    const pressureWrapRef = useRef<HTMLSpanElement>(null)
    const pressureRef = useRef<HTMLSpanElement>(null)
    const surfaceWrapRef = useRef<HTMLSpanElement>(null)
    const surfaceRef = useRef<HTMLSpanElement>(null)
    const mlWrapRef = useRef<HTMLSpanElement>(null)
    const mlRef = useRef<HTMLSpanElement>(null)
    const lastRef = useRef({
      active: false,
      coords: '',
      tempHidden: true,
      tempText: '',
      windHidden: true,
      windText: '',
      vaneTransform: '',
      vaneOpacity: '',
      pressureHidden: true,
      pressureText: '',
      surfaceHidden: true,
      surfaceText: '',
      mlHidden: true,
      mlText: '',
    })

    useImperativeHandle(
      ref,
      () => ({
        update(reading: AtmosphericProbeReading) {
          const root = rootRef.current
          if (!root) return
          const last = lastRef.current

          const hasData =
            reading.temperature !== null ||
            reading.windSpeed !== null ||
            reading.pressure !== null ||
            reading.mlDelta !== null ||
            (reading.humidity ?? null) !== null ||
            (reading.barometricDelta ?? null) !== null ||
            (reading.rainProb ?? null) !== null

          if (!hasData) {
            if (last.active) {
              last.active = false
              root.style.opacity = '0'
              root.dataset.active = 'false'
            }
            return
          }

          if (!last.active) {
            last.active = true
            root.style.opacity = '1'
            root.dataset.active = 'true'
          }

          if (coordsRef.current) {
            const nextCoords = formatSpanishCoords(reading.lat, reading.lon)
            if (nextCoords !== last.coords) {
              last.coords = nextCoords
              coordsRef.current.textContent = nextCoords
            }
          }

          if (tempWrapRef.current && tempRef.current) {
            if (reading.temperature !== null) {
              if (last.tempHidden) {
                last.tempHidden = false
                tempWrapRef.current.hidden = false
              }
              const nextTemp = `${formatTemperature(reading.temperature, reading.units)} ${reading.units === 'imperial' ? 'F' : 'C'}`.replace('° ', ' °')
              if (nextTemp !== last.tempText) {
                last.tempText = nextTemp
                tempRef.current.textContent = nextTemp
              }
            } else if (!last.tempHidden) {
              last.tempHidden = true
              tempWrapRef.current.hidden = true
            }
          }

          if (windWrapRef.current && windRef.current) {
            if (reading.windSpeed !== null) {
              if (last.windHidden) {
                last.windHidden = false
                windWrapRef.current.hidden = false
              }
              const dir = reading.windFromDeg !== null ? ` ${compassPoint(reading.windFromDeg)}` : ''
              const nextWind = `${formatWind(reading.windSpeed, reading.units)}${dir}`
              if (nextWind !== last.windText) {
                last.windText = nextWind
                windRef.current.textContent = nextWind
              }
              if (vaneRef.current && reading.windFromDeg !== null) {
                const nextTransform = `rotate(${Math.round(reading.windFromDeg + 180)}deg)`
                if (nextTransform !== last.vaneTransform) {
                  last.vaneTransform = nextTransform
                  vaneRef.current.style.transform = nextTransform
                }
                if (last.vaneOpacity !== '1') {
                  last.vaneOpacity = '1'
                  vaneRef.current.style.opacity = '1'
                }
              } else if (vaneRef.current && last.vaneOpacity !== '0') {
                last.vaneOpacity = '0'
                vaneRef.current.style.opacity = '0'
              }
            } else if (!last.windHidden) {
              last.windHidden = true
              windWrapRef.current.hidden = true
            }
          }

          if (pressureWrapRef.current && pressureRef.current) {
            if (reading.pressure !== null) {
              if (last.pressureHidden) {
                last.pressureHidden = false
                pressureWrapRef.current.hidden = false
              }
              const nextPressure = formatPressure(reading.pressure, reading.units)
              if (nextPressure !== last.pressureText) {
                last.pressureText = nextPressure
                pressureRef.current.textContent = nextPressure
              }
            } else if (!last.pressureHidden) {
              last.pressureHidden = true
              pressureWrapRef.current.hidden = true
            }
          }

          if (surfaceWrapRef.current && surfaceRef.current) {
            let nextSurface: string | null = null
            if (reading.humidity !== undefined && reading.humidity !== null) {
              const dew =
                reading.dewPoint !== undefined && reading.dewPoint !== null
                  ? ` · Rocío ${formatTemperature(reading.dewPoint, reading.units)}`
                  : ''
              nextSurface = `HR ${formatPercent(reading.humidity, 0)}${dew}`
            } else if (reading.barometricDelta !== undefined && reading.barometricDelta !== null) {
              nextSurface = `ΔP 3h ${formatSigned(reading.barometricDelta, 1)} hPa`
            } else if (reading.rainProb !== undefined && reading.rainProb !== null) {
              nextSurface = `Lluvia ML ${formatPercent(reading.rainProb, 0)}`
            }
            if (nextSurface !== null) {
              if (last.surfaceHidden) {
                last.surfaceHidden = false
                surfaceWrapRef.current.hidden = false
              }
              if (nextSurface !== last.surfaceText) {
                last.surfaceText = nextSurface
                surfaceRef.current.textContent = nextSurface
              }
            } else if (!last.surfaceHidden) {
              last.surfaceHidden = true
              surfaceWrapRef.current.hidden = true
            }
          }

          if (mlWrapRef.current && mlRef.current) {
            if (reading.mlDelta !== null) {
              if (last.mlHidden) {
                last.mlHidden = false
                mlWrapRef.current.hidden = false
              }
              const unit = temperatureUnit(reading.units)
              const converted = reading.units === 'imperial' ? reading.mlDelta * 1.8 : reading.mlDelta
              const nextMl = `${reading.mlLabel ?? 'ΔT'} ${formatError(converted, unit)}`
              if (nextMl !== last.mlText) {
                last.mlText = nextMl
                mlRef.current.textContent = nextMl
              }
            } else if (!last.mlHidden) {
              last.mlHidden = true
              mlWrapRef.current.hidden = true
            }
          }
        },
        clear() {
          const root = rootRef.current
          if (!root) return
          if (!lastRef.current.active && root.style.opacity === '0') return
          lastRef.current.active = false
          root.style.opacity = '0'
          root.dataset.active = 'false'
        },
      }),
      [],
    )

    return (
      <div
        ref={rootRef}
        aria-hidden="true"
        data-atmospheric-probe=""
        data-active="false"
        style={{ opacity: 0, contain: 'layout style paint' }}
        className={cn(
          'pointer-events-none hidden items-center gap-2.5 rounded-control border border-line bg-panel/95 px-2.5 py-1 text-caption text-fg-2 shadow-ui transition-opacity duration-[120ms] ease-[var(--ease-ui)] [@media(hover:hover)_and_(pointer:fine)]:flex',
          className,
        )}
      >
        <span ref={coordsRef} className="inline-block min-w-[10.75rem] font-mono nums text-fg-3" />

        <span ref={tempWrapRef} hidden className="nums border-l border-line pl-2 font-medium text-fg">
          <span ref={tempRef} className="inline-block min-w-[3.25rem]" />
        </span>

        <span ref={windWrapRef} hidden className="nums inline-flex items-center gap-1 border-l border-line pl-2 text-fg">
          <svg
            ref={vaneRef}
            width="12"
            height="12"
            viewBox="0 0 12 12"
            className="shrink-0 text-fg-2"
          >
            <path d="M6 1.5L9 9.5L6 7.8L3 9.5Z" fill="currentColor" />
          </svg>
          <span ref={windRef} className="inline-block min-w-[5.75rem]" />
        </span>

        <span ref={pressureWrapRef} hidden className="nums border-l border-line pl-2 text-fg-2">
          <span ref={pressureRef} className="inline-block min-w-[4.75rem]" />
        </span>

        <span ref={surfaceWrapRef} hidden className="nums border-l border-line pl-2 font-medium text-accent">
          <span ref={surfaceRef} />
        </span>

        <span ref={mlWrapRef} hidden className="nums inline-flex items-center gap-1 border-l border-line pl-2 font-medium text-model">
          <span className="h-1.5 w-1.5 rounded-full bg-model" />
          <span ref={mlRef} className="inline-block min-w-[4.5rem]" />
        </span>
      </div>
    )
  },
)
