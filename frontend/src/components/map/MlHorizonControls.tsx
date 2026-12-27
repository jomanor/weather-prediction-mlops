import { cn } from '@/lib/cn'
import { mlDeltaHexStops, mlRainHexStops, mlSkillHexStops } from '@/lib/ramps'

import { ML_HORIZONS, type MlDataStatus, type MlHorizon, type MlMapMode } from './ml-data'

export type MlActiveSurface = 'ml-skill' | 'ml-rain'

export interface MlHorizonControlsProps {
  horizon: MlHorizon
  onHorizonChange: (horizon: MlHorizon) => void
  mode: MlMapMode
  onModeChange: (mode: MlMapMode) => void
  /** Active ML surface: `'ml-rain'` hides temp-only `Residuo ΔT / MAE vs AEMET` toggles. */
  surface?: MlActiveSurface
  status: MlDataStatus
  anyStale: boolean
  activeModelLabel: string | null
  isDark: boolean
  className?: string
}

/**
 * Compact editorial floating dock for the MLOps spatial diagnostic layers:
 * switches forecast horizon (`+1h..+24h`), shows `Residuo ΔT / MAE vs AEMET`
 * for `ml-skill` or calibrated `0%..100%` rain probability ramp for `ml-rain`,
 * and surfaces staleness or empty inference states honestly.
 */
export function MlHorizonControls({
  horizon,
  onHorizonChange,
  mode,
  onModeChange,
  surface = 'ml-skill',
  status,
  anyStale,
  activeModelLabel,
  isDark,
  className,
}: MlHorizonControlsProps) {
  const isRainSurface = surface === 'ml-rain'
  const stops = isRainSurface
    ? mlRainHexStops(isDark)
    : mode === 'mae'
      ? mlSkillHexStops(isDark)
      : mlDeltaHexStops(isDark)

  return (
    <div
      role="group"
      aria-label={isRainSurface ? 'Probabilidad de lluvia ML' : 'Diagnóstico espacial ML'}
      className={cn(
        'flex flex-wrap items-center gap-x-2 gap-y-1.5 rounded-control border border-line bg-panel px-2.5 py-1.5 shadow-ui',
        className,
      )}
    >
      {/* Horizon scrubber pills */}
      <div role="group" aria-label="Horizonte de predicción" className="flex items-center gap-0.5">
        {ML_HORIZONS.map((value) => {
          const active = value === horizon
          return (
            <button
              key={value}
              type="button"
              aria-pressed={active}
              onClick={() => onHorizonChange(value)}
              className={cn(
                'nums inline-flex min-h-11 items-center justify-center rounded-control border px-2 text-caption font-medium transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:min-h-7',
                active
                  ? 'border-accent bg-accent-soft text-fg'
                  : 'border-transparent text-fg-2 hover:border-line hover:text-fg',
              )}
            >
              +{value}h
            </button>
          )
        })}
      </div>

      {isRainSurface ? (
        <>
          <span aria-hidden="true" className="hidden h-4 w-px bg-line sm:inline-block" />
          <span className="text-caption font-medium text-fg-2">Prob. lluvia ML</span>
          <div className="hidden items-center gap-1.5 border-l border-line pl-2 md:flex">
            <span className="nums text-caption text-fg-3">0%</span>
            <div className="flex h-1.5 w-16 overflow-hidden rounded-chip border border-line/60" aria-hidden="true">
              {stops.map((hex, index) => (
                <span key={`rain-${index}`} className="flex-1" style={{ background: hex }} />
              ))}
            </div>
            <span className="nums text-caption text-fg-3">100%</span>
          </div>
        </>
      ) : (
        <>
          <span aria-hidden="true" className="hidden h-4 w-px bg-line sm:inline-block" />

          {/* Metric sub-mode switcher (temperature diagnostic only) */}
          <div role="group" aria-label="Modo de diagnóstico ML" className="flex items-center gap-0.5">
            <button
              type="button"
              aria-pressed={mode === 'residual'}
              onClick={() => onModeChange('residual')}
              className={cn(
                'inline-flex min-h-11 items-center rounded-control border px-2 text-caption font-medium transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:min-h-7',
                mode === 'residual'
                  ? 'border-line-strong bg-panel-2 text-fg'
                  : 'border-transparent text-fg-2 hover:text-fg',
              )}
            >
              Residuo ΔT
            </button>
            <button
              type="button"
              aria-pressed={mode === 'mae'}
              onClick={() => onModeChange('mae')}
              className={cn(
                'inline-flex min-h-11 items-center rounded-control border px-2 text-caption font-medium transition-transform duration-[120ms] ease-[var(--ease-ui)] active:scale-[0.97] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent motion-reduce:transition-none sm:min-h-7',
                mode === 'mae'
                  ? 'border-line-strong bg-panel-2 text-fg'
                  : 'border-transparent text-fg-2 hover:text-fg',
              )}
            >
              MAE vs AEMET
            </button>
          </div>

          {/* Compact diverging legend */}
          <div className="hidden items-center gap-1.5 border-l border-line pl-2 md:flex">
            <span className="nums text-caption text-fg-3">{mode === 'mae' ? '−1,5' : '−3°'}</span>
            <div className="flex h-1.5 w-16 overflow-hidden rounded-chip border border-line/60" aria-hidden="true">
              {stops.map((hex, index) => (
                <span key={`${mode}-${index}`} className="flex-1" style={{ background: hex }} />
              ))}
            </div>
            <span className="nums text-caption text-fg-3">{mode === 'mae' ? '+1,5 °C' : '+3 °C'}</span>
          </div>
        </>
      )}

      {/* Telemetry status */}
      {status === 'loading' ? (
        <span className="text-caption text-fg-3">Cargando…</span>
      ) : status === 'empty' || status === 'unavailable' ? (
        <span className="text-caption text-warn">Sin inferencias recientes</span>
      ) : (
        <div className="hidden items-center gap-1.5 lg:flex">
          {activeModelLabel ? (
            <span className="inline-flex items-center gap-1 text-caption text-fg-2">
              <span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-model" />
              {activeModelLabel}
            </span>
          ) : null}
          {anyStale ? <span className="text-caption text-warn">· Predicción &gt;12 h</span> : null}
        </div>
      )}
    </div>
  )
}
