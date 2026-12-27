import { Pause, Play } from 'lucide-react'

import { Badge } from '@/components/ui/Badge'
import { cn } from '@/lib/cn'
import { formatTime } from '@/lib/format'

import type { RadarFrame, RadarSpeed } from './radar'

interface RadarControlsProps {
  frames: RadarFrame[]
  index: number
  onIndex: (index: number) => void
  playing: boolean
  onTogglePlay: () => void
  /** Playback speed multiplier (`0.5`, `1`, `2`); optional for standalone callers. */
  speed?: RadarSpeed
  onCycleSpeed?: () => void
  /** Reduced motion blocks playback; the scrubber stays usable. */
  reducedMotion?: boolean
  className?: string
}

const SPEED_LABEL: Record<RadarSpeed, string> = {
  0.5: '0,5×',
  1: '1×',
  2: '2×',
}

/**
 * Time scrubber for the radar loop. Manual by default — nothing autoplays, and
 * under `prefers-reduced-motion` (or in-app reduced motion) the loop is disabled
 * outright while the scrubber remains usable.
 */
export function RadarControls({
  frames,
  index,
  onIndex,
  playing,
  onTogglePlay,
  speed = 1,
  onCycleSpeed,
  reducedMotion = false,
  className,
}: RadarControlsProps) {
  if (frames.length === 0) return null
  const current = frames[index] ?? frames[frames.length - 1]
  const last = frames.length - 1
  const stamp = new Date(current.time * 1000).toISOString()
  const playbackDisabled = reducedMotion || frames.length < 2

  /* Locate the observed -> nowcast boundary so the scrubber shows where
     observations end and extrapolated nowcast frames begin. */
  const firstNowcast = frames.findIndex((frame) => frame.kind === 'nowcast')
  const nowcastDividerPct =
    firstNowcast > 0 && last > 0 ? ((firstNowcast - 0.5) / last) * 100 : null

  return (
    <div
      className={cn(
        'flex items-center gap-2 rounded-control border border-line bg-panel px-2 py-1 shadow-ui',
        className,
      )}
      role="group"
      aria-label="Reproducción del radar precipitaciones"
    >
      <button
        type="button"
        onClick={onTogglePlay}
        disabled={playbackDisabled}
        aria-label={
          reducedMotion
            ? 'Reproducción desactivada (movimiento reducido)'
            : playing
              ? 'Pausar radar precipitaciones'
              : 'Reproducir radar precipitaciones'
        }
        aria-pressed={playing}
        title={reducedMotion ? 'Movimiento reducido' : undefined}
        className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-control border border-line text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:border-line-strong hover:text-fg active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 motion-reduce:transition-none sm:h-8 sm:w-8"
      >
        {playing ? <Pause aria-hidden className="h-3.5 w-3.5" /> : <Play aria-hidden className="h-3.5 w-3.5" />}
      </button>

      <div className="relative flex w-28 items-center sm:w-32">
        <input
          type="range"
          min={0}
          max={last}
          step={1}
          value={index}
          onChange={(event) => onIndex(Number(event.target.value))}
          aria-label="Fotograma del radar precipitaciones"
          aria-valuetext={formatTime(stamp)}
          className="h-11 w-full cursor-pointer accent-accent sm:h-6"
        />
        {nowcastDividerPct !== null ? (
          <span
            aria-hidden="true"
            title="Observado / previsión"
            style={{ left: `${nowcastDividerPct}%` }}
            className="pointer-events-none absolute top-1/2 h-3 w-px -translate-y-1/2 bg-accent"
          />
        ) : null}
      </div>

      <time className="nums w-12 shrink-0 text-caption text-fg-2" dateTime={stamp}>
        {formatTime(stamp)}
      </time>
      <span className="nums text-caption text-fg-3">
        {index + 1}/{frames.length}
      </span>

      {onCycleSpeed && !reducedMotion && frames.length >= 2 ? (
        <button
          type="button"
          onClick={onCycleSpeed}
          aria-label={`Velocidad de reproducción ${SPEED_LABEL[speed]}`}
          className="nums inline-flex h-11 min-w-11 shrink-0 items-center justify-center rounded-control border border-line px-1.5 text-caption font-medium text-fg-2 transition-transform duration-[120ms] ease-[var(--ease-ui)] hover:border-line-strong hover:text-fg active:scale-[0.97] motion-reduce:transition-none sm:h-7 sm:min-w-8"
        >
          {SPEED_LABEL[speed]}
        </button>
      ) : null}

      {current.kind === 'nowcast' ? <Badge tone="accent">Previsión</Badge> : null}
    </div>
  )
}
