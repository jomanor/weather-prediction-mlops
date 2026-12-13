import { clamp } from '@/lib/format'
import type { TimeDomain } from '@/hooks/useChartSync'

/** Recharts `Brush` reports a start/end index; charts need the epoch-ms range. */
export interface BrushRange {
  startIndex?: number
  endIndex?: number
}

/**
 * Map a brush index range onto the shared time domain. Rows are assumed to be
 * ascending by `ts` (the API contract). Degenerate ranges (fewer than two rows,
 * or an inverted/empty selection) return `null`, i.e. "no shared domain".
 */
export function brushDomain(
  rows: ReadonlyArray<{ ts: number }>,
  range: BrushRange,
): TimeDomain | null {
  const last = rows.length - 1
  if (last < 1) return null
  const start = clamp(range.startIndex ?? 0, 0, last)
  const end = clamp(range.endIndex ?? last, 0, last)
  if (start >= end) return null
  return [rows[start].ts, rows[end].ts]
}

/**
 * The brush indexes that correspond to a visible time window. The handles sit
 * on whole rows, so this returns the first row inside the window and the last
 * one before its end. A missing window (the un-zoomed chart) selects every row.
 */
export function brushIndexes(
  rows: ReadonlyArray<{ ts: number }>,
  view: TimeDomain | null,
): { startIndex: number; endIndex: number } {
  const last = rows.length - 1
  if (!view || last < 0) return { startIndex: 0, endIndex: Math.max(0, last) }
  const [start, end] = view[0] <= view[1] ? view : [view[1], view[0]]
  if (rows[0].ts >= start && rows[last].ts <= end) return { startIndex: 0, endIndex: last }

  let startIndex = 0
  while (startIndex < last && rows[startIndex].ts < start) startIndex += 1
  let endIndex = startIndex
  while (endIndex < last && rows[endIndex + 1].ts <= end) endIndex += 1
  return { startIndex, endIndex }
}
