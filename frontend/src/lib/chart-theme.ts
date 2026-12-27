export type ThemeChoice = 'light' | 'dark' | 'system'

export interface ChartPalette {
  observed: string
  model: string
  aemet: string
  grid: string
  axis: string
  text: string
  textMuted: string
  panel: string
  line: string
  lineStrong: string
  ok: string
  warn: string
  bad: string
  accent: string
  /** Quantitative rain magnitude (`--rain-3`); never a series identity. */
  rain: string
  /** Diverging residual bars: warm terracotta when predicted > observed (`--bad`). */
  residualPositive: string
  /** Diverging residual bars: cool ocean blue when predicted < observed (`--rain-4`). */
  residualNegative: string
}

const FALLBACK: ChartPalette = {
  observed: '#f1f3f6',
  model: '#ab90fb',
  aemet: '#f0a92b',
  grid: 'rgba(233,236,240,0.07)',
  axis: '#232932',
  text: '#e9ecf0',
  textMuted: '#97a1ad',
  panel: '#13161a',
  line: '#232932',
  lineStrong: '#3a424e',
  ok: '#3ecf8e',
  warn: '#e0a11a',
  bad: '#f2604f',
  accent: '#48b7f3',
  rain: '#4ea3d4',
  residualPositive: '#f2604f',
  residualNegative: '#57a8d8',
}

function readVar(name: string, fallback: string): string {
  if (typeof window === 'undefined') return fallback
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
  return value || fallback
}

/**
 * Resolve a CSS custom property to a literal value.
 *
 * MapLibre `paint`/`layout` values and SVG attributes cannot resolve `var()`,
 * so colours are read from the token sheet on the main thread and passed down
 * as literals. Components must never hardcode a hex; this is the bridge.
 */
export function readCssVar(name: string, fallback: string): string {
  return readVar(name, fallback)
}

/**
 * Chart colours are read from the CSS custom properties so the design tokens
 * stay the single source of truth for both the DOM and the SVG charts.
 */
export function readChartPalette(isDark: boolean): ChartPalette {
  return {
    observed: readVar('--obs', FALLBACK.observed),
    model: readVar('--model', FALLBACK.model),
    aemet: readVar('--aemet', FALLBACK.aemet),
    grid: readVar('--grid', FALLBACK.grid),
    axis: readVar('--line', FALLBACK.axis),
    text: readVar('--fg', FALLBACK.text),
    textMuted: readVar('--fg-3', FALLBACK.textMuted),
    panel: readVar('--panel', FALLBACK.panel),
    line: readVar('--line', FALLBACK.line),
    lineStrong: readVar('--line-strong', FALLBACK.lineStrong),
    ok: readVar('--ok', FALLBACK.ok),
    warn: readVar('--warn', FALLBACK.warn),
    bad: readVar('--bad', FALLBACK.bad),
    accent: readVar('--accent', FALLBACK.accent),
    rain: readVar('--rain-3', FALLBACK.rain),
    residualPositive: readVar('--bad', isDark ? '#f2604f' : '#c0392b'),
    residualNegative: readVar('--rain-4', isDark ? '#57a8d8' : '#2373b0'),
  }
}

/**
 * Chart conventions — one source for every plot in the app.
 *
 *  - time on x, oldest → newest, linear (no splines: honest gaps beat invented
 *    curvature), `connectNulls={false}` on every series
 *  - one margin, one tick font/size, one dotted horizontal grid
 *  - series identity is fixed: observed solid, model `4 3`, AEMET `2 3`
 *  - the unit lives in the axis title and in the tooltip, never in the ticks
 */
export const CHART_MARGIN = { top: 8, right: 10, bottom: 0, left: 0 } as const

/** Axis tick type shared by every chart: Source Sans 3 with tabular figures. */
export const CHART_FONT = "var(--font-sans, 'Source Sans 3', ui-sans-serif, system-ui, sans-serif)"

/** Tick size matches the 12 px caption step of the seven-role type scale. */
export const CHART_TICK_SIZE = 12

/** Inline SVG typography style so tick digits stay aligned on live updates. */
export const CHART_TABULAR_STYLE = {
  fontVariantNumeric: 'tabular-nums',
  fontFeatureSettings: '"tnum" 1',
} as const

/** Fixed dash per series identity. Observed stays solid. */
export const SERIES_DASH = {
  observed: undefined,
  model: '4 3',
  aemet: '2 3',
} as const

export const SERIES_WIDTH = 1.5

export type SeriesKey = 'observed' | 'model' | 'aemet'

/** Stroke props for one series identity, identical in every chart. */
export function seriesStyle(key: SeriesKey, palette: ChartPalette) {
  return {
    stroke: palette[key],
    strokeWidth: SERIES_WIDTH,
    strokeDasharray: SERIES_DASH[key],
  }
}

/** Stroke/tick props for a Recharts axis, read from the design tokens. */
export function chartAxisProps(palette: ChartPalette, tickSize: number = CHART_TICK_SIZE) {
  return {
    stroke: palette.axis,
    tick: {
      fill: palette.textMuted,
      fontSize: tickSize,
      fontFamily: CHART_FONT,
      className: 'nums',
      style: CHART_TABULAR_STYLE,
    },
    tickLine: false as const,
  }
}

/**
 * Horizontal unit caption in the axis gutter.
 *
 * It used to be rotated -90 at `insideLeft`, which put it at x≈4 and clipped it
 * against the SVG edge on a 332 px phone chart. Sitting at the top of the axis
 * keeps the unit next to the ticks at every width, and reads without tilting
 * your head.
 */
export function chartAxisLabel(
  palette: ChartPalette,
  value: string,
  position: 'insideTopLeft' | 'insideTopRight' = 'insideTopLeft',
) {
  return {
    value,
    position,
    angle: 0,
    offset: 8,
    fill: palette.textMuted,
    fontSize: CHART_TICK_SIZE,
    fontFamily: CHART_FONT,
    style: CHART_TABULAR_STYLE,
  }
}

/** Dotted horizontal grid, no vertical rules (time is read from the ticks). */
export function chartGridProps(palette: ChartPalette) {
  return { stroke: palette.grid, strokeDasharray: '2 4', vertical: false as const }
}

/** Vertical guide under the pointer, matching the axis hairline. */
export function chartLineCursor(palette: ChartPalette) {
  return { stroke: palette.axis, strokeDasharray: '3 3' }
}

/** Translucent column highlight for bar charts. */
export function chartBarCursor(palette: ChartPalette) {
  return { fill: palette.grid }
}

export const SERIES_LABELS = {
  observed: 'Observado',
  model: 'Modelo',
  aemet: 'AEMET',
} as const

/**
 * MapLibre `paint` values are the one documented exception to "no hardcoded
 * hex". The style spec accepts colour strings only — not CSS custom properties
 * — and the GL worker cannot resolve `getComputedStyle`, so the values cannot
 * be read from the DOM. They are kept here, beside the chart palette, so both
 * themes stay in one reviewable place.
 */
export const MAP_PAINT = {
  hillshadeShadow: { light: '#5b6470', dark: '#000000' },
} as const
