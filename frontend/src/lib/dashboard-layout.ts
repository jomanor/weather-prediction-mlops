/**
 * The user-composable dashboard's domain: which widget types exist, which
 * options their controls offer, and the shape one stored widget takes.
 *
 * React-free on purpose — `storage.ts` parses with these values and is unit
 * tested without a renderer.
 */

/** Every tile type the panel can hold. `widgets.tsx` maps each one to a body. */
export const WIDGET_TYPES = [
  'meteogram',
  'range-bars',
  'diurnal',
  'wind-rose',
  'comfort',
  'barometer',
  'solar',
  'ml-accuracy',
  'series',
] as const
export type WidgetType = (typeof WIDGET_TYPES)[number]

/** Canonical Spanish titles for every widget type (shared with Ajustes). */
export const WIDGET_LABELS: Record<WidgetType, string> = {
  meteogram: 'Meteograma',
  'range-bars': 'Rangos comparativos',
  diurnal: 'Ciclo diurno',
  'wind-rose': 'Rosa de los vientos',
  comfort: 'Confort térmico',
  barometer: 'Barómetro y tendencia',
  solar: 'Reloj solar',
  'ml-accuracy': 'Acierto de modelos ML',
  series: 'Serie de la estación',
}

/** All accepted day windows: short time-lapse (1, 3, 7, 14, 30) + legacy (90, 180). */
export const DAY_OPTIONS = [1, 3, 7, 14, 30, 90, 180] as const
export type WidgetDays = (typeof DAY_OPTIONS)[number]

export const DIURNAL_DAY_OPTIONS = [1, 3, 7, 14, 30] as const
export const WIND_DAY_OPTIONS = [1, 3, 7, 30] as const
export const VERIFICATION_DAY_OPTIONS = [7, 30] as const

/** Observation windows — the four the station page offers. */
export const HOUR_OPTIONS = [24, 48, 72, 168] as const
export type WidgetHours = (typeof HOUR_OPTIONS)[number]

/** Desktop grid column span: 1 = half width, 2 = full width (`lg:col-span-2`). */
export type WidgetSpan = 1 | 2

/**
 * Twelve cards is a dashboard; more is a scrolling list. The cap is enforced on
 * read (`storage.ts`) *and* on add (the page), so neither side can grow it.
 */
export const MAX_WIDGETS = 12
export const MAX_WIDGET_CITIES = 15

/** Per-widget settings. Absent means "use the widget's `defaultConfig`". */
export interface WidgetConfig {
  city?: string
  /** Multi-city selection for `diurnal` and `range-bars` (max 15 unique names). */
  cities?: string[]
  days?: WidgetDays
  hours?: WidgetHours
  span?: WidgetSpan
}

/** One card of the layout, exactly as persisted. */
export interface DashboardWidget extends WidgetConfig {
  id: string
  type: WidgetType
}

/** The controls a card renders, in the order it renders them. */
export type WidgetControl = 'city' | 'days' | 'wind-days' | 'ml-days' | 'hours'

/**
 * The dashboard layout lives in the browser and nowhere else: one versioned
 * key, no account, no server copy. Read and write can never throw — a broken
 * blob must degrade to the empty state, not to a blank page.
 *
 * Format (`meteoml.dashboard.v1`):
 *
 *   { "version": 1, "widgets": [{ "id", "type", "city"?, "cities"?, "days"?, "hours"?, "span"? }] }
 *
 * `id` is persisted so React keys (and the up/down buttons' focus) survive a
 * reload; it is generated only when the blob has no usable one.
 */
export const DASHBOARD_KEY = 'meteoml.dashboard.v1'
export const DASHBOARD_VERSION = 1

let counter = 0

/** A fresh widget id. `crypto.randomUUID` when the context has it (https/localhost). */
export function createWidgetId(): string {
  counter += 1
  const uuid =
    typeof globalThis.crypto?.randomUUID === 'function' ? globalThis.crypto.randomUUID() : null
  return `w-${uuid ?? `${Date.now().toString(36)}-${counter}`}`
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function isWidgetType(value: unknown): value is WidgetType {
  return typeof value === 'string' && (WIDGET_TYPES as readonly string[]).includes(value)
}

/** A stored `days`/`hours` is trusted only when it is one of the offered options. */
function oneOf<T extends number>(options: readonly T[], value: unknown): T | undefined {
  return typeof value === 'number' && (options as readonly number[]).includes(value)
    ? (value as T)
    : undefined
}

/** A stored city must be a non-empty string; anything else falls back to the registry. */
function readCity(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined
  const trimmed = value.trim()
  return trimmed === '' ? undefined : trimmed
}

/** Multi-city array: trimmed, deduplicated, capped at MAX_WIDGET_CITIES. */
function readCities(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined
  const out: string[] = []
  const seen = new Set<string>()
  for (const item of value) {
    if (out.length >= MAX_WIDGET_CITIES) break
    const city = readCity(item)
    if (city && !seen.has(city)) {
      seen.add(city)
      out.push(city)
    }
  }
  return out.length > 0 ? out : undefined
}

function readSpan(value: unknown): WidgetSpan | undefined {
  return value === 1 || value === 2 ? value : undefined
}

/** Only the keys this format knows are copied; no unknown key survives the next write. */
function withConfig(target: DashboardWidget, source: WidgetConfig): DashboardWidget {
  const city = readCity(source.city)
  const cities = readCities(source.cities)
  const days = oneOf(DAY_OPTIONS, source.days)
  const hours = oneOf(HOUR_OPTIONS, source.hours)
  const span = readSpan(source.span)
  if (city !== undefined) target.city = city
  if (cities !== undefined) target.cities = cities
  if (days !== undefined) target.days = days
  if (hours !== undefined) target.hours = hours
  if (span !== undefined) target.span = span
  return target
}

/**
 * Parse one stored blob into a layout that is safe to render.
 *
 * Defensive by contract: malformed JSON, a non-object root, a different
 * `version`, a non-array `widgets`, an unknown `type`, an invalid option, a
 * missing/duplicate id and a list past {@link MAX_WIDGETS} all resolve to
 * "render what is valid, drop the rest" — never to a throw.
 *
 * `makeId` is injectable so the ids a test sees are deterministic; production
 * always uses {@link createWidgetId}.
 */
export function parseDashboard(
  raw: string | null,
  makeId: () => string = createWidgetId,
): DashboardWidget[] {
  if (!raw) return []

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return []
  }

  const root = asRecord(parsed)
  /* A future format is not guessed at: an unknown version reads as "no layout"
     and the empty state explains how to rebuild it. */
  if (!root || root.version !== DASHBOARD_VERSION) return []

  const entries = Array.isArray(root.widgets) ? root.widgets : []
  const seen = new Set<string>()
  const widgets: DashboardWidget[] = []

  for (const entry of entries) {
    if (widgets.length >= MAX_WIDGETS) break
    const record = asRecord(entry)
    if (!record || !isWidgetType(record.type)) continue

    const storedId = typeof record.id === 'string' ? record.id.trim() : ''
    /* A duplicate id would be a duplicate React key *and* two cards with the
       same move/remove handlers, so the second one gets a fresh id. */
    const id = storedId !== '' && !seen.has(storedId) ? storedId : makeId()
    seen.add(id)

    widgets.push(
      withConfig(
        { id, type: record.type },
        {
          city: readCity(record.city),
          cities: readCities(record.cities),
          days: oneOf(DAY_OPTIONS, record.days),
          hours: oneOf(HOUR_OPTIONS, record.hours),
          span: readSpan(record.span),
        },
      ),
    )
  }

  return widgets
}

/** Current layout, or `[]` when storage is unavailable or holds nothing usable. */
export function readDashboard(): DashboardWidget[] {
  try {
    return parseDashboard(localStorage.getItem(DASHBOARD_KEY))
  } catch {
    /* Storage blocked (private mode, a hostile embed): an in-memory panel is
       still a usable panel. */
    return []
  }
}

/** Write-through save. A full or blocked storage keeps the layout in memory. */
export function writeDashboard(widgets: readonly DashboardWidget[]): void {
  try {
    const payload = {
      version: DASHBOARD_VERSION,
      widgets: widgets.map((widget) => withConfig({ id: widget.id, type: widget.type }, widget)),
    }
    localStorage.setItem(DASHBOARD_KEY, JSON.stringify(payload))
  } catch {
    /* storage unavailable or full */
  }
}

/** Append one widget to the browser's persisted panel (used by Station modal hub). */
export function appendWidgetToDashboard(
  widget: Omit<DashboardWidget, 'id'>,
): { added: boolean; count: number } {
  const current = readDashboard()
  if (current.length >= MAX_WIDGETS) {
    return { added: false, count: current.length }
  }
  const next: DashboardWidget[] = [
    ...current,
    withConfig({ id: createWidgetId(), type: widget.type }, widget),
  ]
  writeDashboard(next)
  return { added: true, count: next.length }
}
