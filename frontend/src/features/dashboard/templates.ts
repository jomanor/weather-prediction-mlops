import {
  createWidgetId,
  type DashboardWidget,
  type WidgetDays,
  type WidgetHours,
  type WidgetSpan,
  type WidgetType,
} from '@/features/dashboard/types'
import {
  DEFAULT_COMPARE_CITIES,
  DEFAULT_DIURNAL_CITIES,
  resolveDefaultCities,
} from '@/lib/regions'

export interface TemplateWidgetSpec {
  type: WidgetType
  /** Preferred single station in priority order, resolved against `/cities`. */
  preferredCities?: readonly string[]
  /** Preferred multi-station selection for `diurnal` and `range-bars`. */
  preferredMultiCities?: readonly string[]
  days?: WidgetDays
  hours?: WidgetHours
  span?: WidgetSpan
}

export interface DashboardTemplate {
  id: string
  title: string
  description: string
  widgets: readonly TemplateWidgetSpec[]
}

/**
 * Four curated 1-click starter workbenches for `/panel`.
 *
 * Every widget uses the persisted `meteoml.dashboard.v1` schema and resolves
 * station names against the active `/cities` registry so a custom or subset
 * registry never receives an unknown slug.
 */
export const DASHBOARD_TEMPLATES: readonly DashboardTemplate[] = [
  {
    id: 'mi-dia',
    title: 'Mi día de un vistazo',
    description: 'Comparativa de ciudades, meteograma, luz solar y confort térmico.',
    widgets: [
      {
        type: 'range-bars',
        preferredMultiCities: DEFAULT_COMPARE_CITIES,
        span: 2,
      },
      { type: 'meteogram', preferredCities: ['Madrid', 'Barcelona', 'Sevilla'], hours: 48, span: 2 },
      { type: 'solar', preferredCities: ['Madrid', 'Barcelona', 'Sevilla'], span: 1 },
      { type: 'comfort', preferredCities: ['Madrid', 'Valencia', 'Sevilla'], hours: 48, span: 1 },
    ],
  },
  {
    id: 'nacional',
    title: 'Seguimiento nacional',
    description: 'Capitales en paralelo, ciclo diurno, presión y viento.',
    widgets: [
      {
        type: 'range-bars',
        preferredMultiCities: DEFAULT_COMPARE_CITIES,
        span: 2,
      },
      {
        type: 'diurnal',
        preferredMultiCities: DEFAULT_DIURNAL_CITIES,
        days: 14,
        span: 2,
      },
      { type: 'barometer', preferredCities: ['Madrid', 'Zaragoza', 'Bilbao'], hours: 48, span: 1 },
      { type: 'wind-rose', preferredCities: ['Bilbao', 'Barcelona', 'Palma'], days: 7, span: 1 },
    ],
  },
  {
    id: 'costas',
    title: 'Viento, presión y costas',
    description: 'Viento Beaufort, barómetro y meteograma en Cantábrico y Mediterráneo.',
    widgets: [
      { type: 'wind-rose', preferredCities: ['Bilbao', 'Vigo', 'Barcelona'], days: 7, span: 1 },
      { type: 'wind-rose', preferredCities: ['Palma', 'Valencia', 'Alicante', 'Almería'], days: 7, span: 1 },
      { type: 'barometer', preferredCities: ['Bilbao', 'Barcelona', 'Valencia'], hours: 48, span: 1 },
      { type: 'meteogram', preferredCities: ['Barcelona', 'Valencia', 'Palma'], hours: 48, span: 2 },
    ],
  },
  {
    id: 'ml-lab',
    title: 'Laboratorio de predicción',
    description: 'Acierto de modelos, meteograma con IC 80 %, ciclo diurno y confort.',
    widgets: [
      { type: 'ml-accuracy', days: 30, span: 2 },
      { type: 'meteogram', preferredCities: ['Madrid', 'Barcelona', 'Bilbao'], hours: 48, span: 2 },
      {
        type: 'diurnal',
        preferredMultiCities: ['Madrid', 'Bilbao', 'Zaragoza', 'Barcelona', 'Sevilla'],
        days: 30,
        span: 2,
      },
      { type: 'comfort', preferredCities: ['Sevilla', 'Valencia', 'Malaga'], hours: 48, span: 1 },
    ],
  },
]

const MULTI_CITY_TYPES = new Set<WidgetType>(['diurnal', 'range-bars'])
const CITYLESS_TYPES = new Set<WidgetType>(['diurnal', 'range-bars', 'ml-accuracy'])

function pickCity(
  preferred: readonly string[] | undefined,
  available: readonly string[],
  used: Set<string>,
): string | undefined {
  if (available.length === 0) return preferred?.[0]

  if (preferred) {
    for (const candidate of preferred) {
      if (available.includes(candidate) && !used.has(candidate)) {
        used.add(candidate)
        return candidate
      }
    }
    for (const candidate of preferred) {
      if (available.includes(candidate)) return candidate
    }
  }

  const unused = available.find((name) => !used.has(name))
  if (unused) {
    used.add(unused)
    return unused
  }
  return available[0]
}

function windowDayText(days: WidgetDays): string {
  if (days === 1) return '24 h'
  if (days === 3) return '72 h'
  return `${days} d`
}

/** Materialise a starter template into fresh persisted widgets for the active stations. */
export function buildTemplateWidgets(
  template: DashboardTemplate,
  availableCities: readonly string[],
): DashboardWidget[] {
  const usedPerType = new Map<WidgetType, Set<string>>()

  return template.widgets.map((spec) => {
    const widget: DashboardWidget = {
      id: createWidgetId(),
      type: spec.type,
    }
    if (!CITYLESS_TYPES.has(spec.type)) {
      let used = usedPerType.get(spec.type)
      if (!used) {
        used = new Set<string>()
        usedPerType.set(spec.type, used)
      }
      const city = pickCity(spec.preferredCities, availableCities, used)
      if (city) widget.city = city
    }
    if (MULTI_CITY_TYPES.has(spec.type)) {
      const preferred =
        spec.preferredMultiCities ??
        (spec.type === 'range-bars' ? DEFAULT_COMPARE_CITIES : DEFAULT_DIURNAL_CITIES)
      const resolved = resolveDefaultCities(availableCities, preferred, 5)
      if (resolved.length > 0) widget.cities = resolved
    }
    if (spec.days !== undefined) widget.days = spec.days
    if (spec.hours !== undefined) widget.hours = spec.hours
    if (spec.span !== undefined) widget.span = spec.span
    return widget
  })
}

/** Compact Spanish summary of a template's resolved views, for previewing before click. */
export function describeTemplateWidgets(
  template: DashboardTemplate,
  availableCities: readonly string[],
): string[] {
  const usedPerType = new Map<WidgetType, Set<string>>()

  return template.widgets.map((spec) => {
    if (spec.type === 'diurnal') {
      return `Ciclo diurno ${windowDayText(spec.days ?? 14)}`
    }
    if (spec.type === 'range-bars') {
      return 'Rangos comparativos'
    }
    if (spec.type === 'ml-accuracy') {
      return `Acierto ML ${spec.days ?? 30} d`
    }

    let used = usedPerType.get(spec.type)
    if (!used) {
      used = new Set<string>()
      usedPerType.set(spec.type, used)
    }
    const city = pickCity(spec.preferredCities, availableCities, used)
    if (spec.type === 'wind-rose') {
      const windowLabel = windowDayText(spec.days ?? 7)
      return city ? `Viento ${city} ${windowLabel}` : `Rosa de vientos ${windowLabel}`
    }
    if (spec.type === 'meteogram') {
      const rangeLabel = `${spec.hours ?? 48} h`
      return city ? `Meteograma ${city} ${rangeLabel}` : `Meteograma ${rangeLabel}`
    }
    if (spec.type === 'solar') {
      return city ? `Reloj solar ${city}` : 'Reloj solar'
    }
    if (spec.type === 'comfort') {
      return city ? `Confort ${city}` : 'Confort térmico'
    }
    if (spec.type === 'barometer') {
      return city ? `Barómetro ${city}` : 'Barómetro'
    }
    const rangeLabel = spec.hours === 168 ? '7 d' : `${spec.hours ?? 48} h`
    return city ? `Serie ${city} ${rangeLabel}` : `Serie ${rangeLabel}`
  })
}
