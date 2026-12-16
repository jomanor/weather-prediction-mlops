import { ArrowDown, ArrowUp, Check, Plus, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'

import { usePreferences } from '@/app/preferences'
import {
  LAYER_CATALOG,
  defaultLayerPrefs,
  togglableLayers,
} from '@/components/map/layer-catalog'
import { useLayerPrefs } from '@/components/map/use-layer-prefs'
import { Button } from '@/components/ui/Button'
import { Toast } from '@/components/ui/Feedback'
import { PageHeader } from '@/components/ui/PageHeader'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { TableColumnsMenu } from '@/components/ui/TableControls'
import {
  MAX_WIDGETS,
  WIDGET_TYPES,
  createWidgetId,
  readDashboard,
  writeDashboard,
  type DashboardWidget,
  type WidgetType,
} from '@/lib/dashboard-layout'
import { useTableColumns } from '@/hooks/useTableColumns'
import {
  ACCENTS,
  CHART_HORIZONS,
  CHART_HOURS,
  CHART_VARIABLES,
  DEFAULT_CHART_DEFAULTS,
  MOTION_PREFERENCES,
  resetAppearance,
  resetBasemap,
  resetCharts,
  resetMotion,
  resetUnits,
  type AccentId,
  type ChartDefaults,
  type ChartHorizon,
  type ChartHours,
  type ChartVariable,
  type Density,
  type MotionPreference,
} from './storage'
import { SETTINGS_TABLES, tableStorageKeys, type SettingsTable } from './table-catalog'

const ACCENT_COLOURS: Record<AccentId, { light: string; dark: string }> = {
  cielo: { light: '#0b76b8', dark: '#48b7f3' },
  oceano: { light: '#087f8c', dark: '#55d6e6' },
  teja: { light: '#a43d27', dark: '#ff9a7a' },
}

const ACCENT_LABELS: Record<AccentId, string> = {
  cielo: 'Cielo',
  oceano: 'Océano',
  teja: 'Teja',
}

const WIDGET_LABELS: Record<WidgetType, string> = {
  diurnal: 'Mapa diurno',
  'wind-rose': 'Rosa de los vientos',
  series: 'Serie de observación',
}

const BASEMAPS = [
  { value: 'positron' as const, label: 'Positron', hint: 'Claro y neutro' },
  { value: 'dark' as const, label: 'Oscuro', hint: 'Para tema oscuro' },
  { value: 'topo' as const, label: 'Topográfico', hint: 'Relieve y curvas' },
]

interface ToastState {
  id: number
  message: string
}

/**
 * Ajustes (§5): every persistent, device-scoped preference in one place, saved
 * on change. Groups have an inline reset; "Restablecer todo" asks once and ends
 * in a single toast. No global Save button, no per-keystroke toast.
 */
export function SettingsPage() {
  const {
    theme,
    setTheme,
    accent,
    setAccent,
    density,
    setDensity,
    units,
    setUnits,
    motion,
    setMotion,
    basemap,
    setBasemap,
    isDark,
    chartDefaults,
    setChartDefaults,
  } = usePreferences()

  const layers = useLayerPrefs()
  const [widgets, setWidgets] = useState<DashboardWidget[]>(readDashboard)
  const [tableKey, setTableKey] = useState(0)
  const [toast, setToast] = useState<ToastState | null>(null)
  const toastId = useId()

  useEffect(() => {
    writeDashboard(widgets)
  }, [widgets])

  const notify = useCallback((message: string) => {
    setToast({ id: Date.now(), message })
  }, [])

  const replaceChart = (patch: Partial<Omit<ChartDefaults, 'version'>>) => {
    setChartDefaults({ ...chartDefaults, version: 1, ...patch })
  }

  const resetLayers = () => {
    const defaults = defaultLayerPrefs(LAYER_CATALOG)
    for (const pref of defaults) {
      layers.setVisible(pref.id, pref.visible)
      layers.setOpacity(pref.id, pref.opacity)
    }
    const order = layers.layers.map((pref) => pref.id)
    const target = defaults.map((pref) => pref.id)
    for (let index = 0; index < target.length; index += 1) {
      const id = target[index]
      let from = order.indexOf(id)
      while (from > index) {
        layers.move(id, 'down')
        order.splice(from, 1)
        order.splice(from - 1, 0, id)
        from -= 1
      }
      while (from < index) {
        layers.move(id, 'up')
        order.splice(from, 1)
        order.splice(from + 1, 0, id)
        from += 1
      }
    }
  }

  const resetTables = () => {
    for (const key of tableStorageKeys()) {
      try {
        localStorage.removeItem(key)
      } catch {
        /* unavailable */
      }
    }
    setTableKey((key) => key + 1)
  }

  const resetAll = () => {
    resetAppearance()
    setTheme('system')
    setAccent('cielo')
    setDensity('comfortable')
    resetUnits()
    setUnits('metric')
    resetMotion()
    setMotion('system')
    resetBasemap()
    setBasemap(null)
    resetCharts()
    setChartDefaults({ ...DEFAULT_CHART_DEFAULTS })
    resetLayers()
    resetTables()
    setWidgets([])
    notify('Preferencias restablecidas')
  }

  return (
    <div className="space-y-4 pb-8">
      <PageHeader
        title="Ajustes"
        description="Preferencias de este dispositivo: se guardan en el navegador y se aplican al instante."
        actions={
          <GroupReset
            trigger="Restablecer todo"
            question="¿Restablecer todas las preferencias?"
            onReset={resetAll}
          />
        }
      />

      <div className="grid grid-cols-1 items-start gap-4 px-4 sm:px-6 xl:grid-cols-2">
        <Panel>
          <PanelHeader
            title="Apariencia"
            subtitle="Tema, acento y densidad."
            actions={
              <GroupReset
                onReset={() => {
                  setTheme('system')
                  setAccent('cielo')
                  setDensity('comfortable')
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <div className="divide-y divide-line">
            <Setting
              label="Tema"
              description="Sigue al sistema o fija claro u oscuro."
              control={
                <Segmented
                  label="Tema"
                  value={theme}
                  onChange={setTheme}
                  options={[
                    { value: 'light' as const, label: 'Claro' },
                    { value: 'dark' as const, label: 'Oscuro' },
                    { value: 'system' as const, label: 'Sistema' },
                  ]}
                />
              }
            />
            <Setting
              label="Acento"
              description="Foco, enlaces y estado activo. Nunca cambia los colores de datos."
              control={
                <div role="group" aria-label="Acento" className="flex flex-wrap gap-2">
                  {ACCENTS.map((id) => (
                    <button
                      key={id}
                      type="button"
                      aria-pressed={accent === id}
                      onClick={() => setAccent(id)}
                      className={
                        accent === id
                          ? 'flex min-h-11 items-center gap-2 rounded-control border border-accent bg-accent-soft px-3 text-label text-fg'
                          : 'flex min-h-11 items-center gap-2 rounded-control border border-line px-3 text-label text-fg-2 hover:text-fg'
                      }
                    >
                      <span
                        aria-hidden
                        className="h-3.5 w-3.5 rounded-full border border-line-strong"
                        style={{ background: isDark ? ACCENT_COLOURS[id].dark : ACCENT_COLOURS[id].light }}
                      />
                      {ACCENT_LABELS[id]}
                      {accent === id ? <Check aria-hidden className="h-3.5 w-3.5 text-accent" /> : null}
                    </button>
                  ))}
                </div>
              }
            />
            <Setting
              label="Densidad"
              description="Padding de panel 20/16 px y filas 44/36 px en escritorio."
              control={
                <Segmented<Density>
                  label="Densidad"
                  value={density}
                  onChange={setDensity}
                  options={[
                    { value: 'comfortable', label: 'Cómoda' },
                    { value: 'compact', label: 'Compacta' },
                  ]}
                />
              }
            />
          </div>
          <Saved />
        </Panel>

        <div className="contents xl:block xl:space-y-4">
        <Panel>
          <PanelHeader
            title="Unidades"
            subtitle="Cifras, ejes, pins y exportaciones visibles."
            actions={
              <GroupReset
                onReset={() => {
                  resetUnits()
                  setUnits('metric')
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <div className="divide-y divide-line">
            <Setting
              label="Sistema de unidades"
              description="Afecta a cifras, ejes, pins, tooltips y exportaciones visibles."
              control={
                <Segmented
                  label="Unidades"
                  value={units}
                  onChange={setUnits}
                  options={[
                    { value: 'metric' as const, label: 'Métrico' },
                    { value: 'imperial' as const, label: 'Imperial' },
                  ]}
                />
              }
            />
          </div>
          <Saved />
        </Panel>

        <Panel>
          <PanelHeader
            title="Movimiento"
            subtitle="Intensidad de las transiciones en toda la aplicación."
            actions={
              <GroupReset
                onReset={() => {
                  resetMotion()
                  setMotion('system')
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <div className="divide-y divide-line">
            <Setting
              label="Intensidad del movimiento"
              description="Sistema sigue al SO; Sutil retira desplazamientos; Ninguna desactiva las transiciones. Si el SO pide reducción, no se puede reactivar."
              control={
                <Segmented<MotionPreference>
                  label="Movimiento"
                  value={motion}
                  onChange={setMotion}
                  options={MOTION_PREFERENCES.map((value) => ({
                    value,
                    label: value === 'system' ? 'Sistema' : value === 'subtle' ? 'Sutil' : 'Ninguna',
                  }))}
                />
              }
            />
          </div>
          <Saved />
        </Panel>
        </div>

        <Panel className="xl:col-span-2">
          <PanelHeader
            title="Mapa"
            subtitle="Mapa base, capas, orden y opacidad."
            actions={
              <GroupReset
                onReset={() => {
                  resetBasemap()
                  setBasemap(null)
                  resetLayers()
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <div className="space-y-4">
            <div>
              <div className="label">Mapa base</div>
              <div role="group" aria-label="Mapa base" className="mt-2 grid gap-2 sm:grid-cols-3">
                {BASEMAPS.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    aria-pressed={basemap === option.value}
                    onClick={() => setBasemap(option.value)}
                    className={
                      basemap === option.value
                        ? 'flex min-h-11 flex-col items-start rounded-control border border-accent bg-accent-soft px-3 py-2 text-left'
                        : 'flex min-h-11 flex-col items-start rounded-control border border-line px-3 py-2 text-left hover:border-line-strong'
                    }
                  >
                    <span className="flex items-center gap-1.5 text-label font-semibold text-fg">
                      {option.label}
                      {basemap === option.value ? (
                        <Check aria-hidden className="h-3.5 w-3.5 text-accent" />
                      ) : null}
                    </span>
                    <span className="text-caption text-fg-3">{option.hint}</span>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="label">Capas</div>
              <ul
                aria-label="Capas del mapa"
                className="mt-2 space-y-1 xl:grid xl:grid-cols-3 xl:gap-x-6 xl:space-y-0"
              >
                {[...togglableLayers(LAYER_CATALOG)]
                  .reverse()
                  .map((spec, index, orderedSpecs) => {
                    const pref = layers.layers.find((entry) => entry.id === spec.id)
                    if (!pref) return null
                    const unavailable = spec.id === 'buildings' && basemap === 'topo'
                    return (
                      <li key={spec.id} className="border-b border-line py-3 last:border-0">
                        <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-x-2">
                          <Switch
                            label={spec.label}
                            checked={pref.visible}
                            disabled={unavailable}
                            onChange={(visible) => layers.setVisible(spec.id, visible)}
                          />
                          <span className="min-w-0 text-body text-fg">{spec.label}</span>
                          <div className="flex items-center">
                            <Button
                              size="icon"
                              variant="ghost"
                              disabled={index === 0}
                              aria-label={`Mover ${spec.label} hacia arriba`}
                              onClick={() => layers.move(spec.id, 'up')}
                            >
                              <ArrowUp aria-hidden className="h-3.5 w-3.5" />
                            </Button>
                            <Button
                              size="icon"
                              variant="ghost"
                              disabled={index === orderedSpecs.length - 1}
                              aria-label={`Mover ${spec.label} hacia abajo`}
                              onClick={() => layers.move(spec.id, 'down')}
                            >
                              <ArrowDown aria-hidden className="h-3.5 w-3.5" />
                            </Button>
                          </div>
                        </div>
                        <div className="mt-1 pl-[3.25rem]">
                          <OpacitySlider
                            label={spec.label}
                            value={pref.opacity}
                            onChange={(opacity) => layers.setOpacity(spec.id, opacity)}
                          />
                          {unavailable ? (
                            <p className="mt-1 text-caption text-fg-3">
                              Disponible con Positron u Oscuro.
                            </p>
                          ) : spec.note ? (
                            <p className="mt-1 text-caption text-fg-3">{spec.note}</p>
                          ) : null}
                        </div>
                      </li>
                    )
                  })}
              </ul>
            </div>
          </div>
          <Saved />
        </Panel>

        <Panel>
          <PanelHeader
            title="Gráficas"
            subtitle="Valores iniciales de la estación y de las nuevas vistas."
            actions={
              <GroupReset
                onReset={() => {
                  resetCharts()
                  setChartDefaults({ ...DEFAULT_CHART_DEFAULTS })
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <div className="divide-y divide-line">
            <Setting
              label="Variable inicial"
              description="Se aplica al abrir una estación sin una variable en el enlace."
              control={
                <Segmented<ChartVariable>
                  label="Variable inicial"
                  value={chartDefaults.variable}
                  onChange={(variable) => replaceChart({ variable })}
                  options={CHART_VARIABLES.map((value) => ({
                    value,
                    label: value === 'temperature' ? 'Temperatura' : value === 'precipitation' ? 'Lluvia' : 'Viento',
                  }))}
                />
              }
            />
            <Setting
              label="Ventana inicial"
              description="Se aplica si el enlace no fija una ventana; también en nuevas vistas."
              control={
                <select
                  aria-label="Ventana inicial"
                  value={chartDefaults.hours}
                  onChange={(event) => replaceChart({ hours: Number(event.target.value) as ChartHours })}
                  className="h-11 rounded-control border border-line bg-panel px-3 text-body text-fg focus:border-accent focus:outline-none md:h-9 pointer-coarse:h-11"
                >
                  {CHART_HOURS.map((hours) => (
                    <option key={hours} value={hours}>
                      {hours} h
                    </option>
                  ))}
                </select>
              }
            />
            <Setting
              label="Horizonte inicial"
              description="Se aplica si el enlace no fija un horizonte."
              control={
                <Segmented<ChartHorizon>
                  label="Horizonte inicial"
                  value={chartDefaults.horizon}
                  onChange={(horizon) => replaceChart({ horizon })}
                  options={CHART_HORIZONS.map((value) => ({ value, label: `+${value} h` }))}
                />
              }
            />
            <Setting
              label="Intervalo del modelo"
              description="Muestra el intervalo cuando el modelo lo incluye."
              control={
                <Switch
                  label="Intervalo del modelo"
                  checked={chartDefaults.interval}
                  onChange={(interval) => replaceChart({ interval })}
                />
              }
            />
          </div>
          <Saved />
        </Panel>

        <div className="contents xl:block xl:space-y-4">
        <Panel>
          <PanelHeader
            title="Tablas"
            subtitle="Visibilidad, orden y ancho por tabla."
            actions={
              <GroupReset
                onReset={() => {
                  resetTables()
                  notify('Preferencias restablecidas')
                }}
              />
            }
          />
          <TableGroup tableKey={tableKey} />
          <Saved />
        </Panel>

        <Panel>
          <PanelHeader
            title="Panel personal"
            subtitle="Vistas de Mi panel y su orden."
            actions={
              <Link
                to="/panel"
                className="flex min-h-11 items-center rounded-control px-2 text-label text-accent underline-offset-2 hover:underline"
              >
                Abrir Mi panel
              </Link>
            }
          />
          <div className="space-y-3">
            {widgets.length === 0 ? (
              <p className="text-body text-fg-3">
                No hay vistas. Añade una para empezar tu panel.
              </p>
            ) : (
              <ol aria-label="Vistas del panel" className="space-y-1">
                {widgets.map((widget, index) => (
                  <li key={widget.id} className="flex items-center gap-1 border-b border-line py-1 last:border-0">
                    <span className="min-w-0 flex-1 truncate text-body text-fg">
                      {WIDGET_LABELS[widget.type]}
                    </span>
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Mover ${WIDGET_LABELS[widget.type]} arriba`}
                      disabled={index === 0}
                      onClick={() => setWidgets((current) => moveWidget(current, widget.id, -1))}
                    >
                      <ArrowUp aria-hidden className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Mover ${WIDGET_LABELS[widget.type]} abajo`}
                      disabled={index === widgets.length - 1}
                      onClick={() => setWidgets((current) => moveWidget(current, widget.id, 1))}
                    >
                      <ArrowDown aria-hidden className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Quitar ${WIDGET_LABELS[widget.type]}`}
                      onClick={() =>
                        setWidgets((current) => current.filter((entry) => entry.id !== widget.id))
                      }
                    >
                      <Trash2 aria-hidden className="h-3.5 w-3.5" />
                    </Button>
                  </li>
                ))}
              </ol>
            )}
            <div className="flex flex-wrap gap-2">
              {WIDGET_TYPES.map((type) => (
                <Button
                  key={type}
                  size="sm"
                  disabled={widgets.length >= MAX_WIDGETS}
                  onClick={() =>
                    setWidgets((current) =>
                      current.length >= MAX_WIDGETS
                        ? current
                        : [
                            ...current,
                            {
                              id: createWidgetId(),
                              type,
                              ...(type === 'series' ? { hours: chartDefaults.hours } : {}),
                            },
                          ],
                    )
                  }
                >
                  <Plus aria-hidden className="h-3.5 w-3.5" />
                  {WIDGET_LABELS[type]}
                </Button>
              ))}
            </div>
          </div>
          <Saved />
        </Panel>
        </div>
      </div>

      {toast ? (
        <div className="pointer-events-none fixed right-4 bottom-[calc(var(--nav-h)+var(--safe-bottom)+1rem)] z-50 md:bottom-4">
          <div key={`${toastId}-${toast.id}`}>
            <Toast message={toast.message} onDismiss={() => setToast(null)} />
          </div>
        </div>
      ) : null}
    </div>
  )
}

function moveWidget(
  widgets: DashboardWidget[],
  id: string,
  delta: -1 | 1,
): DashboardWidget[] {
  const from = widgets.findIndex((widget) => widget.id === id)
  const to = from + delta
  if (from < 0 || to < 0 || to >= widgets.length) return widgets
  const next = [...widgets]
  const moved = next[from]
  next[from] = next[to]
  next[to] = moved
  return next
}

function Setting({
  label,
  description,
  control,
}: {
  label: ReactNode
  description?: ReactNode
  control: ReactNode
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 py-3">
      <div className="min-w-0">
        <div className="text-body font-medium text-fg">{label}</div>
        {description ? <p className="text-caption text-fg-3">{description}</p> : null}
      </div>
      <div className="shrink-0">{control}</div>
    </div>
  )
}

function Saved() {
  return <p className="mt-3 text-caption text-fg-3">Se guarda en este navegador.</p>
}

function GroupReset({
  trigger = 'Restablecer grupo',
  question = '¿Restablecer este grupo?',
  onReset,
}: {
  trigger?: string
  question?: string
  onReset: () => void
}) {
  const [confirming, setConfirming] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  /* Cancelling or confirming unmounts the focused button; without this the
     keyboard caret lands on <body> and the next Tab restarts at the top. */
  const wasConfirming = useRef(false)
  useEffect(() => {
    if (wasConfirming.current && !confirming) triggerRef.current?.focus()
    wasConfirming.current = confirming
  }, [confirming])
  if (!confirming) {
    return (
      <Button ref={triggerRef} size="sm" variant="ghost" onClick={() => setConfirming(true)}>
        {trigger}
      </Button>
    )
  }
  return (
    <span className="flex flex-wrap items-center justify-end gap-2">
      <span className="text-caption text-fg-3">{question}</span>
      <Button size="sm" onClick={() => setConfirming(false)}>
        Cancelar
      </Button>
      <Button
        size="sm"
        variant="danger"
        onClick={() => {
          onReset()
          setConfirming(false)
        }}
      >
        Sí, restablecer
      </Button>
    </span>
  )
}

function Switch({
  label,
  checked,
  disabled = false,
  onChange,
}: {
  label: string
  checked: boolean
  disabled?: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      data-state={checked ? 'on' : 'off'}
      onClick={() => onChange(!checked)}
      className="inline-flex h-11 w-11 shrink-0 items-center justify-center disabled:opacity-40"
    >
      <span
        aria-hidden
        className={
          checked
            ? 'relative inline-flex h-6 w-10 items-center rounded-full bg-accent px-1'
            : 'relative inline-flex h-6 w-10 items-center rounded-full bg-panel-2 px-1 ring-1 ring-line-strong ring-inset'
        }
      >
        <span
          className={
            checked
              ? 'layer-thumb h-4 w-4 rounded-full bg-accent-fg'
              : 'layer-thumb h-4 w-4 rounded-full bg-fg-3'
          }
        />
        {checked ? (
          <Check className="layer-check absolute right-1.5 h-3 w-3 text-accent-fg" />
        ) : null}
      </span>
    </button>
  )
}

function OpacitySlider({
  label,
  value,
  onChange,
}: {
  label: string
  value: number
  onChange: (value: number) => void
}) {
  const id = useId()
  const percent = Math.round(value * 100)
  return (
    <span className="flex items-center gap-2">
      <label htmlFor={id} className="sr-only">
        Opacidad de {label}
      </label>
      <input
        id={id}
        type="range"
        min={0}
        max={100}
        step={5}
        value={percent}
        onChange={(event) => onChange(Number(event.target.value) / 100)}
        className="h-11 w-24 accent-[var(--accent)] md:h-4 pointer-coarse:h-11"
      />
      <span className="nums w-10 text-right text-label text-fg-3">{percent} %</span>
    </span>
  )
}

function TableGroup({ tableKey }: { tableKey: number }) {
  const [tableId, setTableId] = useState(SETTINGS_TABLES[0].id)
  const table = SETTINGS_TABLES.find((entry) => entry.id === tableId) ?? SETTINGS_TABLES[0]
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor="settings-table" className="text-label text-fg-2">
          Tabla
        </label>
        <select
          id="settings-table"
          value={tableId}
          onChange={(event) => setTableId(event.target.value)}
          className="h-11 min-w-0 flex-1 rounded-control border border-line bg-panel px-3 text-body text-fg focus:border-accent focus:outline-none md:h-9 pointer-coarse:h-11"
        >
          {SETTINGS_TABLES.map((entry) => (
            <option key={entry.id} value={entry.id}>
              {entry.label}
            </option>
          ))}
        </select>
      </div>
      <TableEditor key={`${table.id}:${tableKey}`} table={table} />
    </div>
  )
}

function TableEditor({ table }: { table: SettingsTable }) {
  const columns = useTableColumns(table.id, table.columns)
  return (
    <div className="flex flex-wrap items-center gap-3">
      <TableColumnsMenu
        columns={columns.columns}
        onToggle={columns.toggle}
        onMove={columns.move}
        onResize={columns.resize}
        onReset={columns.reset}
      />
      <span className="text-caption text-fg-3">
        Visibilidad, orden y ancho de la tabla seleccionada.
      </span>
    </div>
  )
}
