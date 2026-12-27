import type { ColumnSpec } from '@/lib/table-columns'

/**
 * The tables Ajustes can edit. Ids match the `useTableColumns` ids the table
 * components use, so a change here is the same stored key the table reads —
 * the editor itself is `TableColumnsMenu`, never a fork.
 *
 * The value formatters are irrelevant to the editor (it only shows labels,
 * order, visibility and width); they exist because `ColumnSpec` is the shared
 * contract.
 */
function column(
  id: string,
  label: string,
  width: number,
  options: { wideOnly?: boolean } = {},
): ColumnSpec<unknown> {
  return { id, label, width, value: () => '', ...options }
}

export interface SettingsTable {
  id: string
  label: string
  columns: readonly ColumnSpec<unknown>[]
}

export const SETTINGS_TABLES: readonly SettingsTable[] = [
  {
    id: 'estaciones',
    label: 'Estaciones',
    columns: [
      column('name', 'Estación', 168),
      column('temperature', 'Temp.', 84),
      column('rain', 'Lluvia prev.', 96, { wideOnly: true }),
      column('wind', 'Viento', 112, { wideOnly: true }),
      column('age', 'Último dato', 104),
    ],
  },
  {
    id: 'modelos',
    label: 'Modelos',
    columns: [
      column('model', 'Modelo', 170),
      column('target', 'Objetivo', 84, { wideOnly: true }),
      column('horizon', 'Plazo', 82, { wideOnly: true }),
      column('rmse', 'RMSE/Brier', 108, { wideOnly: true }),
      column('mae', 'MAE/AUC', 96, { wideOnly: true }),
      column('r2', 'R²/PR', 84, { wideOnly: true }),
      column('skill', 'Skill', 82),
      column('coverage', 'Cob./Prev.', 100, { wideOnly: true }),
      column('drift', 'Deriva', 84, { wideOnly: true }),
      column('trained', 'Entrenado', 100, { wideOnly: true }),
      column('stage', 'Estado', 112),
    ],
  },
  {
    id: 'benchmark',
    label: 'Benchmark · temperatura',
    columns: [
      column('city', 'Estación', 132),
      column('gbt', 'Modelo MAE', 108),
      column('aemet', 'AEMET MAE', 108),
      column('delta', 'Diferencia', 142),
      column('n', 'Muestras', 84),
    ],
  },
  {
    id: 'rain-benchmark',
    label: 'Benchmark · lluvia',
    columns: [
      column('city', 'Estación', 132),
      column('rain_events', 'Episodios', 84),
      column('model_brier', 'Brier modelo', 104),
      column('climatology_brier', 'Brier clima', 104, { wideOnly: true }),
      column('brier_skill', 'Mejora (Skill)', 124),
      column('hit_rate', 'Acierto', 88, { wideOnly: true }),
      column('n', 'Muestras', 78, { wideOnly: true }),
    ],
  },
  {
    id: 'calidad',
    label: 'Calidad de datos por estación',
    columns: [
      column('status', 'Estado', 104),
      column('city', 'Estación', 142),
      column('completeness', 'Datos completos', 144),
      column('null_rate', 'Vacíos', 84, { wideOnly: true }),
      column('max_gap', 'Hueco máx.', 94, { wideOnly: true }),
      column('freshness', 'Último dato', 112),
    ],
  },
]

/** Every storage key the table editor owns, for "Restablecer todo". */
export function tableStorageKeys(): string[] {
  return SETTINGS_TABLES.map((table) => `meteoml.table.${table.id}.v1`)
}
