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
      column('name', 'Estación', 156),
      column('temperature', 'Temp', 80),
      column('wind', 'Viento', 110, { wideOnly: true }),
      column('age', 'Datos', 88),
    ],
  },
  {
    id: 'modelos',
    label: 'Modelos',
    columns: [
      column('model', 'Modelo', 150),
      column('target', 'Objetivo', 96),
      column('horizon', 'Horizonte', 90),
      column('rmse', 'RMSE', 76),
      column('mae', 'MAE', 76),
      column('r2', 'R²', 68),
      column('skill', 'Skill', 80),
      column('coverage', 'Cobertura', 90),
      column('drift', 'Deriva', 80),
      column('trained', 'Entrenado', 110),
      column('stage', 'Etapa', 96),
    ],
  },
  {
    id: 'benchmark',
    label: 'Benchmark',
    columns: [
      column('city', 'Estación', 94),
      column('gbt', 'GBT', 90),
      column('aemet', 'AEMET', 90),
      column('n', 'N', 60),
    ],
  },
  {
    id: 'whatif-ciudad-temp',
    label: 'Qué pasaría · ciudades · temperatura',
    columns: [
      column('city', 'Ciudad', 132),
      column('n', 'N', 60),
      column('mae', 'MAE', 76),
      column('rmse', 'RMSE', 76),
      column('bias', 'Sesgo', 76),
    ],
  },
  {
    id: 'whatif-ciudad-rain',
    label: 'Qué pasaría · ciudades · lluvia',
    columns: [column('city', 'Ciudad', 132), column('n', 'N', 60), column('brier', 'Brier', 76)],
  },
  {
    id: 'whatif-candidatos-temp',
    label: 'Qué pasaría · candidatos · temperatura',
    columns: [
      column('model', 'Modelo', 150),
      column('stage', 'Etapa', 96),
      column('skill', 'Skill', 80),
      column('reference', 'Referencia', 100),
      column('mae', 'MAE', 76),
      column('auc', 'AUC ROC', 80),
      column('drift', 'Deriva', 80),
      column('trained', 'Entrenado', 110),
    ],
  },
  {
    id: 'whatif-candidatos-rain',
    label: 'Qué pasaría · candidatos · lluvia',
    columns: [
      column('model', 'Modelo', 150),
      column('stage', 'Etapa', 96),
      column('skill', 'Skill', 80),
      column('reference', 'Referencia', 100),
      column('brier', 'Brier', 76),
      column('auc', 'AUC ROC', 80),
      column('drift', 'Deriva', 80),
      column('trained', 'Entrenado', 110),
    ],
  },
]

/** Every storage key the table editor owns, for "Restablecer todo". */
export function tableStorageKeys(): string[] {
  return SETTINGS_TABLES.map((table) => `meteoml.table.${table.id}.v1`)
}
