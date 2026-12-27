import type { Metrics } from '@/api/schemas'
import { cn } from '@/lib/cn'
import { EMPTY, PRECISION, formatInteger, formatNumber, formatSigned, isNum } from '@/lib/format'

const ROWS: { key: keyof Omit<Metrics, 'n'>; label: string; hint: string }[] = [
  { key: 'mae', label: 'MAE', hint: 'Error medio · menor es mejor' },
  { key: 'rmse', label: 'RMSE', hint: 'Penaliza fallos grandes · menor es mejor' },
  { key: 'bias', label: 'Sesgo', hint: 'Tendencia a sobrestimar o quedarse corto' },
]

function bestIndex(model: number | null, aemet: number | null): 'model' | 'aemet' | null {
  if (!isNum(model) || !isNum(aemet)) return null
  return Math.abs(model) <= Math.abs(aemet) ? 'model' : 'aemet'
}

export function MetricsCompare({
  model,
  aemet,
  modelLabel = 'Modelo ML',
}: {
  model: Metrics
  aemet: Metrics
  modelLabel?: string
}) {
  return (
    <table className="w-full border-collapse text-label">
      <thead>
        <tr className="border-b border-line">
          <th scope="col" className="label px-3.5 py-1.5 text-left font-normal">
            Métrica
          </th>
          <th scope="col" className="label px-3 py-1.5 text-right font-normal text-model">
            {modelLabel}
          </th>
          <th scope="col" className="label px-3 py-1.5 text-right font-normal text-aemet">
            AEMET
          </th>
          <th
            scope="col"
            title="Modelo ML menos AEMET (negativo favorece al modelo)"
            className="label px-3.5 py-1.5 text-right font-normal"
          >
            Diferencia
          </th>
        </tr>
      </thead>
      <tbody>
        {ROWS.map((row) => {
          const modelValue = model[row.key]
          const aemetValue = aemet[row.key]
          const winner = bestIndex(modelValue, aemetValue)
          const delta =
            isNum(modelValue) && isNum(aemetValue)
              ? row.key === 'bias'
                ? Math.abs(modelValue) - Math.abs(aemetValue)
                : modelValue - aemetValue
              : null
          const deltaClass =
            isNum(delta) && delta < -0.01
              ? 'font-medium text-ok'
              : isNum(delta) && delta > 0.01
                ? 'text-warn'
                : 'text-fg-3'

          return (
            <tr key={row.key} className="border-b border-line/60 last:border-0">
              <td className="px-3.5 py-2">
                <div className="font-medium text-fg-2">{row.label}</div>
                <div className="text-caption text-fg-3">{row.hint}</div>
              </td>
              <td
                className={cn(
                  'nums px-3 py-2 text-right',
                  winner === 'model' ? 'font-semibold text-fg' : 'text-fg-2',
                )}
              >
                {row.key === 'bias'
                  ? formatSigned(modelValue, PRECISION.error)
                  : formatNumber(modelValue, PRECISION.error)}
              </td>
              <td
                className={cn(
                  'nums px-3 py-2 text-right',
                  winner === 'aemet' ? 'font-semibold text-fg' : 'text-fg-2',
                )}
              >
                {row.key === 'bias'
                  ? formatSigned(aemetValue, PRECISION.error)
                  : formatNumber(aemetValue, PRECISION.error)}
              </td>
              <td className={cn('nums px-3.5 py-2 text-right', deltaClass)}>
                {isNum(delta) ? formatSigned(delta, PRECISION.error) : EMPTY}
              </td>
            </tr>
          )
        })}
        <tr>
          <td className="px-3.5 py-2 text-fg-3">Muestras</td>
          <td className="nums px-3 py-2 text-right text-fg-2">{formatInteger(model.n)}</td>
          <td className="nums px-3 py-2 text-right text-fg-2">{formatInteger(aemet.n)}</td>
          <td className="nums px-3.5 py-2 text-right text-fg-3">{EMPTY}</td>
        </tr>
      </tbody>
    </table>
  )
}
