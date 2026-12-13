import type { RegistryModel } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { formatNumber, PRECISION } from '@/lib/format'
import { driftLabel, driftTone, modelDriftPsi } from '@/lib/models'

/** Contract 3 drift badge: an absent state (`—`) when the registry has no PSI. */
export function DriftBadge({ model }: { model: RegistryModel }) {
  const psi = modelDriftPsi(model)
  const label = driftLabel(psi)
  if (psi === null || label === null) {
    return (
      <span className="nums text-fg-3" title="Sin diagnóstico de deriva en el registro">
        —
      </span>
    )
  }
  return (
    <Badge
      tone={driftTone(psi)}
      title={
        `PSI máx. ${formatNumber(psi, PRECISION.skill)} — mide cuánto cambió la distribución de una ` +
        'entrada entre entrenamiento y test, no la calidad del modelo. La señal accionable es ' +
        'Skill ≤ 0 (el modelo no supera a su referencia).'
      }
    >
      {label}
    </Badge>
  )
}
