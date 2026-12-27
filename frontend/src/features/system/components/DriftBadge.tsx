import type { RegistryModel } from '@/api/schemas'
import { Badge } from '@/components/ui/Badge'
import { formatNumber, PRECISION } from '@/lib/format'
import { driftLabel, driftTone, modelDriftPsi } from '@/lib/models'

/** Contract 3 drift badge: an absent state (`—`) when the registry has no PSI. */
export function DriftBadge({
  model,
}: {
  model: Pick<RegistryModel, 'drift_psi_max' | 'diagnostics'>
}) {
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
      title={`PSI máx. ${formatNumber(psi, PRECISION.skill)}`}
    >
      {label}
    </Badge>
  )
}
