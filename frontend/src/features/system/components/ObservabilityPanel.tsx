import { useMemo, useState } from 'react'

import { useWeatherQuality } from '@/api/queries'
import { Panel, PanelHeader } from '@/components/ui/Panel'
import { Segmented } from '@/components/ui/Segmented'
import { CalibrationReliabilityChart } from '@/features/system/components/CalibrationReliabilityChart'
import { ConformalCoverageCard } from '@/features/system/components/ConformalCoverageCard'
import { DataQualityMeter } from '@/features/system/components/DataQualityMeter'
import { DiurnalErrorChart } from '@/features/system/components/DiurnalErrorChart'
import { FeatureDriftChart } from '@/features/system/components/FeatureDriftChart'
import { PipelineDag } from '@/features/system/components/PipelineDag'
import { SectionCustomizer } from '@/features/system/components/SectionCustomizer'
import { ServiceSloPanel } from '@/features/system/components/ServiceSloPanel'
import {
  diagnosticCandidate,
  slotCandidates,
  type ModelTarget,
} from '@/features/system/lib/model-utils'
import { useSectionPrefs, type SectionDefinition } from '@/features/system/lib/view-prefs'
import {
  BENCHMARK_HORIZONS,
  useModels,
  useModelsDrift,
  useModelsFull,
  useModelsShadow,
  useModelsVerification,
  useServiceMetrics,
} from '@/features/system/queries'
import { cn } from '@/lib/cn'
import { EMPTY, formatInteger, formatNumber, formatSigned, isNum, PRECISION } from '@/lib/format'

type ObservabilitySectionId = 'pipeline' | 'calibracion' | 'deriva' | 'servicio'

const OBSERVABILITY_SECTIONS: readonly SectionDefinition<ObservabilitySectionId>[] = [
  { id: 'pipeline', label: 'Flujo de datos', defaultVisible: true },
  { id: 'calibracion', label: 'Calibración e intervalos', defaultVisible: true },
  { id: 'deriva', label: 'Desviación y horario', defaultVisible: true },
  { id: 'servicio', label: 'Rendimiento y estaciones', defaultVisible: true },
]

const RAIN_BUCKET_LABELS: Record<string, string> = {
  dry: 'Seco (0 mm)',
  light: 'Lluvia débil',
  moderate: 'Lluvia moderada',
  heavy: 'Lluvia fuerte',
}

type SliceView = 'diurnal' | 'rain'

interface ObservabilityPanelProps {
  onOpenArena?: () => void
}

/**
 * Tab 2 (`Observabilidad`):
 * 1. Interactive 7-node Pipeline Lineage DAG
 * 2. Rain Calibration Reliability SVG + 80 % Conformal Coverage & Trend
 * 3. Feature Drift (PSI/KS/Wasserstein) + 24h Diurnal & Rain-Regime Error Slices
 * 4. Compact Service Performance + Draggable 14-Station Data Quality Matrix
 */
export function ObservabilityPanel({ onOpenArena }: ObservabilityPanelProps) {
  const sections = useSectionPrefs('observabilidad', OBSERVABILITY_SECTIONS)
  const modelsQuery = useModels()
  const fullModelsQuery = useModelsFull({ enabled: sections.isVisible('deriva') })
  const qualityQuery = useWeatherQuality(7)
  const metricsQuery = useServiceMetrics()
  const verificationQuery = useModelsVerification(30)
  const shadowQuery = useModelsShadow(50)
  const driftQuery = useModelsDrift()

  const [sliceTarget, setSliceTarget] = useState<ModelTarget>('temperature')
  const [sliceHorizon, setSliceHorizon] = useState<number>(6)
  const [sliceView, setSliceView] = useState<SliceView>('diurnal')

  const slimModels = modelsQuery.data?.models ?? []
  const fullModels = fullModelsQuery.data?.models ?? slimModels

  const selectedModel = useMemo(() => {
    const candidates = slotCandidates(fullModels, sliceTarget, sliceHorizon)
    return diagnosticCandidate(candidates) ?? fullModels.find((m) => m.stage === 'production') ?? null
  }, [fullModels, sliceTarget, sliceHorizon])

  const rainBuckets = selectedModel?.diagnostics.by_rain_bucket ?? []

  return (
    <div className="space-y-4 px-4 sm:px-6">
      <SectionCustomizer
        sections={OBSERVABILITY_SECTIONS}
        visibility={sections.visibility}
        onToggle={sections.toggle}
        onReset={sections.reset}
        isCustomized={sections.isCustomized}
      />

      {sections.isVisible('pipeline') ? (
        <PipelineDag
          models={slimModels}
          quality={qualityQuery.data}
          metrics={metricsQuery.data}
          verification={verificationQuery.data}
          shadow={shadowQuery.data}
          drift={driftQuery.data}
          onOpenArena={onOpenArena}
        />
      ) : null}

      {sections.isVisible('calibracion') ? (
        <div className="grid gap-4 xl:grid-cols-2">
          <CalibrationReliabilityChart models={slimModels} />
          <ConformalCoverageCard models={slimModels} verification={verificationQuery.data} />
        </div>
      ) : null}

      {sections.isVisible('deriva') ? (
        <div className="grid gap-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <Panel flush>
            <PanelHeader
              compact
              title="Desviación de datos"
              subtitle="PSI reciente frente al entrenamiento"
            />
            <div className="p-3.5">
              <FeatureDriftChart
                modelDriftPsi={selectedModel?.diagnostics.drift_psi ?? {}}
                modelDriftDetails={selectedModel?.diagnostics.drift_details}
                liveDrift={driftQuery.data}
              />
            </div>
          </Panel>

          <Panel flush>
            <PanelHeader
              compact
              title="Error por hora del día"
              subtitle={
                sliceTarget === 'temperature'
                  ? 'MAE por hora o lluvia'
                  : 'Brier por hora o lluvia'
              }
              actions={
                <Segmented
                  value={sliceView}
                  onChange={setSliceView}
                  options={[
                    { value: 'diurnal' as const, label: 'Ciclo 24 h' },
                    { value: 'rain' as const, label: 'Por lluvia' },
                  ]}
                  label="Modo de desglose del error"
                />
              }
            />
            <div className="space-y-3 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Segmented
                  value={sliceTarget}
                  onChange={setSliceTarget}
                  options={[
                    { value: 'temperature' as const, label: 'Temperatura' },
                    { value: 'rain' as const, label: 'Lluvia' },
                  ]}
                  label="Objetivo de diagnóstico horario"
                />

                <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Horizonte de diagnóstico">
                  {BENCHMARK_HORIZONS.map((h) => (
                    <button
                      key={h}
                      type="button"
                      aria-pressed={sliceHorizon === h}
                      onClick={() => setSliceHorizon(h)}
                      className={cn(
                        'nums inline-flex min-h-9 items-center justify-center rounded-control border px-2 py-1 text-caption transition-colors sm:min-h-0 sm:px-1.5 sm:py-0.5 pointer-coarse:min-h-9',
                        sliceHorizon === h
                          ? 'border-accent/40 bg-accent-soft font-semibold text-accent'
                          : 'border-line bg-panel text-fg-3 hover:text-fg',
                      )}
                    >
                      +{h} h
                    </button>
                  ))}
                </div>
              </div>

              {sliceView === 'diurnal' ? (
                <DiurnalErrorChart
                  slices={selectedModel?.diagnostics.by_hour_of_day ?? []}
                  target={sliceTarget}
                />
              ) : rainBuckets.length > 0 ? (
                <div className="max-sm:overflow-x-auto rounded-control border border-line">
                  <table className="w-full table-fixed border-collapse text-label">
                    <colgroup>
                      <col style={{ width: sliceTarget === 'temperature' ? '38%' : '46%' }} />
                      <col style={{ width: sliceTarget === 'temperature' ? '20%' : '27%' }} />
                      <col style={{ width: sliceTarget === 'temperature' ? '21%' : '27%' }} />
                      {sliceTarget === 'temperature' ? <col style={{ width: '21%' }} /> : null}
                    </colgroup>
                    <thead>
                      <tr className="border-b border-line bg-panel-2/40">
                        <th scope="col" className="label truncate px-2 py-1.5 text-left font-normal">
                          Régimen
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          Muestras
                        </th>
                        <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                          {sliceTarget === 'rain' ? 'Brier' : 'MAE (°C)'}
                        </th>
                        {sliceTarget === 'temperature' ? (
                          <th scope="col" className="label truncate px-2 py-1.5 text-right font-normal">
                            Sesgo (°C)
                          </th>
                        ) : null}
                      </tr>
                    </thead>
                    <tbody>
                      {rainBuckets.map((bucket) => {
                        const regimeLabel =
                          RAIN_BUCKET_LABELS[bucket.label.toLowerCase()] ?? bucket.label
                        return (
                          <tr
                            key={bucket.label}
                            className="border-b border-line/60 last:border-0"
                          >
                            <td className="truncate px-2 py-1.5 font-medium text-fg" title={regimeLabel}>
                              {regimeLabel}
                            </td>
                            <td className="nums truncate px-2 py-1.5 text-right text-fg-3">
                              {formatInteger(bucket.n)}
                            </td>
                            <td className="nums truncate px-2 py-1.5 text-right text-fg">
                              {sliceTarget === 'rain'
                                ? formatNumber(bucket.brier, PRECISION.error)
                                : formatNumber(bucket.mae, PRECISION.error)}
                            </td>
                            {sliceTarget === 'temperature' ? (
                              <td className="nums truncate px-2 py-1.5 text-right text-fg-2">
                                {isNum(bucket.bias)
                                  ? formatSigned(bucket.bias, PRECISION.error)
                                  : EMPTY}
                              </td>
                            ) : null}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="rounded-control border border-line bg-panel-2/30 px-3 py-3 text-label text-fg-3">
                  Sin desglose por lluvia.
                </p>
              )}
            </div>
          </Panel>
        </div>
      ) : null}

      {sections.isVisible('servicio') ? (
        <div className="space-y-4">
          <ServiceSloPanel />
          <DataQualityMeter />
        </div>
      ) : null}
    </div>
  )
}
