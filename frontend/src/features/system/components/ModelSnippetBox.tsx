import { Check, Copy, Terminal } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Segmented } from '@/components/ui/Segmented'
import { buildPromoteCliCommand } from '@/features/system/lib/promotion-gates'
import type { SystemModel } from '@/features/system/queries'

type SnippetTab = 'curl' | 'cli' | 'json'

const SNIPPET_TABS: ReadonlyArray<{ value: SnippetTab; label: string }> = [
  { value: 'curl', label: 'cURL' },
  { value: 'cli', label: 'CLI Promoción' },
  { value: 'json', label: 'JSON' },
]

function copyToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    return navigator.clipboard
      .writeText(text)
      .then(() => true)
      .catch(() => fallbackCopy(text))
  }
  return Promise.resolve(fallbackCopy(text))
}

function fallbackCopy(text: string): boolean {
  if (typeof document === 'undefined') return false
  try {
    const textarea = document.createElement('textarea')
    textarea.value = text
    textarea.setAttribute('readonly', '')
    textarea.style.position = 'fixed'
    textarea.style.opacity = '0'
    document.body.appendChild(textarea)
    textarea.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(textarea)
    return ok
  } catch {
    return false
  }
}

interface ModelSnippetBoxProps {
  model: SystemModel
}

/**
 * Compact copyable `cURL` / `CLI Promoción` / `JSON` snippet box embedded in
 * `ModelCardDetail`. Always generates real payloads from the selected artefact.
 */
export function ModelSnippetBox({ model }: ModelSnippetBoxProps) {
  const [tab, setTab] = useState<SnippetTab>('curl')
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current)
    }
  }, [])

  const snippet = useMemo(() => {
    const origin =
      typeof window !== 'undefined' && window.location?.origin
        ? window.location.origin
        : 'http://127.0.0.1:8000'
    const horizon = model.horizon_hours > 0 ? model.horizon_hours : 1

    if (tab === 'curl') {
      return [
        `curl -s "${origin}/api/v1/predictions/latest?horizon=${horizon}" \\`,
        `  | jq '.predictions[] | select(.city == "Madrid") | {city, predicted_temperature, temp_lower, temp_upper, predicted_rain}'`,
      ].join('\n')
    }
    if (tab === 'cli') {
      return buildPromoteCliCommand(model)
    }
    return JSON.stringify(
      {
        name: model.name,
        version: model.version,
        stage: model.stage,
        model_type: model.model_type ?? null,
        artifact_format: model.artifact_format ?? null,
        artifact_sha256: model.lineage?.artifact_sha256 ?? null,
        feature_schema_hash: model.lineage?.feature_schema_hash ?? null,
        git_sha: model.lineage?.git_sha ?? model.commit ?? null,
      },
      null,
      2,
    )
  }, [model, tab])

  const handleCopy = useCallback(async () => {
    const ok = await copyToClipboard(snippet)
    if (!ok) return
    setCopied(true)
    if (timerRef.current !== null) window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => setCopied(false), 2000)
  }, [snippet])

  return (
    <section
      aria-label="Comandos y metadatos del artefacto"
      className="rounded-control border border-line bg-panel"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-panel-2/40 px-3 py-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-caption font-semibold text-fg-2">
            <Terminal aria-hidden="true" className="h-3 w-3 text-fg-3" />
            Integración rápida
          </span>
          <Segmented
            value={tab}
            onChange={(value) => {
              setTab(value)
              setCopied(false)
            }}
            options={SNIPPET_TABS}
            label="Formato de fragmento"
          />
        </div>

        <button
          type="button"
          onClick={handleCopy}
          aria-label="Copiar fragmento"
          className="inline-flex h-7 w-22 items-center justify-center gap-1 rounded-control border border-line bg-panel px-2 text-caption font-medium text-fg-2 transition-colors hover:border-line-strong hover:text-fg focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent pointer-coarse:min-h-11"
        >
          {copied ? (
            <>
              <Check aria-hidden="true" className="h-3 w-3 text-ok" />
              <span className="text-ok">Copiado</span>
            </>
          ) : (
            <>
              <Copy aria-hidden="true" className="h-3 w-3 text-fg-3" />
              <span>Copiar</span>
            </>
          )}
        </button>
      </div>

      <pre className="whitespace-pre-wrap break-all px-3 py-2.5 font-mono text-caption leading-relaxed text-fg-2">
        <code>{snippet}</code>
      </pre>
      <p role="status" aria-live="polite" className="sr-only">
        {copied ? 'Fragmento copiado al portapapeles' : ''}
      </p>
    </section>
  )
}
