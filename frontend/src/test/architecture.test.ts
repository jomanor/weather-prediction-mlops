import { readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

/**
 * The frontend already separates its layers by folder; this guard makes the
 * boundary enforceable instead of aspirational. `src/app` is the composition
 * root and may import features (the registry exists to do exactly that); shared
 * layers may not reach up into a feature, and one feature may not reach into
 * another — composition happens in `app`.
 *
 * Test files are skipped: they deliberately mount modules from different layers
 * to exercise them together, and a `.test.tsx` under `features/` is not shipped.
 */
const ROOT = process.cwd()
const SRC = path.join(ROOT, 'src')
const FEATURE_IMPORT = /^@\/features(\/|$)/

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((entry) => {
    const full = path.join(dir, entry)
    if (statSync(full).isDirectory()) return sourceFiles(full)
    return /\.tsx?$/.test(entry) && !entry.includes('.test.') ? [full] : []
  })
}

/** Both static and dynamic (`import(...)`) specifiers. */
function importSpecifiers(code: string): string[] {
  const specifiers = new Set<string>()
  for (const match of code.matchAll(/\bfrom\s+['"]([^'"]+)['"]/g)) specifiers.add(match[1])
  for (const match of code.matchAll(/\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)/g)) {
    specifiers.add(match[1])
  }
  return [...specifiers]
}

function relative(file: string): string {
  return path.relative(ROOT, file).split(path.sep).join('/')
}

function featureOf(relativePath: string): string | null {
  return relativePath.match(/^src\/features\/([^/]+)\//)?.[1] ?? null
}

function violations(): string[] {
  const found: string[] = []
  for (const file of sourceFiles(SRC)) {
    const rel = relative(file)
    const owner = featureOf(rel)
    for (const specifier of importSpecifiers(readFileSync(file, 'utf8'))) {
      const importsFeature = FEATURE_IMPORT.test(specifier)
      if (rel.startsWith('src/components/') && importsFeature) {
        found.push(`${rel}: components must not import ${specifier}`)
      }
      if (
        rel.startsWith('src/lib/') &&
        (importsFeature || specifier.startsWith('@/components/'))
      ) {
        found.push(`${rel}: lib must not import ${specifier}`)
      }
      if (rel.startsWith('src/hooks/') && importsFeature) {
        found.push(`${rel}: hooks must not import ${specifier}`)
      }

      const imported = specifier.match(/^@\/features\/([^/]+)/)?.[1]
      if (owner && imported && imported !== owner) {
        found.push(`${rel}: feature "${owner}" must not import ${specifier}`)
      }
    }
  }
  return found
}

describe('layer boundaries', () => {
  it('scans the source tree', () => {
    expect(sourceFiles(SRC).length).toBeGreaterThan(50)
  })

  it('keeps features out of shared layers and stops feature-to-feature imports', () => {
    const found = violations()
    expect(found, `\n${found.join('\n')}\n`).toEqual([])
  })
})
