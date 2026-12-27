import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

/**
 * Guards the anti-vibe-code contract in `DESIGN.md` & `docs/app-rethink.md` §3.
 *
 * The design system is only real if it cannot silently regress, so this test
 * reads the token sheet, HTML shell, and every shipped component/feature source
 * and fails on the generated look: gradients, glows, oversized type, stacked
 * shadows, layout animations, and ad-hoc number formatting.
 */
const ROOT = process.cwd()
const CSS_PATH = path.join(ROOT, 'src/styles/index.css')

/** The only allowed type steps, in px (§2). */
const TYPE_STEPS = [12, 13, 14, 16, 20, 22, 32]
/** The display role is the single protagonist ceiling (32 px). */
const TYPE_CEILING = 32
const RADIUS_CEILING = 6

const BANNED: { pattern: RegExp; why: string }[] = [
  { pattern: /\bbg-gradient-to-/, why: 'gradients' },
  { pattern: /\bbackdrop-blur\b/, why: 'blurred overlays' },
  { pattern: /\bdrop-shadow\b/, why: 'glows/drop shadows' },
  { pattern: /\bshadow-(sm|md|lg|xl|2xl)\b/, why: 'one shadow token (`shadow-ui`)' },
  { pattern: /\brounded-(sm|md|lg|xl|2xl|3xl)\b/, why: 'use rounded-chip/-control/-panel' },
  { pattern: /\btext-(xl|2xl|3xl|4xl|5xl|6xl|7xl|8xl|9xl)\b/, why: 'display type is banned' },
  { pattern: /text-\[[^\]]*px\]/, why: 'use a step of the type scale' },
  { pattern: /\btransition-all\b/, why: 'animate specific properties only' },
  { pattern: /\banimate-pulse\b/, why: 'use the reduced-motion-gated shimmer' },
]

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((entry) => {
    const full = path.join(dir, entry)
    if (statSync(full).isDirectory()) return sourceFiles(full)
    return /\.tsx?$/.test(entry) && !entry.includes('.test.') ? [full] : []
  })
}

/** Token declarations of one `@theme` namespace, in px. */
function tokensInPx(css: string, prefix: string): { name: string; px: number }[] {
  /* `[a-z0-9]+` (no hyphens) skips the `--line-height`/`--letter-spacing`
     sub-tokens, which carry rem values of their own. */
  const pattern = new RegExp(`--${prefix}-([a-z0-9]+):\\s*([\\d.]+)(rem|px);`, 'g')
  return [...css.matchAll(pattern)].map(([, name, raw, unit]) => ({
    name,
    px: unit === 'rem' ? Number(raw) * 16 : Number(raw),
  }))
}

describe('design tokens', () => {
  const css = readFileSync(CSS_PATH, 'utf8')

  it('declares the seven-role type scale and nothing above the display step', () => {
    const sizes = tokensInPx(css, 'text')
    expect(sizes.length).toBeGreaterThanOrEqual(7)
    for (const token of sizes) {
      expect(token.px, `--text-${token.name} is above the 32 px ceiling`).toBeLessThanOrEqual(
        TYPE_CEILING,
      )
      expect(TYPE_STEPS, `--text-${token.name} is off the type scale`).toContain(token.px)
    }
    /* The old scale is gone; only the documented `title` bridge for the map
       and chart worktrees may remain. */
    for (const removed of ['badge', 'value', 'lead', 'page', 'hero']) {
      expect(css, `--text-${removed} must not survive`).not.toContain(`--text-${removed}:`)
    }
  })

  it('keeps every radius at 6 px or below', () => {
    for (const token of tokensInPx(css, 'radius')) {
      expect(token.px, `--radius-${token.name} is above 6 px`).toBeLessThanOrEqual(RADIUS_CEILING)
    }
  })

  it('defines the single shadow scale, motion ladder and reduced-motion gate', () => {
    for (const required of [
      '--shadow:',
      '--shadow-sheet:',
      '--shadow-window:',
      '--motion-fast:',
      '--motion-base:',
      '--motion-slow:',
      '--motion-chart:',
      '--motion-map:',
      '--motion-field:',
      '--ease-ui:',
      '--ease-exit:',
      '--ease-linear:',
      '--nav-h:',
      '--safe-bottom:',
      'prefers-reduced-motion: reduce',
      'data-motion',
      '@starting-style',
    ]) {
      expect(css, `${required} missing from index.css`).toContain(required)
    }
    /* Motion never animates layout or every property at once. */
    expect(css).not.toMatch(/transition:\s*all\s*;/)
    /* The hairline/sheet/window triad is the whole scale: no fourth shadow token. */
    const shadowTokens = new Set([...css.matchAll(/(--shadow[a-z-]*):/g)].map(([, name]) => name))
    expect([...shadowTokens].sort()).toEqual(['--shadow', '--shadow-sheet', '--shadow-window'])
  })

  it('styles row hover and selection directly on table cells without tr::before column shift', () => {
    /* Blink inserts an anonymous column-0 table cell for `tr::before`, shifting
       every body cell one column right. Hover and selection must live on `td`
       elements and gate `:hover` behind fine pointers so touch never sticks. */
    expect(css, '.row-hover::before causes a Blink 1-column shift').not.toContain('.row-hover::before')
    const rowHoverStart = css.indexOf('tr.row-hover > td')
    expect(rowHoverStart, 'tr.row-hover > td rule missing').toBeGreaterThan(-1)
    const rowHoverBlock = css.slice(rowHoverStart, rowHoverStart + 650)
    expect(rowHoverBlock).toContain('background-color var(--motion-fast)')
    expect(rowHoverBlock).toContain('box-shadow: inset 3px 0 0 var(--accent)')
    expect(rowHoverBlock).toContain('@media (hover: hover) and (pointer: fine)')
    expect(rowHoverBlock).toContain('tr.row-hover:hover > td')
    expect(rowHoverBlock).not.toMatch(/transition:\s*all/)
  })

  it('keeps light and dark tokens in parity', () => {
    const declarations = (selector: string) => {
      const block = css.split(selector)[1] ?? ''
      return new Set(
        [...block.slice(0, block.indexOf('}')).matchAll(/(--[a-z0-9-]+):/g)].map(([, name]) => name),
      )
    }
    const light = declarations(':root {')
    const dark = declarations('.dark {')
    const themeOnly = new Set(['--radius-panel'])
    for (const name of dark) {
      expect(light.has(name) || themeOnly.has(name), `${name} has no light-theme value`).toBe(true)
    }
  })
})

describe('typography', () => {
  const css = readFileSync(CSS_PATH, 'utf8')
  const html = readFileSync(path.join(ROOT, 'index.html'), 'utf8')

  it('wires Bricolage Grotesque, Source Sans 3 and Mono with real fallbacks', () => {
    const token = (name: string) => css.match(new RegExp(`--${name}:\\s*([^;]+);`))?.[1] ?? ''
    const sans = token('font-sans')
    const display = token('font-display')
    const mono = token('font-mono')

    expect(sans).toContain("'Source Sans 3'")
    expect(sans).toMatch(/\b(ui-sans-serif|system-ui|sans-serif)\b/)
    /* The display role leads with Bricolage Grotesque, never a second UI sans. */
    expect(display.trimStart().startsWith("'Bricolage Grotesque'")).toBe(true)
    expect(display).toContain("'Source Sans 3'")
    expect(display).toMatch(/\b(ui-sans-serif|system-ui|sans-serif)\b/)
    expect(mono).toContain("'IBM Plex Mono'")
    expect(mono).toMatch(/\b(ui-monospace|monospace)\b/)
    /* Superseded faces must not survive as buttons, dead imports or fallbacks. */
    expect(css).not.toMatch(/Instrument Sans|IBM Plex\s+Sans|Inter|JetBrains|@fontsource/)
  })

  it('declares Bricolage Grotesque as an opsz/wght variable face with the latin range', () => {
    const face = css.match(/@font-face\s*\{[^}]*'Bricolage Grotesque'[^}]*\}/)?.[0] ?? ''
    expect(face, 'Bricolage Grotesque @font-face missing').not.toBe('')
    expect(face).toContain('/fonts/bricolage-grotesque-latin-var.woff2')
    expect(face).toContain("format('woff2-variations')")
    expect(face).toContain('font-display: swap')
    expect(face).toContain('font-weight: 200 800')
    expect(face).toContain('font-optical-sizing: auto')
    expect(face).toContain('U+0000-00FF')
  })

  it('ships every declared face, swaps it in, and never calls a third-party origin', () => {
    const faces = [...css.matchAll(/@font-face\s*\{([^}]*)\}/g)].map(([, body]) => body)
    expect(faces.length).toBeGreaterThanOrEqual(4)
    for (const face of faces) {
      expect(face, 'a face without font-display: swap blocks first paint').toContain(
        'font-display: swap',
      )
      const src = face.match(/url\('([^']+)'\)/)?.[1]
      expect(src, 'a face without a url()').toBeDefined()
      expect(
        existsSync(path.join(ROOT, 'public', src!.replace(/^\//, ''))),
        `${src} is declared but not vendored`,
      ).toBe(true)
    }
    expect(css).not.toMatch(/fonts\.(googleapis|gstatic)\.com/)
    expect(html).not.toMatch(/fonts\.(googleapis|gstatic)\.com/)

    /* Exactly one face above the fold: the sans the shell paints with. */
    const preloads = [...html.matchAll(/<link\b[^>]*\bas="font"[^>]*>/g)].map(([tag]) => tag)
    expect(preloads).toHaveLength(1)
    expect(preloads[0]).toContain('source-sans-3')
  })

  it('declares viewport-fit=cover in index.html for mobile safe-area insets', () => {
    const viewport = html.match(/<meta\b[^>]*name="viewport"[^>]*>/)?.[0] ?? ''
    expect(viewport, 'viewport meta tag missing').not.toBe('')
    expect(viewport).toContain('viewport-fit=cover')
  })
})

/** WCAG 2.1 relative luminance and contrast ratio for two `#rrggbb` colours. */
function luminance(hex: string): number {
  const channels = [1, 3, 5].map((offset) => {
    const value = parseInt(hex.slice(offset, offset + 2), 16) / 255
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
}

function contrast(a: string, b: string): number {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (light + 0.05) / (dark + 0.05)
}

describe('text contrast', () => {
  /* Finding 18: `--fg-3` was #848f9f in light (3.28:1 on the panel, 3.05 on
     the page) and #66707c in dark (3.63 / 3.43). It is the colour of every
     small muted label, hint and chart tick, so those were unreadable in both
     themes. The token is the single source, so the guard lives here. */
  const css = readFileSync(CSS_PATH, 'utf8')
  const hexVars = (selector: string) => {
    const block = css.split(selector)[1]?.slice(0, css.split(selector)[1]?.indexOf('}')) ?? ''
    return new Map(
      [...block.matchAll(/(--[a-z0-9-]+):\s*(#[0-9a-f]{6})\b/gi)].map(([, name, hex]) => [
        name,
        hex.toLowerCase(),
      ]),
    )
  }

  it('keeps body and muted text at 4.5:1 on every surface, in both themes', () => {
    for (const theme of [':root {', '.dark {']) {
      const vars = hexVars(theme)
      for (const text of ['--fg', '--fg-2', '--fg-3']) {
        for (const surface of ['--bg', '--panel', '--panel-2']) {
          const colour = vars.get(text)
          const background = vars.get(surface)
          expect(colour, `${theme} is missing ${text}`).toBeDefined()
          expect(background, `${theme} is missing ${surface}`).toBeDefined()
          expect(
            Math.round(contrast(colour!, background!) * 100) / 100,
            `${theme} ${text} (${colour}) on ${surface} (${background})`,
          ).toBeGreaterThanOrEqual(4.5)
        }
      }
    }
  })

  it('keeps every light and dark accent at 4.5:1 against accent-fg and every surface', () => {
    const themes = [
      {
        label: 'light',
        surfaceSelector: ':root {',
        accents: [
          { name: 'cielo', selector: ':root {' },
          { name: 'oceano', selector: ":root[data-accent='oceano'] {" },
          { name: 'teja', selector: ":root[data-accent='teja'] {" },
        ],
      },
      {
        label: 'dark',
        surfaceSelector: '.dark {',
        accents: [
          { name: 'cielo', selector: '.dark {' },
          { name: 'oceano', selector: ":root.dark[data-accent='oceano'] {" },
          { name: 'teja', selector: ":root.dark[data-accent='teja'] {" },
        ],
      },
    ]

    for (const theme of themes) {
      const surfaces = hexVars(theme.surfaceSelector)
      for (const accent of theme.accents) {
        const pair = hexVars(accent.selector)
        const colour = pair.get('--accent')
        const fg = pair.get('--accent-fg')
        expect(colour, `${theme.label}/${accent.name} missing --accent`).toBeDefined()
        expect(fg, `${theme.label}/${accent.name} missing --accent-fg`).toBeDefined()
        expect(
          Math.round(contrast(colour!, fg!) * 100) / 100,
          `${theme.label}/${accent.name} --accent (${colour}) on --accent-fg (${fg})`,
        ).toBeGreaterThanOrEqual(4.5)
        for (const surface of ['--bg', '--panel', '--panel-2']) {
          const background = surfaces.get(surface)
          expect(background, `${theme.label} missing ${surface}`).toBeDefined()
          expect(
            Math.round(contrast(colour!, background!) * 100) / 100,
            `${theme.label}/${accent.name} --accent (${colour}) on ${surface} (${background})`,
          ).toBeGreaterThanOrEqual(4.5)
        }
      }
    }
  })
})

describe('modal motion (audit 16)', () => {
  /* The station page's climate dialog is the app's first centred modal, so its
     enter animation is pinned here: opacity + a 0.98 scale inside the motion
     ladder, never `transition: all`, never `scale(0)`, and reduced motion keeps
     the fade while dropping the movement. */
  const css = readFileSync(CSS_PATH, 'utf8')
  const keyframes = (name: string) =>
    css.match(new RegExp(`@keyframes ${name} \\{([\\s\\S]*?)\\n\\}`))?.[1] ?? ''

  it('uses the token duration and a real scale, never zero', () => {
    expect(css).toContain('animation: dialog-in var(--motion-slow) var(--ease-ui) both')
    const base = Number(css.match(/--motion-base: (\d+)ms/)?.[1])
    expect(base).toBeGreaterThanOrEqual(120)
    expect(base).toBeLessThanOrEqual(240)

    const dialogIn = keyframes('dialog-in')
    expect(dialogIn).toContain('opacity: 0')
    expect(dialogIn).toContain('scale(0.98)')
    expect(dialogIn).not.toMatch(/scale\(\s*0\s*[,)]/)
    expect(dialogIn).not.toContain('translate')
  })

  it('drops the scale but keeps the fade under reduced motion', () => {
    const fade = keyframes('dialog-fade-in')
    expect(fade).toContain('opacity')
    expect(fade).not.toContain('transform')
    /* The global 0.001 ms gate would collapse the fade together with the scale;
       the override restores the opacity-only animation. */
    expect(css).toMatch(/\.dialog-enter \{\s*animation-name: dialog-fade-in !important;/)
  })
})

describe('one precision per metric', () => {
  /* Finding 17: the row and its expander printed skill as `0,53` and `0,532`,
     and RMSE as 3 dp here and 2 dp in Benchmark. The guard scanned only
     `components/ui` and `components/charts`, so it could not see it. */
  const PANELS = [
    'src/features/system/components/ModelsPanel.tsx',
    'src/features/system/components/BenchmarkPanel.tsx',
    /* The bench tab renders this one through BenchmarkPanel; leaving it out is
       the same blind spot that hid finding 17 (it printed MAE at 2 dp by hand). */
    'src/components/benchmark/MetricsCompare.tsx',
  ]

  it('takes every displayed precision from PRECISION in lib/format', () => {
    for (const relative of PANELS) {
      const code = readFileSync(path.join(ROOT, relative), 'utf8')
      expect(code, `${relative}: must import PRECISION`).toContain('PRECISION')
      /* A digit after the comma is a local precision authority; the same metric
         would then print differently one click (or one tab) away. */
      /* `,?` before the paren: prettier puts a trailing comma in every
         multi-line call, which is exactly how these panels are written —
         without it the guard missed `formatNumber(\n  value,\n  3,\n)`. */
      /* `,?` before the paren: prettier puts a trailing comma in every
         multi-line call, which is exactly how these panels are written —
         without it the guard missed `formatNumber(\n  value,\n  3,\n)`.
         `[^;()]`: stop at the first paren, otherwise a later call's argument
         (`commit.slice(0, 10)`) is read as this call's precision. */
      const local = [...code.matchAll(/format(?:Number|Percent|Signed)\([^;()]{0,120}?,\s*(\d+)\s*,?\s*\)/g)]
      expect(
        local.map(([, digits]) => digits),
        `${relative}: local precision literal, use PRECISION`,
      ).toEqual([])
    }
  })
})

describe('components and features design guardrails', () => {
  const files = [
    ...sourceFiles(path.join(ROOT, 'src/components/ui')),
    ...sourceFiles(path.join(ROOT, 'src/components/spatial')),
    ...sourceFiles(path.join(ROOT, 'src/components/charts')),
    ...sourceFiles(path.join(ROOT, 'src/components/shell')),
    ...sourceFiles(path.join(ROOT, 'src/components/benchmark')),
    ...sourceFiles(path.join(ROOT, 'src/components/map')),
    ...sourceFiles(path.join(ROOT, 'src/features')),
  ]
  /* OpenSky bbox query strings require invariant dot-decimal wire formatting (`-4.2,39.4,...`),
     never locale-formatted display strings. */
  const WIRE_SERIALIZERS = new Set(['src/components/map/aircraft.ts'])

  it('scans the full UI, chart, shell, benchmark, map and feature tree', () => {
    expect(files.length).toBeGreaterThan(50)
  })

  it('contains no banned generated-look utility', () => {
    for (const file of files) {
      const code = readFileSync(file, 'utf8')
      for (const { pattern, why } of BANNED) {
        expect(pattern.test(code), `${path.relative(ROOT, file)}: ${why}`).toBe(false)
      }
    }
  })

  it('formats display numbers through lib/format instead of ad-hoc literals', () => {
    for (const file of files) {
      const rel = path.relative(ROOT, file).split(path.sep).join('/')
      if (WIRE_SERIALIZERS.has(rel)) continue
      const code = readFileSync(file, 'utf8')
      /* `toFixed`/`Intl` in a component or feature means a second precision. */
      expect(/\.toFixed\(/.test(code), `${rel}: .toFixed()`).toBe(false)
      expect(/new Intl\./.test(code), `${rel}: inline Intl`).toBe(false)
    }
  })
})
