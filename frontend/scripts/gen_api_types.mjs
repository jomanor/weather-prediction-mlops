#!/usr/bin/env node
/**
 * `npm run gen:api` — write `src/api/generated.ts` from the committed
 * `backend/openapi.json` snapshot.
 *
 * The snapshot is produced by `python backend/scripts/dump_openapi.py`; both are
 * committed, and CI regenerates the pair and fails on a diff. This file is the
 * only place the OpenAPI document becomes TypeScript: no runtime code, types
 * only, so importing it costs nothing at build time.
 */
import { readFileSync, writeFileSync } from 'node:fs'

import openapiTS, { astToString } from 'openapi-typescript'

const SNAPSHOT = new URL('../../backend/openapi.json', import.meta.url)
const OUTPUT = new URL('../src/api/generated.ts', import.meta.url)

const HEADER = `/**
 * Generated from \`backend/openapi.json\` — do not edit.
 *
 * Regenerate: \`python backend/scripts/dump_openapi.py && npm run gen:api\`.
 * The committed snapshot and this file are checked in CI
 * (\`.github/workflows/ci.yml\` → contract-drift); a backend payload change
 * without both is a failed build.
 */

`

const ast = await openapiTS(JSON.parse(readFileSync(SNAPSHOT, 'utf8')))
writeFileSync(OUTPUT, HEADER + astToString(ast))

console.log(`wrote ${OUTPUT.pathname.replace(`${process.cwd()}/`, '')}`)
