// Takes the standard pictures of a running observatory and fails on any browser or shader error.
//
//   node scripts/capture.mjs --out <folder> [--url http://127.0.0.1:4173] [--world 0]
//                            [--size 1600x900] [--timeout 600] [--only planet,limb]
//
// The page must already be served and its /api and /ws must reach a world-server.
import { mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const { chromium } = createRequire(import.meta.url)('playwright')

const { values } = parseArgs({
  options: {
    out: { type: 'string', default: 'shots' },
    url: { type: 'string', default: 'http://127.0.0.1:4173' },
    world: { type: 'string', default: '0' },
    size: { type: 'string', default: '1600x900' },
    timeout: { type: 'string', default: '600' },
    only: { type: 'string', default: '' },
  },
})
const [width, height] = values.size.split('x').map(Number)
const timeout = Number(values.timeout) * 1000
const only = values.only ? values.only.split(',') : null
const out = resolve(values.out)
mkdirSync(out, { recursive: true })

const problems = []
const driverNotes = new Set()
// The software rasteriser reports that a screenshot read the picture back. It is no fault of the page.
const DRIVER_NOTE = /GL Driver Message .*Performance.*GPU stall due to ReadPixels/

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
})
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 })
page.setDefaultTimeout(timeout)
page.on('console', (m) => {
  const text = m.text()
  if (DRIVER_NOTE.test(text)) driverNotes.add(text.replace(/^.*GL Driver Message/, 'GL Driver Message'))
  else if (m.type() === 'error' || m.type() === 'warning') problems.push(`console ${m.type()}: ${text}`)
})
page.on('pageerror', (e) => problems.push(`page error: ${e.stack ?? e}`))
page.on('requestfailed', (r) => {
  const why = r.failure()?.errorText ?? ''
  // Moving on cancels requests that are no longer needed.
  if (why !== 'net::ERR_ABORTED') problems.push(`request failed: ${r.url()} ${why}`)
})
page.on('response', (r) => { if (r.status() >= 400) problems.push(`status ${r.status()}: ${r.url()}`) })

const started = Date.now()
const clock = () => `${((Date.now() - started) / 1000).toFixed(1)} s`
const settle = () => page.waitForFunction(
  () => window.observatory?.settled && window.observatory.census, null, { polling: 250 })
const run = (code, arg) => page.evaluate(`(async (arg) => { const app = window.observatory; ${code} })(${JSON.stringify(arg ?? null)})`)

async function shot(name, code, arg, before = '') {
  if (only && !only.includes(name)) return
  await run(code, arg)
  await page.waitForTimeout(300)
  await settle()
  if (before) await run(before)
  await page.waitForTimeout(300)
  const path = join(out, `${name}.png`)
  await page.screenshot({ path })
  const tick = await page.evaluate(() => document.querySelector('.masthead')?.innerText.match(/Tick\s+([\d,]+)/)?.[1] ?? '?')
  console.log(`${path}  tick ${tick}  ${clock()}`)
}

try {
  await page.goto(`${values.url}/?world=${values.world}&pixels=1`, { waitUntil: 'load' })
  await settle()
  console.log(`ready ${clock()}`)
  const fault = await page.evaluate(() => document.querySelector('canvas')?.getContext('webgl2')?.getError() ?? -1)
  if (fault !== 0) problems.push(`WebGL error ${fault}`)

  await shot('planet', `app.go('planet', true)`)
  await shot('limb', `app.go('terminator', true)`)
  const beds = await run('return app.scenes.map((s) => ({ cell: s.cell, creatures: s.creatures.length }))')
  if (beds.length === 0) problems.push('no populated sea bed in the streamed world')
  else await shot('seabed', 'app.visit(arg, true)', beds[0].cell)

  const bodies = await run('return app.differentBodies(3).map((c) => ({ id: String(c.id), nodes: c.parents.length }))')
  if (bodies.length < 3) problems.push(`only ${bodies.length} different body plans in the streamed world`)
  for (const [i, b] of bodies.entries()) {
    console.log(`body plan ${i + 1}: organism ${b.id}, ${b.nodes} nodes`)
    await shot(`body-${i + 1}`, 'app.select(BigInt(arg), true)', b.id)
  }
  if (bodies.length > 0) {
    // The card waits for the server's own record of the organism.
    await shot('card', 'app.select(BigInt(arg), true)', bodies[0].id, 'await app.hud.card.loaded')
  }
} catch (e) {
  problems.push(`stopped after ${clock()}: ${e.message}`)
}
await browser.close()

for (const n of driverNotes) console.log(`note: ${n}`)
if (problems.length > 0) {
  console.error(`${problems.length} problem(s):`)
  for (const p of problems) console.error(`  ${p}`)
  process.exit(1)
}
console.log('no console, page, request or shader errors')
