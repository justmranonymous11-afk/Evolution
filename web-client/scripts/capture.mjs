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
import { LAND } from './land.mjs'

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
/** A software rasteriser takes seconds for a full frame, so loading and settling happen on a small one. */
const SMALL = { width: Math.round(width / 5), height: Math.round(height / 5) }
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
const page = await browser.newPage({ viewport: SMALL, deviceScaleFactor: 1 })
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

/** Change the size of the page and wait for the first picture in it. */
const resize = async (size) => {
  await page.setViewportSize(size)
  await page.waitForFunction((w) => document.getElementById('scene').width === w, size.width, { polling: 250 })
}

/** Do `code`, wait for the picture to come to rest, then `before`, then take it. */
async function shot(name, code, arg, before = '') {
  if (only && !only.includes(name)) return
  await resize(SMALL)
  await run(code, arg)
  await page.waitForTimeout(300)
  await settle()
  await resize({ width, height })
  await settle()
  if (before) await run(before)
  await page.waitForTimeout(300)
  const id = await page.evaluate(() => String(window.observatory.selected ?? ''))
  if (id && !(await run('return app.shows(BigInt(arg))', id))) problems.push(`${name}: organism ${id} is not in the picture`)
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
  // Where a click on land leads, from the overview.
  if (!only || only.includes('land')) {
    await resize(SMALL)
    await run(`app.go('planet', true)`)
    await page.waitForTimeout(300)
    await settle()
    if (await run(LAND)) await shot('land', `const p = (() => { ${LAND} })(); app.click(p.x, p.y)`)
    else console.log('note: no land without organisms in sight, no picture of it')
  }
  const beds = await run('return app.bedScenes.map((s) => ({ cell: s.cell, creatures: s.creatures.length }))')
  if (beds.length === 0) problems.push('no populated sea bed in the streamed world')
  else {
    await shot('seabed', 'app.visit(arg, true)', beds[0].cell)
    const drawn = await run('return app.renderer.creatures.placed.filter((p) => app.shows(p.creature.id)).length')
    console.log(`${drawn} organisms inside the frame of the sea bed picture`)
    if ((!only || only.includes('seabed')) && drawn < 3) problems.push(`seabed: only ${drawn} organisms in the picture`)
  }

  // Organisms die while the pictures are taken, so there are spare candidates, most different first.
  const spare = await run('return app.differentBodies(12).map((c) => ({ id: String(c.id), nodes: c.parents.length }))')
  // Three close-ups, and a fourth body for the card with the server's own record on it.
  for (const name of ['body-1', 'body-2', 'body-3', 'card']) {
    if (only && !only.includes(name)) {
      spare.shift() // so that a picture taken alone shows the same body as in a full run
      continue
    }
    let body = null
    while (!body && spare.length > 0) {
      const b = spare.shift()
      await run('app.select(BigInt(arg), true)', b.id)
      await page.waitForFunction((id) => window.observatory.alive(BigInt(id)) !== null, b.id, { polling: 100 })
      if (await run('return app.alive(BigInt(arg))', b.id)) body = b
      else console.log(`organism ${b.id} died before its picture, trying another body plan`)
    }
    if (!body) {
      problems.push(`no living candidate for ${name}`)
      break
    }
    console.log(`${name}: organism ${body.id}, ${body.nodes} nodes`)
    await shot(name, '', null, 'await app.hud.card.loaded')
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
