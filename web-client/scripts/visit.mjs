// One whole visit as a person makes it, with mouse and keyboard, in a real browser against a running server:
// the first minute, the way down, the card, the line behind the body, a watch, keeping it, the question, the log
// and how a number was measured. Leaves a numbered picture of each and list.txt, which says what was not real.
//
//   node scripts/visit.mjs --out <folder> [--url http://127.0.0.1:4173] [--world 0] [--size 1600x900] [--pixels 1]
//                          [--examples] [--plain] [--timeout 900]
//
// Without --examples nothing is intercepted: the page has to be calm and complete with what the server has.
// With --examples the addresses this server does not have are answered from test/fixtures and test/sheets/data,
// and nothing that the page writes reaches the server. Every such picture carries a stamp: it is a picture of the
// page, not of a world.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const { chromium } = createRequire(import.meta.url)('playwright')
const { values } = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:4173' },
    world: { type: 'string', default: '0' },
    size: { type: 'string', default: '1600x900' },
    pixels: { type: 'string', default: '1' },
    examples: { type: 'boolean', default: false },
    /** Without the fine texture of the sea bed, which a software rasteriser needs minutes for. */
    plain: { type: 'boolean', default: false },
    out: { type: 'string' },
    timeout: { type: 'string', default: '900' },
  },
})
if (!values.out) throw new Error('--out is missing')
const out = resolve(values.out)
mkdirSync(out, { recursive: true })
const [width, height] = values.size.split('x').map(Number)
const patience = Number(values.timeout) * 1000
const wait = (ms) => new Promise((done) => setTimeout(done, ms))
/** Resolution of the picture between two pictures that are kept. */
const COARSE = '0.05'

const problems = []
const check = (what, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}${detail === '' ? '' : `: ${detail}`}`)
  if (!ok) problems.push(what)
}

// ---------------------------------------------------------------- answers this server does not have

const read = (path) => JSON.parse(readFileSync(new URL(`../test/${path}.json`, import.meta.url), 'utf8'))
const example = (name) => {
  const { _fixture, answer } = read(`fixtures/observatory/${name}`)
  return { status: _fixture.status, answer }
}
const EXAMPLE_KEY = '211fa1650a6f6237'
const COPY_TICKS = 8192
/** A line of a longer history, moved back by one stored copy: this world has not come as far. */
const history = JSON.parse(JSON.stringify(read('sheets/data/line_continued')), (key, v) =>
  typeof v === 'number' && ['tick', 'birth_tick', 'record_from_tick'].includes(key) ? v - COPY_TICKS : v)
const server = async (path) => (await fetch(`${values.url}/${path}`)).json()
const tickNow = async () => (await server('api/health')).worlds.find(([id]) => String(id) === values.world)[2]
/** The example answers, made to fit the body that was asked for and the tick of the running world. */
const EXAMPLES = [
  ['GET', /^api\/status\/\d+$/, 'status.running', async (a) => {
    const cells = await server(`api/cells/${values.world}`)
    return { ...a, tick: cells.tick, living: cells.total_organisms, record_from_tick: 0 }
  }],
  ['GET', /^api\/about$/, 'about.server'],
  ['GET', /^api\/line\/\d+\/(\d+)$/, null, async (_, [id], query) => {
    const line = history.lines[query.get('follow') ?? 'first']
    const from = Number(query.get('from_step') ?? 0)
    const to = from + Number(query.get('limit') ?? 128)
    const steps = line.steps.map((s, i) => i === 0 ? { ...s, id: Number(id) } : s)
    return { ...line, id: Number(id), tick: await tickNow(), steps: steps.slice(from, to), next_step: to < steps.length ? to : null, end: to < steps.length ? null : line.end }
  }],
  ['GET', /^api\/portrait\/\d+\/(\d+)\/(\d+)$/, 'portrait.awake', async (a, [tick, id]) => history.portraits[`${Number(tick) + COPY_TICKS}/${id}`] ?? { ...a, tick: Number(tick), id: Number(id) }],
  // The server knows who is awake, but not what became of the others: the example is of a dead one.
  ['GET', /^api\/fate\/\d+\/(\d+)$/, 'fate.dead', async (a, [id]) => {
    const now = await tickNow()
    const awake = (await fetch(`${values.url}/api/organism/${values.world}/${id}`)).ok
    return awake ? { ...example('fate.awake').answer, id: Number(id), at_tick: now }
      : { ...a, id: Number(id), at_tick: now, death: { ...a.death, tick: now }, descendants: { ...a.descendants, at_tick: now } }
  }],
  ['GET', /^api\/looks\/\d+$/, 'looks.all'],
  ['GET', /^api\/looks\/\d+\/(\d+)$/, 'looks.place_unseen', async (a, [cell]) => ({ ...a, cell: Number(cell) })],
  ['POST', /^api\/looks$/, 'look.stored', async (a, _, __, body) => ({ ...a, cell: body.cell })],
  ['GET', /^api\/watches\/\d+$/, 'watches.none_moved'],
  // A real body that is awake now, drawn here instead of by the server.
  ['POST', /^api\/watches$/, 'watch.opened', async (a, _, __, body) => {
    const { total } = await server(`api/organisms/${values.world}?limit=1`)
    const index = Math.floor(Math.random() * total)
    const { tick, organisms: [one] } = await server(`api/organisms/${values.world}?limit=1&offset=${index}`)
    const cell = body.cell ?? null
    opened = { ...a, organism: one.id, cell: one.cell, begin_by_tick: tick + 4096, draw: { ...a.draw, tick, candidates: total, index, cell } }
    return opened
  }],
  ['POST', /^api\/watch\/\d+\/answer$/, 'watch.answered_agree', async (a, _, __, body) => ({
    ...a, answer: body.answer, disagree: body.answer === 'moved_by_itself', organism: opened.organism, from_tick: body.from_tick, to_tick: body.from_tick + opened.watch_ticks,
  })],
  ['GET', /^api\/specimens$/, 'collection.two'],
  ['POST', /^api\/specimens$/, 'keep.kept', async (a, _, __, body) => ({ ...a, organism: body.organism, tick: await tickNow(), words: { state: 'waiting', name: body.name ?? null, text: body.text ?? null, signed: body.signed || null } })],
  ['GET', /^api\/question\/\d+$/, 'question.tested'],
  ['GET', /^api\/test\/[\w-]+$/, 'test.paths'],
  ['GET', /^api\/log$/, 'log.newest'],
  ['GET', /^api\/log\/check$/, 'log_check.holds'],
  ['GET', /^api\/since\/\d+$/, 'since.continued'],
  ['GET', /^api\/prepared$/, 'prepared.today'],
]
let opened = null
/** What was answered from the examples since the last picture. */
const used = new Set()
/** Addresses the server itself answered 404 for since the last picture. */
const absent = new Set()
/** Which of the addresses the server has by itself. */
const has = new Map()

async function standIn(context) {
  await context.route('**/api/**', async (route) => {
    const request = route.request()
    const url = new URL(request.url())
    const path = url.pathname.slice(1)
    const method = request.method()
    const found = EXAMPLES.find(([m, address]) => m === method && address.test(path))
    if (!found) return method === 'GET' ? route.continue() : route.abort()
    const [, address, name, change] = found
    if (method === 'GET') {
      if (!has.has(address)) has.set(address, (await fetch(request.url())).status !== 404)
      if (has.get(address)) return route.continue()
    }
    const { status, answer } = name === null ? { status: 200, answer: null } : example(name)
    const made = change ? await change(answer, address.exec(path).slice(1), url.searchParams, request.postDataJSON()) : answer
    used.add(`${method} /${path.replace(/\d+/g, '#')} from ${name ?? 'sheets/data/line_continued'}`)
    return route.fulfill({ status, json: made })
  })
}

// ---------------------------------------------------------------- the browser

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] })
const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 })
if (values.examples) await standIn(context)
await context.addInitScript(({ examples }) => {
  // The page treats a scripted browser as nobody. Here it has to treat it as a person.
  Object.defineProperty(Navigator.prototype, 'webdriver', { get: () => false })
  if (examples) addEventListener('DOMContentLoaded', () => {
    const stamp = document.createElement('p')
    stamp.textContent = 'Test picture: some answers are examples'
    stamp.setAttribute('aria-hidden', 'true')
    stamp.style.cssText = 'position:fixed;top:0;left:0;z-index:99;padding:0 .5rem;font:12px/1.4 Inter,sans-serif;color:#04080b;background:#ffd58a;pointer-events:none;text-shadow:none'
    document.documentElement.append(stamp)
  })
}, { examples: values.examples })
const page = await context.newPage()
page.setDefaultTimeout(patience)
page.on('console', (m) => {
  // The browser reports by itself an address that this server does not have (404) and a body that is not awake any more (409).
  if (/GPU stall due to ReadPixels|Failed to load resource: .*(404|409)/.test(m.text())) return
  if (['error', 'warning'].includes(m.type())) problems.push(`console: ${m.text()}`)
})
page.on('response', (r) => {
  if (r.status() === 404) absent.add(`${r.request().method()} ${new URL(r.url()).pathname.replace(/\d+/g, '#')}`)
})
page.on('pageerror', (e) => problems.push(`page error: ${e.stack ?? e}`))
const run = (code, arg) => page.evaluate(
  `(async (arg) => { const app = window.observatory, shell = window.shell, opening = window.opening; ${code} })(${JSON.stringify(arg ?? null)})`)
const text = (selector) => page.evaluate((s) => [...document.querySelectorAll(s)].filter((e) => e.checkVisibility()).map((e) => e.innerText.replace(/\s+/g, ' ').trim()).join(' | '), selector)

/** Whether the clock of the page runs by itself. */
let real = false
/** Moves the clock of the page, so that a slow machine sees the same as a fast one. */
const play = async (ms, step = 100, stop = null) => {
  for (let t = 0; t < ms; t += step) {
    await (real ? wait(step) : page.clock.fastForward(step))
    if (stop && await run(`return Boolean(${stop})`)) return true
  }
  return stop === null
}
/** Waits for an answer of the world while the clock of the page moves `ms` in every 50 real ones. */
const slowly = async (code, ms = 5) => {
  const end = Date.now() + patience
  while (!(await run(`return Boolean(${code})`))) {
    if (Date.now() > end) throw new Error(`never: ${code}`)
    if (!real) await page.clock.fastForward(ms)
    await wait(50)
  }
}
const list = []
let number = 0
/** Where the answers since the picture before came from. */
function source() {
  if (values.examples) return used.size === 0 ? 'Nothing new was intercepted since the picture before.' : `From the examples: ${[...used].sort().join('; ')}`
  return `Nothing was intercepted.${absent.size === 0 ? '' : ` The server has no answer to: ${[...absent].sort().join('; ')}`}`
}
/** This very moment in the full resolution: drawn again until everything in it is loaded and exposed. */
async function shoot(name, what) {
  // While the clock is held the camera cannot ease after the body it follows, so it is put where it was going.
  const again = 'if (app.nav.following && !app.nav.flying) app.nav.snap = true; app.wake(); app.draw(app.renderer, performance.now())'
  // Nothing moves while the picture is made; afterwards the page has the time that passed.
  const from = Date.now()
  // The clock can only be stopped at a time to come, and a busy page is late.
  let ahead = 2000
  while (real) {
    try {
      await page.clock.pauseAt(await page.evaluate(() => Date.now()) + ahead)
      break
    } catch (e) {
      if (ahead > 30_000) throw e
      ahead *= 2
    }
  }
  // Everything has to be there, first at the coarse resolution, where a frame costs little, then at the full one.
  for (const [pixels, least] of [[COARSE, 4], [values.pixels, 1]]) {
    await run('app.options.pixelRatio = app.settings.pixelRatio = Number(arg)', pixels)
    for (let i = 1; i <= 200; i++) {
      await run(again)
      await wait(200)
      if (i >= least && await run('return app.stage !== null || app.nav.view.distance > 40 || (app.renderer.creatures.complete && !app.window.waiting)')) break
    }
  }
  for (let i = 0; i < 2; i++) {
    await run(`app.renderer.cut(); ${again}`)
    await wait(200)
  }
  const file = `${String(++number).padStart(2, '0')}-${name}.png`
  await page.screenshot({ path: join(out, file) })
  await run('app.options.pixelRatio = app.settings.pixelRatio = Number(arg); app.wake()', COARSE)
  if (real) {
    await page.clock.resume()
    await page.clock.fastForward(Math.max(0, Date.now() - from - ahead))
  }
  list.push(`${file}\n    ${what}\n    ${source()}`)
  used.clear()
  absent.clear()
  writeFileSync(join(out, 'list.txt'), `${head}\n\n${list.join('\n')}\n`)
  console.log(`     picture ${file}`)
}
const head = values.examples
  ? 'TEST PICTURES of one visit. The planet, the bodies and all readings are those of a running server. The addresses named under each picture were answered from the examples.'
  : 'One visit to a running server. Nothing was intercepted. Where the server has no answer the picture shows what the page does then.'
/** What a person reads now, for the log of this run. */
const reads = async (selector = '.sheet:not([hidden])') => console.log(`     "${(await text(selector)).slice(0, 700)}"`)
const beside = 'opening.phase === "beside"'
/**
 * While its clock is held the page cannot measure the speed of the world: it would be many times too fast. So the server's
 * own measurement stands in for it, and without one the page knows none.
 */
const holdSpeed = async () => run('Object.defineProperty(app.clock, "ticksPerSecond", { configurable: true, get: () => arg })',
  await server(`api/status/${values.world}`).then((s) => s.ticks_per_s ?? null, () => null))

// ---------------------------------------------------------------- the visit

try {
  await page.clock.install({ time: new Date() })
  await page.clock.pauseAt(new Date(Date.now() + 1000))
  await page.goto(`${values.url}/?world=${values.world}&pixels=${COARSE}${values.plain ? '&texture=0' : ''}`, { waitUntil: 'load' })
  await slowly('app && opening && app.world.ready && app.census !== null && app.vitals.cells !== null')
  await holdSpeed()
  await slowly('opening.marks.shown', 20)
  const since = (mark) => run('return performance.now() - (opening.marks[arg] ?? NaN)', mark)
  await play(3000 - await since('shown'))
  await shoot('planet', 'The first picture, 3 s after it came: one sentence, one button.')
  await play(9500 - await since('shown'))
  await reads('#sentence')
  await shoot('who-made-it', 'What people did, and what nobody did.')
  await play(15_500 - await since('shown'))
  await reads('#sentence')
  await play(21_000 - await since('shown'))
  await shoot('goes-on', 'The last sentence before the way down.')
  await slowly('document.getElementById("go-down") && !app.window.waiting && app.world.life.newest')
  await page.keyboard.press('Enter')
  for (const [ms, name, what] of [[3500, 'descent-night-edge', 'On the way down.'], [7500, 'descent-water', 'Under the surface.'], [10_500, 'descent-bed', 'The sea bed comes up.'], [12_800, 'descent-bodies', 'The first bodies.']]) {
    await play(ms - await since('down'), 100, beside)
    await shoot(name, what)
  }
  await play(20_000, 100, beside)
  await play(4500)
  await reads('#sentence')
  await shoot('one-body', 'Beside the body: which one it is, how many parts, how long.')
  await play(10_000 - await since('arrived'))
  await reads('#sentence')
  await play(17_000 - await since('arrived'), 100, 'opening.phase === "over"')
  await reads('#sentence')
  await play(33_000 - await since('arrived'), 100, 'opening.phase === "over" || document.getElementById("follow-back")')
  await play(1500)
  await reads('#sentence, #offers')
  await shoot('what-is-behind-it', 'What is behind it, and the ways on.')
  await play(30_000, 250, 'shell.ready')
  // A body can die beside the person. Then the page offers the next one.
  for (let i = 0; i < 4 && await run('return document.getElementById("go-to-another") !== null'); i++) {
    await reads('#sentence, #offers')
    await holdSpeed()
    if (i === 0) await shoot('it-died', 'The body died meanwhile. The page says so and offers the next one.')
    await run('document.getElementById("go-to-another").click()')
    await play(20_000, 100, beside)
    await play(4500)
    await reads('#sentence')
    await play(30_000, 250, 'opening.phase === "over"')
  }
  // From here on the clock runs as it does for a person, so that the page measures the real speed of the world.
  await page.clock.resume()
  real = true
  await run('delete app.clock.ticksPerSecond; app.clock.samples = []')
  await wait(20_000)
  await page.mouse.move(width / 2, height / 2)
  await wait(1000)
  // Read before the picture: that can take longer than the 6 s after which the interface fades.
  check('the page says what a person can do', /Look/.test(await text('#acts')), await text('#acts, #rooms'))
  await shoot('page', 'The whole page, after the first minute.')

  // The card: a click on the body. When it has died meanwhile, on the one nearest to the middle, as a person would.
  const record = 'document.querySelector("#card:not([hidden]) .readings + .readings > div")'
  for (let i = 0; i < 5; i++) {
    const at = await run(`const { clientWidth: w, clientHeight: h } = app.canvas
      const seen = app.placed.filter((p) => p.mesh && app.find(p.creature.id)).map((p) => ({ id: Number(p.creature.id), s: app.screenOf(p.centre) }))
        .filter((p) => p.s && p.s.x > 0.05 * w && p.s.x < 0.6 * w && p.s.y > 0.2 * h && p.s.y < 0.75 * h)
      const far = (p) => p.id === opening.choice.id ? -1 : Math.hypot(p.s.x - w / 3, p.s.y - h / 2)
      const next = document.getElementById('go-to-another')
      if (seen.length === 0) next?.click()
      const s = seen.sort((a, b) => far(a) - far(b))[0]?.s
      return s ? [s.x, s.y] : null`)
    if (!at) {
      await play(15_000)
      continue
    }
    await page.mouse.move(at[0], at[1])
    await play(300)
    await page.mouse.click(at[0], at[1])
    await play(1500)
    await slowly(`${record} || app.hud.card.gone || app.selected === null`)
    if (await run(`return Boolean(${record})`)) break
    console.log(`     instead of a card: "${await text('#card, #sentence')}"`)
    await page.keyboard.press('Escape')
    await play(1000)
  }
  await play(1500)
  await reads('#card')
  check('a ring says which body the card is about, when others lie beside it',
    await run('const c = app.selected === null ? null : app.find(app.selected); return !c || !app.amongOthers(c) || document.querySelector("#marks circle") !== null'))
  await shoot('card', 'The card of the body: what is streamed, and the record of the server.')

  // How a number was measured.
  for (const key of ['="organism_own_speed"', '="organism_drift_speed"', '']) {
    const measured = page.locator(`#card [data-figure${key}]`).first()
    if (await measured.count() === 0) continue
    await measured.click()
    break
  }
  await wait(1500)
  await play(500)
  await reads()
  await shoot('measured', 'How one of its numbers was measured.')
  await page.keyboard.press('Escape')

  // The line behind it.
  await page.click('.card-acts button:has-text("Follow its line back")')
  await wait(2000)
  await play(1500)
  await reads()
  await shoot('line-now', 'The line behind it, at the living body.')
  if (await page.locator('.line-stop').count() > 1) {
    await page.keyboard.down(' ')
    await play(5000, 50, 'document.querySelectorAll(".line-stop")[1]?.hasAttribute("aria-current")')
    await play(1200, 50)
    await shoot('line-running', 'Held: the thread runs back, birth by birth.')
    await play(40_000, 50, 'document.querySelector(".line-stop:is(li:last-child *)")?.hasAttribute("aria-current")')
    await page.keyboard.up(' ')
    await play(1500, 50)
    await reads()
    await shoot('line-end', 'Where the record ends.')
  }
  await page.keyboard.press('Escape')
  await play(1000)

  // Look.
  await page.click('#act-look')
  await wait(3000)
  await reads()
  await shoot('look', 'Look: what a watch is, and why it is asked.')
  // The one that is picked may die before the camera is there; then the sheet says so and one asks again.
  for (let i = 0; i < 5; i++) {
    await page.click('.watch button:has-text("Pick one for me")')
    await page.waitForFunction(() => document.querySelector('.watch')?.dataset.phase === 'watching' || document.querySelector('.watch .state.said'), null, { polling: 200 })
    await wait(4000)
    await reads()
    if (await page.locator('.watch[data-phase="watching"]').count() > 0) break
  }
  check('the watched body is in the picture', await run('return app.followed !== null && (app.shows(app.followed) || document.querySelector(".watch-tell").textContent.includes("wake"))'))
  check('and a ring says which one it is', await run('return !app.shows(app.followed) || document.querySelector("#marks circle") !== null'))
  await shoot('watching', 'The watch: one body, no numbers.')
  await page.waitForFunction(() => document.querySelector('.watch')?.dataset.phase !== 'watching', null, { polling: 500 })
  await reads()
  await shoot('watched', 'What did it do? The person answers first.')
  const water = page.locator('[data-answer="water_carried_it"]')
  if (await water.count() > 0) await water.click()
  await page.click('.watch-rest button.main')
  await page.waitForFunction(() => document.querySelector('.watch')?.dataset.phase === 'done', null, { polling: 200 })
  await wait(1500)
  await reads()
  await shoot('measured-watch', 'What the instrument measured, after the answer.')
  await page.keyboard.press('Escape')

  // Keep the body of the opening, or any other that is in view when it has died.
  await wait(500)
  const kept = await run(`const c = app.hud.bodies.inView[0]; shell.select(app.followed === null && c ? Number(c.id) : Number(app.followed)); return c ? Number(c.id) : null`)
  console.log(`     to keep: ${kept}`)
  await page.waitForSelector('#card:not([hidden])')
  await wait(2000)
  await page.click('#act-keep')
  await wait(2500)
  await reads()
  await shoot('keep', 'Keep: what is stored and what it is for.')
  const name = page.locator('.sheet input').first()
  if (await name.count() > 0) {
    await name.fill('Grey fan')
    await page.click('.sheet button.main')
    await wait(2500)
    await reads()
    await shoot('kept', 'It is in the collection.')
  }
  await page.keyboard.press('Escape')

  await page.click('#rooms button:has-text("Question")')
  await wait(3000)
  await reads()
  await shoot('question', 'The question this world is for.')
  await page.click('#rooms button:has-text("Log")')
  await wait(3000)
  await reads()
  await shoot('log', 'The log: what people and the instrument wrote.')
  await page.keyboard.press('Escape')
  await page.click('#world-readings [data-figure="living"]')
  await wait(2000)
  await reads()
  await shoot('method', 'How the number of the living is counted, and what it does not mean.')
  await page.keyboard.press('Escape')

  // Another day: what the page remembers of this visit is made a day older before it reads it.
  await page.addInitScript(() => {
    const v = JSON.parse(localStorage.getItem('genesis.visit') ?? 'null')
    if (v) localStorage.setItem('genesis.visit', JSON.stringify({ ...v, last: { ...v.last, utc: new Date(Date.parse(v.last.utc) - 26 * 3_600_000).toISOString() } }))
  })
  await page.goto(`${values.url}/?world=${values.world}&pixels=${COARSE}${values.plain ? '&texture=0' : ''}`, { waitUntil: 'load' })
  await page.waitForFunction(() => window.shell?.ready && window.observatory.settled, null, { polling: 200 })
  await wait(5000)
  await reads()
  await shoot('next-visit', 'The next visit begins here. What the page remembers was made 26 hours older for this picture; the ticks and all counts are real.')
} catch (e) {
  problems.push(String(e.stack ?? e))
  await page.screenshot({ path: join(out, 'failed.png') }).catch(() => {})
}
await browser.close()
if (problems.length > 0) {
  console.error(`\n${problems.length} problem(s):\n${problems.join('\n')}`)
  process.exit(1)
}
