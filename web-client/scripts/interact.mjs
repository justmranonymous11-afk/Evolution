// Works a running observatory with a real mouse and keyboard and fails if it does not answer as it should.
//
//   node scripts/interact.mjs [--url http://127.0.0.1:4173] [--world 0] [--size 1280x720] [--pixels 0.4] [--plain]
//                             [--parts opening,sources,skip,still,empty,mouse,keys,person,old,lost,prepared,layout] [--out <folder>] [--timeout 600]
//
// --pixels is the resolution of the picture only: a software rasteriser needs seconds for a full one.
// --plain works the mouse without the fine texture, which costs a busy machine 20 s at every turn of the wheel.
// The parts about the first minute move the clock of the page by hand, so they say the same on a busy machine.
// With --out they leave pictures there: the first minute as it is on this server.
// The part `lost` writes into the people log of the server: one kept body, one note and one watch.
import { mkdirSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'
import { LAND } from './land.mjs'

const { chromium } = createRequire(import.meta.url)('playwright')
const { values } = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:4173' },
    world: { type: 'string', default: '0' },
    size: { type: 'string', default: '1280x720' },
    pixels: { type: 'string', default: '0.4' },
    plain: { type: 'boolean', default: false },
    parts: { type: 'string', default: 'opening,sources,skip,still,empty,mouse,keys,person,old,lost,prepared,layout' },
    out: { type: 'string', default: '' },
    timeout: { type: 'string', default: '600' },
  },
})
const [width, height] = values.size.split('x').map(Number)
const parts = new Set(values.parts.split(','))
/** Resolution of the picture while only its words and the camera are looked at. */
const COARSE = '0.05'
const out = values.out && resolve(values.out)
if (out) mkdirSync(out, { recursive: true })

const problems = []
const check = (what, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}${detail === '' ? '' : `: ${detail}`}`)
  if (!ok) problems.push(what)
}
const near = (value, wanted, by) => Math.abs(value - wanted) <= by
const wait = (ms) => new Promise((done) => setTimeout(done, ms))

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
})
let page
let run
/** While answers are lost on purpose, which the browser reports by itself. */
let losing = false
/** A page of its own, so that nothing is stored from one part to the next. */
const fresh = async (options = {}) => {
  await page?.context().close()
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1, ...options })
  page = await context.newPage()
  page.setDefaultTimeout(Number(values.timeout) * 1000)
  page.on('console', (m) => {
    // Addresses this server does not have yet answer 404, which the browser reports by itself.
    if (/GPU stall due to ReadPixels|Failed to load resource: .*404/.test(m.text())) return
    if (losing && /Failed to load resource: net::ERR_FAILED/.test(m.text())) return
    if (['error', 'warning'].includes(m.type())) problems.push(`console: ${m.text()}`)
  })
  page.on('pageerror', (e) => problems.push(`page error: ${e.stack ?? e}`))
  run = (code, arg) => page.evaluate(
    `(async (arg) => { const app = window.observatory, shell = window.shell, opening = window.opening; ${code} })(${JSON.stringify(arg ?? null)})`)
}
const settle = () => page.waitForFunction(() => window.observatory?.settled && window.observatory.census, null, { polling: 100 })
const open = async (options) => {
  await page.goto(`${values.url}/?world=${values.world}&${options}`, { waitUntil: 'load' })
  await settle()
}
/** What the camera does, and what it looks at in the middle of the picture. */
const view = () => run(`const v = app.nav.view
  return { dir: v.dir, distance: v.distance, tilt: v.tilt, touches: app.nav.touches, selected: app.selected === null ? null : String(app.selected) }`)
const drawn = async (frames = 1) => {
  const from = await run('app.wake(); return app.frames')
  await page.waitForFunction((n) => window.observatory.frames >= n, from + frames, { polling: 50 })
}
const angle = (a, b) => Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
/** Mean brightness, share of near-white and share of black pixels of the picture without the panels. */
const look = async (shot) => {
  const url = `data:image/png;base64,${(shot ?? await page.screenshot()).toString('base64')}`
  return page.evaluate(async (src) => {
    const img = new Image()
    img.src = src
    await img.decode()
    const c = document.createElement('canvas')
    c.width = 160
    c.height = 90
    const g = c.getContext('2d')
    g.drawImage(img, 0, 0, 160, 90)
    const d = g.getImageData(32, 8, 96, 64).data
    let sum = 0, white = 0, black = 0
    const tiles = new Array(24).fill(0)
    for (let i = 0; i < d.length; i += 4) {
      const v = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]
      sum += v
      if (Math.min(d[i], d[i + 1], d[i + 2]) > 205) white++
      if (v < 6) black++
      const x = (i / 4) % 96, y = Math.floor(i / 4 / 96)
      tiles[Math.floor(y / 16) * 6 + Math.floor(x / 16)] += v / 256
    }
    const n = d.length / 4
    return { mean: sum / n, white: white / n, black: black / n, tiles }
  }, url)
}
/** Page coordinates of a direction from the planet centre, on the ground that `groundAt` finds: land or bed. */
const onScreen = (dir) => run(`const r = app.world.radiusM + app.terrain.ground(arg)
  const s = app.screenOf(arg.map((c) => c * r)); return s && [s.x, s.y]`, dir)

// ---------------------------------------------------------------- the first minute, clock by hand

const fixture = (name) =>
  JSON.parse(readFileSync(new URL(`../test/fixtures/observatory/${name}.json`, import.meta.url), 'utf8')).answer
/** Answers of the examples for addresses this server does not have yet. Such a run is a test of the page, not a picture of a world. */
const stand = (pattern, answer) => page.route(pattern, (route) => route.fulfill({ json: answer }))
const silent = async (...patterns) => {
  for (const p of patterns) await page.route(p, (route) => route.fulfill({ status: 404, body: 'not found' }))
}
const NEW_ADDRESSES = ['**/api/status/*', '**/api/looks/**', '**/api/line/**', '**/api/fate/**', '**/api/prepared', '**/api/series/**']

/** All text a person can see now, and the scale bar. */
const seen = () => run(`
  const shown = (e) => e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && e.getClientRects().length > 0
  const words = []
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    const e = n.parentElement
    const t = n.textContent.trim()
    if (t && !e.closest('script, style, .unseen, #scale, #narration') && shown(e)) words.push(t)
  }
  const bar = document.getElementById('scale-bar').getBoundingClientRect()
  const label = document.getElementById('scale-label')
  return {
    t: performance.now(), said: app.hud.narration.now, words, focus: document.activeElement?.id || document.activeElement?.tagName,
    scale: shown(label) && label.textContent !== '' && bar.width > 20 && bar.left >= 0 && bar.right < innerWidth && bar.bottom <= innerHeight ? label.textContent : null,
    distance: app.nav?.view.distance ?? null, phase: opening?.phase ?? null, shows: Boolean(opening?.choice && app.shows(BigInt(opening.choice.id))),
  }`)
/** Moves the clock of the page and looks after every step; stops when `stop` says so. */
const play = async (ms, step = 100, stop = () => false) => {
  const frames = []
  for (let t = 0; t < ms; t += step) {
    await page.clock.fastForward(step)
    frames.push(await seen())
    if (stop(frames.at(-1))) break
  }
  return frames
}
/** Waits for an answer of the world while the clock of the page moves `ms` in every 50 real ones. */
const slowly = async (code, ms = 5) => {
  const end = Date.now() + Number(values.timeout) * 1000
  while (!(await run(`return Boolean(${code})`))) {
    if (Date.now() > end) throw new Error(`never: ${code}`)
    await page.clock.fastForward(ms)
    await wait(50)
  }
}
/** Until the bodies of the chosen place are streamed, as they are after a minute of reading. */
const bodies = () => slowly('document.getElementById("go-down") && !app.window.waiting && app.world.life.newest')
/** The page up to its first picture. Its clock is held from the start and hardly moves while the world answers. */
const begin = async (options = `pixels=${COARSE}&texture=0`, cells = true) => {
  await page.clock.install({ time: new Date('2026-12-25T12:00:00Z') })
  await page.clock.pauseAt(new Date('2026-12-25T12:00:01Z'))
  await page.goto(`${values.url}/?world=${values.world}&opening=1&${options}`, { waitUntil: 'load' })
  await slowly('app && document.getElementById("notice-text").textContent !== ""')
  const before = await run('return { text: document.getElementById("notice-text").textContent, hidden: getComputedStyle(document.getElementById("scene")).opacity }')
  await slowly(`app.world.ready && app.census !== null${cells ? ' && app.vitals.cells !== null' : ''}`)
  await slowly('opening.marks.shown', 20)
  return before
}
/** The tick of the world as the server says it, past the page and its clock. */
const serverTick = async () => (await (await fetch(`${values.url}/api/health`)).json()).worlds.find(([id]) => String(id) === String(values.world))[2]
/**
 * Lets the clock of the page run like the real one, and the page measure the speed of the world anew. While the clock is
 * held the world seems many times faster than it is, so no picture that shows the speed may be taken before this.
 */
const realTime = async () => {
  await page.clock.resume()
  await run('app.clock.samples = []')
  const [from, t] = [await serverTick(), Date.now()]
  await wait(30_000)
  const says = await run('return app.clock.ticksPerSecond')
  const is = (await serverTick() - from) / ((Date.now() - t) / 1000)
  check('the speed on the page is the speed of the server', says !== null && says < 2 * is + 0.2 && says > is / 2 - 0.2, `${says?.toFixed(1)} and ${is.toFixed(1)} ticks/s`)
}
/** When each sentence appeared, in milliseconds after `mark`. */
const times = (frames, mark) => {
  const said = []
  frames.forEach((f, i) => { if (f.said && f.said !== frames[i - 1]?.said) said.push([Math.round(f.t - mark), f.said]) })
  return said
}
const mark = (name) => run('return opening.marks[arg] ?? null', name)
/** On time: the sentence before it first fades out, which takes 0.3 s. */
const onTime = (t, wanted) => t !== null && t >= wanted - 20 && t <= wanted + 420
const at = (said, words) => said.find(([, s]) => s.startsWith(words))?.[0] ?? null
/** A picture in the asked resolution of this very moment: drawn again until it is loaded and exposed, with the clock held. */
const shoot = async (name) => {
  if (!out) return
  const again = 'app.wake(); app.draw(app.renderer, performance.now())'
  await run('app.pixelsBefore = app.settings.pixelRatio; app.options.pixelRatio = app.settings.pixelRatio = Number(arg)', values.pixels)
  for (let i = 0; i < 200; i++) {
    await run(`${again}`)
    await wait(200)
    if (i > 3 && await run('return app.nav.view.distance > 40 || (app.renderer.creatures.complete && !app.window.waiting)')) break
  }
  for (let i = 0; i < 4; i++) {
    await run(`app.renderer.cut(); ${again}`)
    await wait(200)
  }
  await page.screenshot({ path: join(out, `${name}.png`) })
  await run('app.options.pixelRatio = app.settings.pixelRatio = app.pixelsBefore; app.wake()')
}

async function firstMinute() {
  await fresh()
  // The examples answer for S2 to S4, so that every sentence of the plan is there to be timed.
  await stand('**/api/status/*', fixture('status.running'))
  await stand('**/api/looks/*/*', fixture('looks.place_unseen'))
  await stand('**/api/line/**', { ...fixture('line.record_cut') })
  const before = await begin()
  check('before the first picture: an ink page with one line', before.text === 'Connecting to the world server' && before.hidden === '0', before.text)
  const start = await play(20_500, 100)
  const shown = await mark('shown')
  const said = times(start, shown)
  for (const [words, when] of [['This planet is ', 1500], ['People wrote this planet’s physics', 7000], ['At tick ', 13_000], ['This world goes on whether', 19_000]]) {
    const t = at(said, words)
    check(`"${words.trim()}" at T+${when / 1000} s`, onTime(t, when), t === null ? 'never said' : `${t} ms`)
  }
  check('nothing else is said', said.length === 4, said.map(([, s]) => s).join(' | '))
  const button = await mark('button')
  check('the button at T+2 s, with the focus', near(button - shown, 2000, 150) && start.at(-1).focus === 'go-down', `${Math.round(button - shown)} ms, focus on ${start.at(-1).focus}`)
  check('scale bar in every frame before the descent', start.filter((f) => f.t > shown).every((f) => f.scale), start.at(-1).scale)
  check('no other words before the descent', start.every((f) => f.words.every((w) => ['Go down to a living body', 'Look around on my own', 'Connecting to the world server'].includes(w))))

  await bodies()
  await page.keyboard.press('Enter')
  const way = await play(16_000, 100, (f) => f.phase === 'beside')
  const [down, arrived] = [await mark('down'), await mark('arrived')]
  check('one move of 14 s', near(arrived - down, 14_000, 200), `${Math.round(arrived - down)} ms`)
  check('scale bar in every frame of the descent', way.every((f) => f.scale), [...new Set(way.map((f) => f.scale))].join(', '))
  check('no words during the descent', way.every((f) => f.words.length === 0 && f.said === null), way.flatMap((f) => f.words)[0] ?? '')
  const logs = way.map((f) => Math.log(f.distance))
  check('it only goes down', logs.every((v, i) => i === 0 || v <= logs[i - 1] + 1e-9), `${way[0].distance.toFixed(0)} m to ${way.at(-1).distance.toFixed(2)} m`)
  const mid = logs.slice(20, -20)
  const steps = mid.slice(1).map((v, i) => mid[i] - v)
  check('even in the logarithm of the distance', Math.max(...steps) < 1.25 * Math.min(...steps))

  const after = await play(29_000, 100)
  const told = times(after, arrived)
  for (const [words, when] of [['Organism ', 3000], ['Nobody has looked at this place', 14_000], ['Behind this body is a line of parents', 20_000]]) {
    const t = at(told, words)
    check(`"${words.trim()}" ${when / 1000} s after the arrival`, onTime(t, when), t === null ? 'never said' : `${t} ms`)
  }
  const acts = await mark('acts')
  const corners = await mark('corners')
  check('acts at 26 s after the arrival, then the corners', near(acts - arrived, 26_000, 200) && corners > acts, `${Math.round(acts - arrived)} ms, ${Math.round(corners - acts)} ms later`)
  check('scale bar in every frame after the arrival', after.every((f) => f.scale), after.at(-1).scale)
  check('the body is in the picture at the end', after.at(-1).shows)
  const place = await run('const s = app.screenOf(app.centreOf(BigInt(opening.choice.id))); return [s.x / innerWidth, s.y / innerHeight]')
  check('it stands at the left third', near(place[0], 1 / 3, 0.05), place.map((v) => v.toFixed(2)).join(', '))
  const ring = await run('const c = document.querySelector("#marks circle"); return c && [c.cx.baseVal.value / innerWidth, c.cy.baseVal.value / innerHeight]')
  check('a ring shows which body the words are about', ring !== null && near(ring[0], place[0], 0.02) && near(ring[1], place[1], 0.02), ring?.map((v) => v.toFixed(2)).join(', ') ?? 'no ring')
  check('the interface is up', (await seen()).words.includes('World'))
}

/** Only what a server without the new addresses says. With --out these are the pictures of the first minute. */
async function withoutSources() {
  await fresh()
  await silent(...NEW_ADDRESSES)
  await begin(out ? `pixels=${COARSE}` : undefined)
  const frames = []
  /** Plays to the moment `ms` after `since` and takes a picture of it. */
  const to = async (since, ms, name) => {
    const left = since + ms - await run('return performance.now()')
    frames.push(...await play(left, Math.min(250, Math.max(left / 8, 50))))
    if (name) await shoot(name)
  }
  const shown = await mark('shown')
  await to(shown, 1950, '1-first-sentence')
  await to(shown, 2600, '2-button')
  await to(shown, 20_500)
  const said = times(frames, shown)
  check('without /api/status nobody says who placed the first cells', at(said, 'People wrote') === null)
  check('without /api/status the dormant are not counted', !said.some(([, s]) => s.includes('dormant')), said.find(([, s]) => s.startsWith('At tick'))?.[1] ?? 'no count')
  await bodies()
  await page.keyboard.press('Enter')
  const down = await mark('down')
  for (const [ms, name] of [[2000, '3-coast'], [4600, '4-sea'], [6900, '5-below'], [10_000, '6-bed'], [12_400, '7-bodies']]) await to(down, ms, name)
  await play(16_000, 250, (f) => f.phase === 'beside')
  const arrived = await mark('arrived')
  frames.length = 0
  await to(arrived, 3700, '8-arrival')
  frames.push(...await play(27_000, 250, (f) => f.phase === 'over'))
  const told = times(frames, arrived)
  check('beside the body only what has a source is said', told.every(([, s]) => /^(Organism |It lives |It has lived |The body chosen for you (died|fell dormant) on the way down|The body chosen for you is no longer awake|It is night here)/.test(s)), told.map(([, s]) => s).join(' | '))
  await play(2000, 250)
  // They fade in by the clock of the browser, which is not held: a slow machine has its first frame of it late.
  let page9 = await seen()
  for (let i = 0; i < 20 && !page9.words.includes('World'); i++) {
    await wait(250)
    page9 = await seen()
  }
  check('and the controls come', page9.words.includes('World'), `${page9.phase}, ${((page9.t - arrived) / 1000).toFixed(1)} s after the arrival`)
  await realTime()
  await shoot('9-page')

  await fresh()
  await silent('**/api/cells/*', ...NEW_ADDRESSES)
  await begin(undefined, false)
  const none = times(await play(15_000, 250), await mark('shown'))
  check('without a count nobody says how many there are', at(none, 'At tick') === null && at(none, 'This planet is') !== null, none.map(([, s]) => s).join(' | '))
}

async function skipping() {
  await fresh()
  await begin()
  await play(2500, 250)
  await bodies()
  await page.click('#go-down')
  await play(5000, 250)
  const on = await seen()
  await page.keyboard.press('ArrowLeft')
  const [end] = await play(200, 200)
  check('a key ends the move at its end point', on.phase === 'descent' && end.phase === 'beside' && end.distance < 1, `${on.distance.toFixed(1)} m, then ${end.distance.toFixed(2)} m`)
  check('and does nothing else', (await view()).touches === 0)

  // The body dies while the person is with it: said, and one button leads to the next one.
  const first = await run('return opening.choice.id')
  const dies = 'app.lookups.set(BigInt(opening.choice.id), { at: performance.now(), busy: false, cell: opening.choice.cell, gone: true })'
  await run(dies)
  await play(1500, 250)
  const after = await seen()
  check('a body that dies beside the person: said', /^Organism [\d,]+ (died|is not awake|is dormant)/.test(after.said ?? ''), after.said ?? 'nothing')
  check('and there is a way to the next one', after.words.includes('Go to another body'), after.words.join(' '))
  await page.click('#go-to-another')
  await play(12_000, 250, (f) => f.phase === 'beside')
  await play(4000, 250)
  const next = await seen()
  const second = await run('return opening.choice.id')
  check('it goes to another body', second !== first && next.shows && next.said?.startsWith('Organism'), `${first}, then ${second}: ${next.said}`)
  // It may also die later, when the person has the page.
  await play(30_000, 500, (f) => f.phase === 'over')
  await run(dies)
  await play(1500, 250)
  check('also after the first minute', (await seen()).words.includes('Go to another body'))
  await page.mouse.move(width / 2, height / 2)
  await page.mouse.down()
  await page.mouse.move(width / 2 + 60, height / 2, { steps: 4 })
  await page.mouse.up()
  await play(1500, 250)
  check('and the offer goes when the person goes somewhere else', !(await seen()).words.includes('Go to another body'))

  await fresh()
  await begin()
  await play(2500, 250)
  await bodies()
  await page.click('#on-my-own')
  check('whoever looks around alone has the picture under the keys', (await focused())?.id === 'scene', (await focused())?.id)
  await play(2000, 250)
  await run(dies)
  await play(1500, 250)
  const alone = await seen()
  check('who looks around alone is not told about a body that was never seen', !alone.words.includes('Go to another body') && !/^Organism [\d,]+ (died|is not awake|is dormant)/.test(alone.said ?? ''), alone.said ?? 'nothing said')
}

async function still() {
  await fresh({ reducedMotion: 'reduce' })
  await begin()
  await play(2500, 250)
  await bodies()
  await page.keyboard.press('Enter')
  const frames = await play(12_000, 100, (f) => f.phase === 'beside')
  const stills = []
  for (const f of frames) if (stills.at(-1)?.distance !== f.distance) stills.push({ distance: f.distance, from: f.t })
  const gaps = stills.slice(1).map((s, i) => Math.round(s.from - stills[i].from))
  check('reduced motion: five stills', stills.length === 5, stills.map((s) => `${s.distance.toFixed(1)} m`).join(', '))
  check('of 1.6 s each', gaps.every((g) => near(g, 1600, 150)), gaps.join(', '))
}

async function nobody() {
  await fresh()
  const nothing = fixture('status.nothing_alive')
  await stand('**/api/status/*', { ...nothing, living: 0, dormant: 1204 })
  await begin()
  const frames = await play(16_000, 250)
  const said = times(frames, await mark('shown'))
  check('nobody awake: said, and no way down is offered', at(said, 'Nothing is awake on this planet at tick') !== null && !frames.some((f) => f.words.includes('Go down to a living body')), said.map(([, s]) => s).join(' | '))
  check('nobody awake: the way on stays', frames.at(-1).words.includes('Look around on my own'))
}

// ---------------------------------------------------------------- mouse

async function mouse() {
  await fresh({ hasTouch: true })
  await open(`pixels=${values.pixels}${values.plain ? '&texture=0' : ''}`)
  const start = await view()
  check('a later visit starts with the whole planet', start.distance > 200, `${start.distance.toFixed(0)} m away`)

  // Drag: the ground stays under the pointer.
  const mid = [width / 2, height / 2 - 20]
  const held = await run('return app.groundAt(arg[0], arg[1])', mid)
  await page.mouse.move(...mid)
  await page.mouse.down()
  await page.mouse.move(mid[0] + 60, mid[1] + 25, { steps: 4 })
  await page.mouse.move(mid[0] + 120, mid[1] + 50, { steps: 4 })
  await page.mouse.up()
  await settle()
  const there = await onScreen(held)
  const off = there ? Math.hypot(there[0] - mid[0] - 120, there[1] - mid[1] - 50) : Infinity
  check('drag carries the ground along', off < 40, `${off.toFixed(0)} px from the pointer after 130 px`)

  // Wheel: from the planet to the sea bed, over the liveliest bed in sight, with the pointer held still.
  const overview = async () => {
    await run(`app.go('planet', true)`)
    await settle()
    const found = await run(`const w = app.canvas.clientWidth, h = app.canvas.clientHeight
      for (const s of app.bedScenes) {
        const up = app.where(s.cell), eye = app.nav.view.dir
        if (up[0] * eye[0] + up[1] * eye[1] + up[2] * eye[2] < 0.6) continue
        const p = app.screenOf(up.map((c) => c * (app.world.radiusM + app.terrain.ground(up))))
        if (!p || p.x < 0.3 * w || p.x > 0.7 * w || p.y < 0.2 * h || p.y > 0.8 * h) continue
        // The mouse stands on whole pixels, which are a quarter of a metre wide from there.
        const x = Math.round(p.x), y = Math.round(p.y)
        // The planet turns under a hand that has not touched it yet, some centimetres a second. That is not a slip.
        app.outside = null
        return { cell: s.cell, x, y, up: app.groundAt(x, y) }
      }
      return null`)
    if (!found) throw new Error('no populated sea bed in sight')
    return found
  }
  /** Turn after turn down to the bed. `x y` is where the hand is, and where the place has to stay. */
  const descend = async (what, place, turn) => {
    let last = await view()
    let turns = 0
    let steady = true
    let jump = 0
    let slip = 0
    while (last.distance > 0.8 && turns < 16) {
      await turn()
      await settle()
      const v = await view()
      steady &&= v.distance < last.distance && v.distance > 0.3 * last.distance
      jump = Math.max(jump, (angle(v.dir, last.dir) * 80) / last.distance)
      const p = await onScreen(place.up)
      slip = Math.max(slip, p ? Math.hypot(p[0] - place.x, p[1] - place.y) : Infinity)
      const pic = await look()
      if (pic.mean < 4 || pic.white > 0.6) check(`picture at ${v.distance.toFixed(1)} m`, false, JSON.stringify(pic))
      last = v
      turns++
    }
    // The distance alone is to the focus, which could be anywhere: it has to be down on the bed.
    const over = await run('const v = app.nav.view; return v.height - app.terrain.ground(v.dir)')
    check(`${what} zooms from the planet to the sea bed`, last.distance <= 0.8 && steady && Math.abs(over) < 0.1,
      `${turns} turns, ${last.distance.toFixed(2)} m away, focus ${(100 * over).toFixed(0)} cm over the bed`)
    check('and keeps the place under the hand', slip < 0.05 * height, `at most ${slip.toFixed(1)} px off on the way`)
    check('no jump on the way', jump < 0.6, `at most ${jump.toFixed(2)} of the distance sideways in one turn`)
  }
  const spot = await overview()
  await page.mouse.move(spot.x, spot.y)
  await descend('the wheel', spot, async () => {
    await page.mouse.wheel(0, -240)
    await page.mouse.wheel(0, -240)
  })
  check('the list of places is folded near bodies', await page.getAttribute('#fold-places', 'aria-expanded') === 'false')

  // Two fingers, spread again and again around the same spot.
  const touched = await overview()
  const touch = await page.context().newCDPSession(page)
  const fingers = (type, apart) => touch.send('Input.dispatchTouchEvent', {
    type, touchPoints: apart === 0 ? [] : [-1, 1].map((side, id) => ({ x: touched.x + (side * apart) / 2, y: touched.y, id })),
  })
  await descend('a pinch', touched, async () => {
    await fingers('touchStart', 120)
    for (const apart of [140, 170, 205, 245]) await fingers('touchMove', apart)
    await fingers('touchEnd', 0)
  })

  // Click on a body. The world goes on: one that falls dormant on the way there leaves nothing to look at, so another is taken.
  let chosen, body
  for (let i = 0; i < 4 && !body; i++) {
    if (i > 0) await run('app.deselect()')
    await run('app.visit(arg, true)', spot.cell)
    await settle()
    const who = await run(`const w = app.canvas.clientWidth, h = app.canvas.clientHeight
      return app.renderer.creatures.placed.filter((p) => p.mesh).map((p) => ({ id: String(p.creature.id), s: app.screenOf(p.centre), px: p.pixels }))
        .filter((p) => p.s && p.s.x > 260 && p.s.x < w - 40 && p.s.y > 40 && p.s.y < h - 140).sort((a, b) => b.px - a.px)[0] ?? null`)
    if (!who) throw new Error('no body in the picture')
    await page.mouse.click(who.s.x, who.s.y)
    await settle()
    chosen = await view()
    body = await run(`const { selected } = app, gone = selected !== null && app.gone(selected), centre = selected === null ? null : app.centreOf(selected)
      return gone ? null : { x: centre && app.screenOf(centre).x + 0, shown: selected !== null && app.shows(selected), card: document.getElementById('card').innerText,
        edge: document.getElementById('card').getBoundingClientRect().left }`)
    if (!body) console.log(`     organism ${chosen.selected} is not awake any more, another one`)
  }
  if (!body) throw new Error('four bodies were gone before the camera was there')
  const named = chosen.selected !== null && body.card.includes(`Organism ${Number(chosen.selected).toLocaleString('en')}`)
  check('click selects a body', named, `organism ${chosen.selected}`)
  check('and flies to it', chosen.distance < 0.5 && body.shown, `${(100 * chosen.distance).toFixed(0)} cm away`)
  check('the card does not cover it', body.x !== null && body.x < body.edge - 40, `body at ${body.x?.toFixed(0)} px, card from ${body.edge.toFixed(0)} px`)

  // The card stays with its body: in the picture, or the words that say what became of it.
  const states = []
  for (let i = 0; i < 4; i++) {
    await wait(5000)
    await settle()
    states.push(await run(`const s = app.shows(app.selected) ? app.screenOf(app.centreOf(app.selected)) : null, w = app.canvas.clientWidth, h = app.canvas.clientHeight
      return { inside: s !== null && s.x > 0 && s.x < w && s.y > 0 && s.y < h, gone: app.hud.card.gone, status: document.querySelector('#card .status').textContent.trim() }`))
  }
  check('an open card keeps its body in the picture for 20 s, or says what became of it', states.length === 4 && states.every((s) => s.inside || (s.gone && s.status !== '')), JSON.stringify(states))

  // A sheet that goes to a body somewhere else, as Look does, takes the picture and its bodies along.
  const others = await run(`const own = app.find(app.selected)?.cell
    return [...app.census.cells.values()].filter((k) => k.cell !== own && k.creatures.length > 0).slice(0, 8).map((k) => ({ id: Number(k.creatures[0].id), cell: k.cell }))`)
  // The count is some seconds old: whoever has gone since then is passed over.
  let other = null, got = 'gone'
  while (got === 'gone' && others.length > 0) {
    other = others.shift()
    got = await run('return shell.go({ to: "body", id: arg.id, cell: arg.cell })', other)
  }
  await settle()
  await drawn(2)
  check('from an open card to another body: it is in the picture', got !== 'gone' && await run('return app.shows(BigInt(arg.id))', other), `organism ${other.id}, ${got}`)
  check('and the card of the first one is closed', (await view()).selected === null && await page.locator('#card').isHidden())
  await run('app.select(BigInt(arg), true)', other.id)
  await settle()

  // Escape lets go, wherever the focus is.
  await page.keyboard.press('Escape')
  await settle()
  check('Escape lets go', (await view()).selected === null && await page.locator('#card').isHidden())

  // Click on a place, from the planet.
  await run(`app.go('planet', true)`)
  await settle()
  const aim = [width / 2 + 70, height / 2 + 30]
  const target = await run('return app.groundAt(arg[0], arg[1])', aim)
  await page.mouse.click(...aim)
  await settle()
  const now = await view()
  check('click on a place flies there', now.distance < 60 && angle(now.dir, target) * 80 < 12,
    `${now.distance.toFixed(1)} m away, ${(angle(now.dir, target) * 80).toFixed(1)} m from the point`)

  // How the picture is drawn, behind "?".
  await run('app.visit(arg, true)', spot.cell)
  await settle()
  const plain = await look()
  // The interface has gone to rest meanwhile; a hand on the mouse brings it back. It rests again after 6 s,
  // which a slow frame can last, so the hand keeps moving until the button is there.
  for (let i = 0; i < 20; i++) {
    await page.mouse.move(width / 2 + i % 2, height / 2 + 5)
    if (await page.isVisible('[data-room="help"]')) break
    await page.waitForTimeout(500)
  }
  await page.click('[data-room="help"]')
  const lampBefore = await page.getAttribute('#toggle-lamp', 'aria-pressed')
  await page.click('#toggle-lamp')
  await page.keyboard.press('Escape')
  await drawn(2)
  await settle()
  check('Lamp switch', await run('return app.renderer.lampOn') === (lampBefore !== 'true'))
  const lit = await look()
  check('the lamp changes the picture', plain.tiles.some((v, i) => Math.abs(v - lit.tiles[i]) > 2))
  await open(`pixels=${values.pixels}&texture=0`)
  const bare = await look()
  check('texture=0 draws the planet', bare.mean > 10 && bare.white < 0.5, `mean ${bare.mean.toFixed(0)}`)
  await page.mouse.move(width / 2, height / 2)
  await page.click('[data-room="help"]')
  check('texture=0 shows on its switch', await page.getAttribute('#toggle-texture', 'aria-pressed') === 'false')

  // Land: the picture a click on a continent leads to.
  await open(`pixels=${values.pixels}${values.plain ? '&texture=0' : ''}`)
  await run(`app.go('planet', true)`)
  await settle()
  const coast = await run(LAND)
  if (coast) {
    await page.mouse.click(coast.x, coast.y)
    await settle()
    const v = await view()
    const pic = await look()
    check('click on land flies there', v.distance < 60 && angle(v.dir, coast.d) * 80 < 12 && pic.mean > 8 && pic.white < 0.6,
      `${v.distance.toFixed(1)} m away, mean ${pic.mean.toFixed(0)}`)
  } else console.log('note: no land without organisms in sight, click on land not tried')
}

// ---------------------------------------------------------------- keyboard

/** What has the focus: its name, size, and whether a person can see that it has it. */
const focused = () => run(`const e = document.activeElement
  if (!e || e === document.body) return null
  const r = e.getBoundingClientRect(), s = getComputedStyle(e)
  // A short number takes the click a little beyond its digits: what lies there must be the number itself.
  const at = (x) => document.elementFromPoint(x, r.top + r.height / 2)
  const wide = r.width < 24 && at(r.left + r.width / 2 - 11.5) === e && at(r.left + r.width / 2 + 11.5) === e ? 24 : 0
  // The picture shows its focus with a mark in each corner.
  const corners = getComputedStyle(document.getElementById('stage'), '::after')
  const marked = e.id === 'scene' && corners.content !== 'none' && corners.visibility === 'visible' && corners.backgroundImage !== 'none'
  return { id: e.id, room: e.dataset.room ?? null, body: e.dataset.id ?? null, tag: e.tagName, name: e.getAttribute('aria-label') ?? e.textContent.trim(),
    w: Math.max(r.width, wide), h: r.height, ring: (marked || (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 2)) && e.matches(':focus-visible'),
    visible: e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) }`)

async function keyboard() {
  await fresh()
  await open(`pixels=${COARSE}&texture=0`)
  await page.locator('#scene').focus()
  /** Tab through the whole page once, from wherever the focus is, over the end of the page if need be. */
  const round = async () => {
    const stops = []
    let ends = 0
    for (let i = 0; i < 120 && ends < 2; i++) {
      await page.keyboard.press('Tab')
      const f = await focused()
      if (!f) ends++
      else if (stops.length > 0 && f.name === stops[0].name && f.id === stops[0].id) break
      else stops.push(f)
    }
    return stops
  }
  const missing = async (stops) => run(`
    const all = [...document.querySelectorAll('button, input, a[href], canvas[tabindex="0"]')].filter((e) =>
      e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && e.getClientRects().length > 0)
    // Bodies come and go, and a body is another distance away a tick later: their number is what counts.
    const names = all.filter((e) => !e.dataset.id).map((e) => e.getAttribute('aria-label') ?? e.textContent.trim())
    const unseen = all.filter((e) => e.dataset.id).length - arg.filter((n) => /^Organism .* away$/.test(n)).length
    // So do numbers.
    const plain = (n) => n.replace(/[\\d,.]+/g, '#')
    const met = arg.map(plain)
    return [...names.filter((n) => !met.includes(plain(n))), ...(unseen > 2 ? [unseen + ' bodies'] : [])]`, stops.map((s) => s.name))
  const proper = (stops, where) => {
    const poor = stops.filter((s) => !s.visible || !s.ring || s.name === '' || s.w < 24 || s.h < 24)
    check(`${where}: every stop has a name, a ring and 24 px`, poor.length === 0, poor.map((s) => `${s.name || s.tag} ${s.w.toFixed(0)}x${s.h.toFixed(0)}${s.ring ? '' : ' no ring'}`).slice(0, 5).join(', '))
  }
  const planet = await round()
  const lost = await missing(planet)
  check('planet: Tab reaches every control', lost.length === 0, lost.length > 0 ? lost.join(', ') : `${planet.length} stops`)
  proper(planet, 'planet')

  // Move and change the scale from the picture.
  await page.locator('#scene').focus()
  const before = await view()
  await page.keyboard.press('ArrowLeft')
  await page.keyboard.press('+')
  await settle()
  const moved = await view()
  check('arrows move, plus zooms', angle(before.dir, moved.dir) > 0.001 && moved.distance < before.distance)

  // The list, by letter and by Enter.
  await page.keyboard.press('g')
  check('G goes to the list', (await focused())?.name.startsWith('Whole planet'))
  const rows = await run(`return [...document.querySelectorAll('#place-list button')].map((b) => [b.querySelector('b').textContent, b.querySelector('span').textContent, b.getAttribute('aria-disabled')])`)
  check('the list has the rows of the plan', ['Whole planet', 'The edge of night', 'Sunlit water', 'The vents', 'The shore'].every((t, i) => rows[i]?.[0] === t), rows.map((r) => `${r[0]}: ${r[1]}`).join(' | '))
  await run(`[...document.querySelectorAll('#place-list button')].find((b) => b.textContent.startsWith('Sunlit water')).focus()`)
  await page.keyboard.press('Enter')
  await settle()
  const near = await view()
  check('Enter flies to a place', near.distance < 3, `${near.distance.toFixed(2)} m away`)
  check('and the picture has the keys, when the list has folded', (await focused())?.id === 'scene', (await focused())?.id)

  // Bodies as buttons.
  await wait(600)
  await page.locator('#scene').focus()
  await page.keyboard.press('Tab')
  const first = await focused()
  check('Tab goes on to the nearest body', first?.body !== null && /^Organism [\d,]+, \d+ parts?, .+ away$/.test(first?.name ?? ''), first?.name)
  const away = await run(`return [...document.querySelectorAll('#bodies button')].map((b) => b.getAttribute('aria-label'))`)
  await page.keyboard.press('Tab')
  const second = await focused()
  check('nearest first', second?.name === away[1] || second?.body !== first?.body, away.slice(0, 3).join(' | '))
  await page.keyboard.press('Shift+Tab')
  await page.keyboard.press('Enter')
  await settle()
  check('Enter opens its card', (await view()).selected === first?.body, (await view()).selected ?? 'none')
  const beside = await round()
  const left = await missing(beside)
  check('beside a body: Tab reaches every control', left.length === 0, left.length > 0 ? left.join(', ') : `${beside.length} stops`)
  proper(beside, 'beside a body')
  // The card is hidden under a sheet. What opened the sheet gets the focus back at once, before anything has faded in.
  const opener = await run(`const b = [...document.querySelectorAll('#card .card-acts button')].find((e) => e.textContent.startsWith('Follow'))
    b?.focus(); return b?.textContent ?? null`)
  if (opener) {
    await page.keyboard.press('Enter')
    await page.waitForSelector('.sheet')
    await page.keyboard.press('Escape')
    check('a sheet opened from the card gives the focus back to it', (await focused())?.name === opener, (await focused())?.name ?? 'nothing')
    // A body that grew a part gets a new card.
    const again = async () => {
      await run('window.was = document.querySelector("#card .card-acts button"); app.hud.card.parts = -1; app.wake()')
      await page.waitForFunction(() => !window.was.isConnected, null, { polling: 50 })
      await wait(100)
    }
    await again()
    check('a card that is written anew keeps the focus', (await focused())?.name === opener, (await focused())?.name ?? 'nothing')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.sheet')
    await again()
    await page.keyboard.press('Escape')
    check('also under a sheet', (await focused())?.name === opener, (await focused())?.name ?? 'nothing')
  }
  await page.keyboard.press('Escape')
  await wait(400)
  check('Escape closes the card and the picture has the focus', (await view()).selected === null && (await focused())?.id === 'scene')

  // Sheets of the frame: focus goes in, comes back.
  await page.locator('[data-room="help"]').focus()
  await page.keyboard.press('Enter')
  const inside = await focused()
  check('a sheet takes the focus to its heading', inside?.tag === 'H2' && inside.name === 'Keys and picture', inside?.name)
  // A sheet comes in within 180 ms and is clear as glass in its first frame.
  await page.waitForFunction(() => !document.querySelector('#sheets .sheet').getAnimations().some((a) => a.playState !== 'finished'))
  const sheet = await round()
  const covered = await missing(sheet)
  check('with a sheet open: Tab reaches every control', covered.length === 0, covered.length > 0 ? covered.join(', ') : `${sheet.length} stops`)
  proper(sheet, 'with a sheet open')
  await run(`document.getElementById('toggle-letters').focus()`)
  await page.keyboard.press('Enter')
  await page.keyboard.press('Escape')
  check('Escape closes it and the focus is back', await page.locator('.sheet').count() === 0 && (await focused())?.room === 'help')
  await page.keyboard.press('g')
  check('single letters can be switched off', (await focused())?.room === 'help')
  await run('shell.shortcuts.lettersOn = true')
  await page.locator('#scene').focus()
  await page.keyboard.press('d')
  const words = await page.locator('.sheet-body').innerText()
  const aloud = await page.locator('#spoken').innerText()
  check('D describes the picture, also aloud', /Tick [\d,]+\./.test(words) && aloud.includes('Tick '), words.replace(/\s+/g, ' ').slice(0, 220))
  await page.keyboard.press('Escape')
  await page.keyboard.press('h')
  await wait(500)
  const hidden = await seen()
  check('H leaves only the scale bar', hidden.words.length === 0 && hidden.scale !== null, hidden.words.slice(0, 3).join(', '))
  await page.keyboard.press('h')
  await wait(300)

  // Among bodies the interface goes after six seconds without a hand, and never after a key.
  await run('app.nav.view.distance < 3 || await app.visit(app.bedScenes[0].cell, true)')
  await settle()
  await wait(7500)
  check('it stays while the keyboard was used last', (await seen()).words.includes('World'))
  await page.mouse.move(width / 2, height / 2)
  await wait(8000)
  const faded = await seen()
  check('it fades 6 s after the last move of the mouse', !faded.words.includes('World') && faded.scale !== null, faded.words.join(', '))
  check('the link line stays', faded.words.some((w) => /^(Live|Picture is|The world is paused)/.test(w)), faded.words.join(', '))
  await page.mouse.move(width / 2 + 9, height / 2)
  let back = false
  for (let i = 0; i < 20 && !back; i++) {
    await wait(100)
    back = (await seen()).words.includes('World')
  }
  check('and comes back at a touch', back)
}

// ---------------------------------------------------------------- what is stored about a person

/** A browser that does not say that a program drives it. What it would store is caught here and never reaches the server. */
const asPerson = async (options, sent, person = true) => {
  await fresh()
  if (person) await page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'webdriver', { get: () => false }))
  const answers = { looks: fixture('look.stored') }
  await page.route('**/api/**', async (route) => {
    const q = route.request()
    if (q.method() !== 'POST') return route.fallback()
    const name = new URL(q.url()).pathname.split('/')[2]
    sent.push({ name, body: q.postDataJSON() })
    const answer = answers[name]
    return typeof answer === 'object' ? route.fulfill({ json: answer }) : answer ? answer(route) : route.abort()
  })
  await page.goto(`${values.url}/?opening=0&pixels=${COARSE}&texture=0&${options}`, { waitUntil: 'load' })
  await settle()
  return answers
}

async function person() {
  const sent = []
  const looks = () => sent.filter((s) => s.name === 'looks')
  const answers = await asPerson(`world=${values.world}`, sent)
  check('for a person things may be stored', await run('return shell.mayStore'))
  await page.waitForFunction(() => window.shell.world.value?.key, null, { polling: 100 })
  // The log may have opened itself: this is not a first visit.
  await run('shell.sheetFrame.closeAll(); app.visit(app.bedScenes[0].cell, true)')
  await settle()
  await wait(7000)
  check('a place that the page went to by itself is no look', looks().length === 0, JSON.stringify(await run('return shell.near.value')))
  await page.locator('#scene').focus()
  await page.keyboard.press('ArrowLeft')
  await wait(1000)
  check('nor is one second', looks().length === 0)
  await page.waitForFunction(() => (window.shell.near.value?.near_ms ?? 0) >= 3600, null, { polling: 50 })
  const cell = await run('return shell.near.value.cell')
  check('three seconds after a touch are one look at that place', looks().length === 1 && looks()[0].body.cell === cell, JSON.stringify(looks().map((l) => l.body)))
  await page.keyboard.press('ArrowRight')
  await page.waitForFunction(() => (window.shell.near.value?.near_ms ?? 0) >= 6000, null, { polling: 50 })
  const places = looks().map((l) => l.body.cell)
  check('and each place counts once', new Set(places).size === places.length, places.join(', '))

  // Escape in a field: first out of the field, then out of the sheet.
  const body = await run(`const c = app.liveCell(shell.near.value.cell)?.creatures[0] ?? app.placed.find((p) => app.shows(p.creature.id))?.creature
    app.select(c.id, true); return { id: Number(c.id), cell: c.cell }`)
  await settle()
  await run(`shell.open('keep', { id: arg })`, body.id)
  if (await page.waitForSelector('.keep input', { timeout: 20_000 }).then(() => true, () => false)) {
    await page.keyboard.type('Long one')
    await page.keyboard.press('Escape')
    check('Escape leaves a field and keeps its words', await page.inputValue('.keep input') === 'Long one' && (await focused())?.tag === 'H2', (await focused())?.tag ?? 'nothing')
    await page.keyboard.press('Escape')
    check('and closes the sheet the second time', await page.locator('.sheet').count() === 0)
  } else console.log('note: this server keeps nothing, the form was not tried')

  // While a watch runs nothing else may end it by one key.
  await run('app.deselect(); shell.sheetFrame.closeAll()')
  answers.watches = async (route) => {
    const now = await run('return { tick: shell.tick.value, key: shell.world.value.key }')
    const opened = fixture('watch.opened')
    await route.fulfill({ json: { ...opened, world: Number(values.world), world_key: now.key, organism: body.id, cell: body.cell, begin_by_tick: now.tick + 1000, draw: { ...opened.draw, tick: now.tick } } })
  }
  answers.watch = (route) => route.fulfill({ json: fixture('watch.not_finished') })
  await page.locator('#scene').focus()
  await page.keyboard.press('w')
  await page.waitForSelector('[data-sheet="watch"] button.main')
  await page.waitForFunction(() => /Pick one/.test(document.querySelector('[data-sheet="watch"]').textContent))
  await page.keyboard.press('Enter')
  await page.waitForSelector('.watch[data-phase="watching"]').catch(() => {})
  if (await page.locator('.watch[data-phase="watching"]').count()) {
    await wait(600)
    for (const key of ['k', 'q', 'n', 'l', 'w']) await page.keyboard.press(key)
    check('no key ends a watch by accident', await page.locator('.watch[data-phase="watching"]').count() === 1 && sent.every((s) => s.name !== 'watch'))
    check('and the acts say why they are off', (await page.getAttribute('#act-keep', 'aria-label'))?.includes('A watch is running.'), await page.getAttribute('#act-keep', 'aria-label'))
    check('no reading is shown meanwhile', !(await seen()).words.some((w) => w === 'Living' || w === 'Dormant'))
    if (out) await page.screenshot({ path: join(out, 'watch-running.png') })
    await page.keyboard.press('Escape')
    await wait(400)
    check('leaving it is what stores it as not finished', sent.filter((s) => s.name === 'watch').length === 1 && sent.at(-1).body.answer === 'not_finished')
  } else check('a watch begins', false, await page.locator('.sheet').innerText())

  // A program stores nothing, whatever it does.
  const none = []
  await asPerson(`world=${values.world}`, none, false)
  await run('app.visit(app.bedScenes[0].cell, true)')
  await settle()
  await page.locator('#scene').focus()
  await page.keyboard.press('ArrowLeft')
  await page.waitForFunction(() => (window.shell.near.value?.near_ms ?? 0) >= 3600, null, { polling: 50 })
  await wait(500)
  check('a browser that a program drives stores nothing', none.length === 0 && await run('return shell.mayStore') === false, JSON.stringify(none))
}

// ---------------------------------------------------------------- a server that lacks much, and one whose answers get lost

/** The addresses the server had before the observatory. */
const FIRST = /^\/api\/(health|cells|organisms|organism|timeline|history|globe|site|phylogeny|slowmo|drill|qa)(\/|$)/

const sheetWords = () => page.locator('.sheet').last().innerText().then((t) => t.replace(/\s+/g, ' ').trim())
/** Until the words of the open sheet contain one of these; the words themselves. */
const sheetSays = async (words) => {
  await page.waitForFunction((w) => {
    const e = [...document.querySelectorAll('.sheet')].at(-1)
    return e && w.some((s) => e.innerText.replace(/\s+/g, ' ').includes(s))
  }, words, { polling: 100, timeout: 60_000 }).catch(() => {})
  return sheetWords()
}

async function oldServer() {
  const sent = []
  await asPerson(`world=${values.world}`, sent)
  await page.route('**/api/**', (route) => FIRST.test(new URL(route.request().url()).pathname) ? route.fallback() : route.fulfill({ status: 404, body: 'not found' }))
  await page.goto(`${values.url}/?opening=0&pixels=${COARSE}&texture=0&world=${values.world}`, { waitUntil: 'load' })
  await settle()
  await run('app.visit(app.bedScenes[0].cell, true)')
  await settle()
  const id = await run('const c = app.liveCell(app.bedScenes[0].cell).creatures[0]; app.select(c.id, true); await app.hud.card.loaded; return Number(c.id)')
  await settle()
  const card = await page.locator('#card').innerText()
  check('and its body has a ring when others lie beside it', await run('return !app.amongOthers(app.find(app.selected)) || document.querySelector("#marks circle") !== null'))
  check('old server: the card is whole', /Length.*Parts.*Generation/s.test(card) && !/undefined|NaN|null/.test(card), card.replace(/\s+/g, ' ').slice(0, 200))
  for (const [sheet, about, words] of [
    ['line', { id }, 'The family record does not answer.'], ['keep', { id }, 'The log does not answer. Nothing can be kept now.'],
    ['log', null, 'The log does not answer'], ['collection', null, 'does not answer'], ['question', null, 'does not answer'],
    ['watch', null, 'You can watch, but it will not be counted.'],
  ]) {
    await run('shell.open(arg[0], arg[1])', [sheet, about])
    const said = await sheetSays([words])
    check(`old server, ${sheet}: says so and nothing else is wrong`, said.includes(words) && !/undefined|NaN|\[object/.test(said), said.slice(0, 220))
    if (out) await page.screenshot({ path: join(out, `old-${sheet}.png`) })
    await run('shell.sheetFrame.closeAll()')
    await wait(300)
  }
  check('old server: nobody is told that something was stored', sent.every((s) => s.name === 'looks'), sent.map((s) => s.name).join(' '))
}

/** The server stores what a person writes, and the first answer to each is lost on its way. */
async function lostAnswers() {
  const health = await (await fetch(`${values.url}/api/status/${values.world}`)).json().catch(() => null)
  if (health?.log !== 'open') {
    console.log('note: this server has no log, nothing tried')
    return
  }
  losing = true
  const lost = new Set()
  const posts = []
  await asPerson(`world=${values.world}`, [])
  await page.route('**/api/**', async (route) => {
    const request = route.request()
    const { pathname } = new URL(request.url())
    if (request.method() !== 'POST' || pathname === '/api/looks') return route.fallback()
    if (pathname === '/api/mine') return route.continue()
    const body = request.postDataJSON()
    const answer = await route.fetch()
    posts.push({ pathname, body: JSON.stringify(body), status: answer.status() })
    if (lost.has(pathname)) return route.fulfill({ response: answer })
    lost.add(pathname)
    return route.abort()
  })
  const total = async () => (await (await fetch(`${values.url}/api/log?limit=1`)).json()).total
  /** The two requests to one address, and how many entries the log took meanwhile. */
  const twice = async (what, path, before, stored) => {
    const two = posts.filter((p) => p.pathname.startsWith(path))
    check(`lost answer, ${what}: sent twice, the same, and stored once`,
      two.length === 2 && two[0].body === two[1].body && two[0].status === 201 && two[1].status === 200 && await total() === before + stored,
      `${two.map((p) => p.status).join(' ')}, ${await total() - before} new`)
  }
  await page.waitForFunction(() => window.shell.world.value?.key, null, { polling: 100 })
  await run('shell.sheetFrame.closeAll(); app.visit(app.bedScenes[0].cell, true)')
  await settle()
  const id = await run('const c = app.liveCell(app.bedScenes[0].cell).creatures[0]; app.select(c.id, true); return Number(c.id)')
  await settle()

  const maybe = 'No answer came. It may or may not be stored.'
  let before = await total()
  await run('shell.open("keep", { id: arg })', id)
  await page.waitForSelector('.keep input')
  await page.fill('.keep input', 'Lost and found')
  await page.click('.keep button.main')
  check('lost answer, a kept body: may or may not be stored', (await sheetSays([maybe])).includes(maybe))
  if (out) await page.screenshot({ path: join(out, 'lost-keep.png') })
  await page.getByRole('button', { name: 'Retry' }).click()
  check('and Retry shows the specimen', /Specimen \d+\./.test(await sheetSays(['Specimen '])), (await sheetWords()).slice(0, 200))
  await twice('a kept body', '/api/specimens', before, 1)
  await run('shell.sheetFrame.closeAll()')

  before = await total()
  await run('shell.open("log", null)')
  await page.getByRole('button', { name: /^Write/ }).first().click()
  await page.locator('.sheet textarea').first().fill('The answer to this note was lost on its way.')
  await page.getByRole('button', { name: /^Put it in the log|^Add it to the log/ }).first().click()
  check('lost answer, a note: may or may not be stored', (await sheetSays([maybe])).includes(maybe))
  await page.getByRole('button', { name: 'Retry' }).click()
  await page.waitForFunction(() => !document.querySelector('.sheet')?.innerText.includes('No answer came.'), null, { polling: 100 })
  await wait(500)
  await twice('a note', '/api/notes', before, 1)
  await run('shell.sheetFrame.closeAll()')

  // A body can die on the way to it. The page then says so and offers another one, and so does this.
  for (let i = 0; i < 5; i++) {
    posts.length = 0
    lost.delete('/api/watches')
    before = await total()
    await run('app.deselect(); shell.open("watch")')
    await page.getByRole('button', { name: /Pick one/ }).click()
    check('lost answer, the opening of a watch: may have been opened', (await sheetSays(['A watch may have been opened.'])).includes('A watch may have been opened.'))
    await page.getByRole('button', { name: 'Retry' }).click()
    await page.waitForSelector('.watch:is([data-phase="watching"], [data-phase="question"], [data-phase="offer"])')
    if (await page.locator('.watch[data-phase="offer"]').count() === 0) break
    console.log(`note: ${(await sheetWords()).match(/[^.]*no longer awake[^.]*\./)?.[0].trim() ?? 'back at the offer'} Another watch`)
    await run('shell.sheetFrame.closeAll()')
    await wait(500)
  }
  await twice('the opening of a watch', '/api/watches', before, 1)
  if (await page.locator('.watch[data-phase="watching"]').count()) {
    await drawn(2)
    const ring = await run(`const c = document.querySelector('#marks circle'), s = app.followed !== null && app.shows(app.followed) ? app.screenOf(app.centreOf(app.followed)) : null
      return { shown: s !== null, off: s && c ? Math.hypot(c.cx.baseVal.value - s.x, c.cy.baseVal.value - s.y) : null }`)
    check('the watched body has a ring, among others that may lie beside it', !ring.shown || (ring.off !== null && ring.off < 12), JSON.stringify(ring))
  }
  await page.waitForSelector('.watch[data-phase="question"], .watch[data-phase="done"]')
  await page.keyboard.press('3')
  await page.getByRole('button', { name: 'Put it in the log' }).click()
  check('lost answer, a watch: may or may not be stored', (await sheetSays([maybe])).includes(maybe))
  await page.getByRole('button', { name: 'Retry' }).click()
  await page.waitForSelector('.watch[data-phase="done"]')
  check('and Retry shows what was measured', /is in the log/.test(await sheetWords()), (await sheetWords()).slice(0, 260))
  await twice('the answer of a watch', '/api/watch/', before, 2)
  if (out) await page.screenshot({ path: join(out, 'lost-watch.png') })
  await page.goto('about:blank')
  losing = false
}

// ---------------------------------------------------------------- a prepared world

async function prepared() {
  if ((await (await fetch(`${values.url}/api/health`)).json()).qa?.world !== 999) {
    console.log('note: no prepared world is open on this server, nothing tried')
    return
  }
  const sent = []
  await asPerson('world=999', sent)
  check('nothing is stored about a prepared world', await run('return shell.mayStore') === false)
  await page.waitForFunction(() => !document.getElementById('prepared').hidden)
  const rows = await run(`return [...document.querySelectorAll('#place-list button')].map((b) => b.querySelector('b').textContent)`)
  check('the way back is the first row of the list', rows[0] === 'Back to the living world', rows.slice(0, 3).join(' | '))
  const line = await page.locator('#prepared-line').innerText()
  check('and stands under the title', line.replace(/\s+/g, ' ') === 'This is a prepared world. Back to the living world', line)
  if (out) await page.screenshot({ path: join(out, 'prepared.png') })
  await page.click('#to-living')
  await page.waitForFunction(() => window.observatory?.world.id === 0 && !new URLSearchParams(location.search).has('world'))
  await settle()
  check('it leads to the living world', await run('return app.world.id') === 0 && await page.locator('#prepared-line').isHidden())
  check('and nothing was sent', sent.length === 0, JSON.stringify(sent))
}

// ---------------------------------------------------------------- layout

const BLOCKS = ['.masthead', '#rooms', '#scale', '#natural', '#sentence', '#offers', '#acts', '.zoom', '#card', '.sheet']
/** Blocks that cover each other, or leave the window. A sheet lies over the card and the slider on purpose. */
const clashes = () => run(`
  const shown = (e) => e && e.checkVisibility({ opacityProperty: true, visibilityProperty: true }) && e.getClientRects().length > 0
  const boxes = arg.flatMap((q) => { const e = document.querySelector(q); if (!shown(e) || e.textContent.trim() + (q === '#scale' ? 'x' : '') === '') return []
    const r = e.getBoundingClientRect(); return [{ q, l: r.left, t: r.top, r: r.right, b: r.bottom }] })
  const bad = []
  for (const a of boxes) {
    if (a.l < -1 || a.t < -1 || a.r > innerWidth + 1 || a.b > innerHeight + 1) bad.push(a.q + ' leaves the window')
    for (const b of boxes) if (a.q < b.q && Math.min(a.r, b.r) - Math.max(a.l, b.l) > 1 && Math.min(a.b, b.b) - Math.max(a.t, b.t) > 1) bad.push(a.q + ' and ' + b.q)
  }
  for (const e of document.querySelectorAll('button, dd, dt, h1, h2, p')) if (shown(e) && !e.closest('.unseen') && e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).display !== 'inline') bad.push('cut: ' + e.textContent.slice(0, 30))
  return { boxes: boxes.map((b) => b.q), bad }`, BLOCKS)

async function layout() {
  await fresh()
  await open('pixels=0.02&texture=0')
  const longest = [
    'People wrote this planet’s physics and placed 16 single cells. Nobody has designed a body since.',
    'At tick 199,999 of its time this planet held 8,192 living bodies and 65,536 dormant ones.',
    'It has lived for 213 seconds of its own time. One such second takes 12.5 seconds to watch.',
    'People have looked at this place in 999 earlier visits. The last was on 25 September 2026.',
    'Behind this body is a line of parents without a gap. 999 of them are on record.',
  ]
  const id = await run('return app.bedScenes[0].cell')
  const cdp = await page.context().newCDPSession(page)
  // The last two are what a person gets who sets text to 200 %, and who zooms the page to 200 %.
  for (const [size, how] of [['1280x720', ''], ['1920x1080', ''], ['3840x2160', ''], ['1280x720', 'text at 200 %'], ['640x360', 'zoom 200 %']]) {
    const [w, h] = size.split('x').map(Number)
    await page.setViewportSize({ width: w, height: h })
    await cdp.send('Page.setFontSizes', { fontSizes: { standard: how.startsWith('text') ? 32 : 16, fixed: how.startsWith('text') ? 26 : 13 } })
    const name = how ? `${size}, ${how}` : size
    const states = [
      ['planet', `app.go('planet', true)`],
      ['among bodies', `app.visit(${id}, true)`],
      ['with a card', `app.select(app.placed.filter((p) => app.shows(p.creature.id))[0]?.creature.id ?? app.liveCell(${id}).creatures[0].id, true); await app.hud.card.loaded`],
      ['with a sheet', `document.querySelector('[data-room="help"]').click()`],
    ]
    for (const [state, code] of states) {
      await run(`${code}; shell.fade.touch()`)
      if (state !== 'with a sheet') await settle()
      await run('app.hud.narration.say(arg, true)', longest[0])
      // An open sheet has the word; a card does in a small window.
      const covered = state === 'with a sheet' || (state === 'with a card' && await run(`return matchMedia('(max-width: 56em)').matches`))
      let found = null
      for (let i = 0; i < 20; i++) {
        await wait(250)
        await run('shell.fade.touch()')
        found = await clashes()
        // The interface may just be coming back from its rest.
        if (i > 2 && (covered || found.boxes.includes('#sentence'))) break
      }
      const { boxes, bad } = found
      check(`${name}, ${state}: nothing overlaps`, bad.length === 0 && boxes.includes('#scale') && boxes.includes('#sentence') !== covered, bad.length > 0 ? bad.join('; ') : boxes.join(' '))
      if (!covered) {
        const lines = await run(`const e = document.getElementById('sentence'), s = getComputedStyle(e), was = e.textContent
          const lines = arg.map((words) => { e.textContent = words
            return Math.round((e.clientHeight - parseFloat(s.paddingTop) - parseFloat(s.paddingBottom)) / parseFloat(s.lineHeight)) })
          e.textContent = was
          return lines`, longest)
        check(`${name}, ${state}: no sentence has more than two lines`, lines.every((n) => n <= 2), lines.join(' '))
      }
      if (out) await page.screenshot({ path: join(out, `layout-${name.replace(/[^\w]+/g, '-')}-${state.replace(/ /g, '-')}.png`) })
    }
    await page.keyboard.press('Escape')
    await run('app.deselect()')
  }
  await fresh({ viewport: { width: 390, height: 844 }, hasTouch: true })
  await open('pixels=0.02&texture=0')
  const apart = await run(`const range = document.createRange(); range.selectNodeContents(document.querySelector('h1'))
    return document.querySelector('#rooms').getBoundingClientRect().left - range.getBoundingClientRect().right`)
  check('telephone: the name does not touch the rooms', apart >= 0, `${apart.toFixed(0)} px between them`)
  await page.tap('#fold-places')
  await page.tap('#place-list button:has-text("The vents")')
  check('telephone: the list goes when a place is chosen', await page.getAttribute('#fold-places', 'aria-expanded') === 'false')
  await page.waitForFunction(() => window.observatory.hud.narration.now !== null, null, { polling: 100 })
  await run('shell.fade.touch()')
  await wait(500)
  check('telephone: the words of the place can be read', await page.isVisible('#sentence'), await page.textContent('#sentence'))
  const whole = await run(`const id = Number(app.placed.filter((p) => app.shows(p.creature.id))[0].creature.id)
    await shell.go({ to: 'body', id, cell: ${id} }, { cut: true })
    const p = app.placed.find((q) => Number(q.creature.id) === id)
    app.draw(app.renderer, performance.now())
    const r = p.radius * app.hud.bar.pixels / app.hud.bar.metres
    const { x } = app.screenOf(p.centre)
    return [x - r, x + r]`)
  check('telephone: a body fits into the width', whole[0] >= 0 && whole[1] <= 390, whole.map((v) => v.toFixed(0)).join(' to '))
}

try {
  if (parts.has('opening')) await firstMinute()
  if (parts.has('sources')) await withoutSources()
  if (parts.has('skip')) await skipping()
  if (parts.has('still')) await still()
  if (parts.has('empty')) await nobody()
  if (parts.has('mouse')) await mouse()
  if (parts.has('keys')) await keyboard()
  if (parts.has('person')) await person()
  if (parts.has('old')) await oldServer()
  if (parts.has('lost')) await lostAnswers()
  if (parts.has('prepared')) await prepared()
  if (parts.has('layout')) await layout()
} catch (e) {
  problems.push(`stopped: ${e.stack}`)
}
await browser.close()
if (problems.length > 0) {
  console.error(`${problems.length} problem(s):`)
  for (const p of problems) console.error(`  ${p}`)
  process.exit(1)
}
console.log('every control answered')
