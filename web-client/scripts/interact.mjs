// Works a running observatory with a real mouse and keyboard and fails if it does not answer as it should.
//
//   node scripts/interact.mjs [--url http://127.0.0.1:4173] [--world 0] [--size 1280x720] [--pixels 0.4]
//                             [--out <folder>] [--timeout 600]
//
// --pixels is the resolution of the picture only: a software rasteriser needs seconds for a full one.
// With --out it also leaves a flight from the planet to the sea bed there, eight pictures in full resolution.
import { mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const { chromium } = createRequire(import.meta.url)('playwright')
const { values } = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:4173' },
    world: { type: 'string', default: '0' },
    size: { type: 'string', default: '1280x720' },
    pixels: { type: 'string', default: '0.4' },
    out: { type: 'string', default: '' },
    timeout: { type: 'string', default: '600' },
  },
})
const [width, height] = values.size.split('x').map(Number)
const FLIGHT_FRAMES = 8

const problems = []
const check = (what, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}${detail === '' ? '' : `: ${detail}`}`)
  if (!ok) problems.push(what)
}

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
})
const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1, hasTouch: true })
page.setDefaultTimeout(Number(values.timeout) * 1000)
page.on('console', (m) => {
  // A failed request is judged below, where its address and status are known.
  if (/GPU stall due to ReadPixels|^Failed to load resource/.test(m.text())) return
  if (['error', 'warning'].includes(m.type())) problems.push(`console: ${m.text()}`)
})
page.on('pageerror', (e) => problems.push(`page error: ${e.stack ?? e}`))
page.on('requestfailed', (r) => {
  if (r.failure()?.errorText !== 'net::ERR_ABORTED') problems.push(`request failed: ${r.url()} ${r.failure()?.errorText}`)
})
/** Organisms the server no longer had when the page asked for their record. */
const missing = []
page.on('response', (r) => {
  if (r.status() < 400) return
  const id = r.status() === 404 && r.url().match(/\/api\/organism\/\d+\/(\d+)$/)?.[1]
  // In a running world the organism on the card may die. Then the stream has to lose it as well.
  if (id) missing.push(page.waitForFunction((n) => !window.observatory.world.life.newest?.creatures.has(BigInt(n)), id, { polling: 200, timeout: 60_000 })
    .then(() => console.log(`note: organism ${id} died while it was selected`), () => problems.push(`status 404: ${r.url()}, still in the stream`)))
  else problems.push(`status ${r.status()}: ${r.url()}`)
})

const settle = () => page.waitForFunction(
  () => window.observatory?.settled && window.observatory.census, null, { polling: 100 })
const run = (code, arg) => page.evaluate(`(async (arg) => { const app = window.observatory; ${code} })(${JSON.stringify(arg ?? null)})`)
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

try {
  await open(`pixels=${values.pixels}`)
  const start = await view()
  check('starts with the whole planet', start.distance > 200, `${start.distance.toFixed(0)} m away`)

  // Drag: the ground stays under the pointer.
  const mid = [width / 2, height / 2 - 20]
  const grip = await run('return app.groundAt(arg[0], arg[1])', mid)
  await page.mouse.move(...mid)
  await page.mouse.down()
  await page.mouse.move(mid[0] + 60, mid[1] + 25, { steps: 4 })
  await page.mouse.move(mid[0] + 120, mid[1] + 50, { steps: 4 })
  await page.mouse.up()
  await settle()
  const at = await onScreen(grip)
  const off = at ? Math.hypot(at[0] - mid[0] - 120, at[1] - mid[1] - 50) : Infinity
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
        if (p && p.x > 0.3 * w && p.x < 0.7 * w && p.y > 0.2 * h && p.y < 0.8 * h) return { cell: s.cell, x: p.x, y: p.y, up }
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
  const seen = await overview()
  await page.mouse.move(seen.x, seen.y)
  await descend('the wheel', seen, async () => {
    await page.mouse.wheel(0, -240)
    await page.mouse.wheel(0, -240)
  })
  const wide = await run(`return document.getElementById('place-list').classList.contains('folded')`)
  check('the list of places is folded near organisms', wide)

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

  // Click on a creature.
  await run('app.visit(arg, true)', seen.cell)
  await settle()
  const who = await run(`const w = app.canvas.clientWidth, h = app.canvas.clientHeight
    return app.renderer.creatures.placed.filter((p) => p.mesh).map((p) => ({ id: String(p.creature.id), s: app.screenOf(p.centre), px: p.pixels }))
      .filter((p) => p.s && p.s.x > 260 && p.s.x < w - 40 && p.s.y > 40 && p.s.y < h - 120).sort((a, b) => b.px - a.px)[0] ?? null`)
  if (!who) throw new Error('no organism in the picture')
  await page.mouse.click(who.s.x, who.s.y)
  await settle()
  const chosen = await view()
  const card = await page.locator('#card').innerText()
  check('click selects a creature', chosen.selected !== null && card.includes(`Organism ${chosen.selected}`), `organism ${chosen.selected}`)
  check('and flies to it', chosen.distance < 0.5 && await run('return app.shows(app.selected)'), `${(100 * chosen.distance).toFixed(0)} cm away`)

  // Escape lets go.
  await page.locator('#scene').focus()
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
  const there = await view()
  check('click on a place flies there', there.distance < 60 && angle(there.dir, target) * 80 < 12,
    `${there.distance.toFixed(1)} m away, ${(angle(there.dir, target) * 80).toFixed(1)} m from the point`)

  // Buttons.
  await run('app.visit(arg, true)', seen.cell)
  await settle()
  const plain = await look()
  await page.click('#toggle-lamp')
  await drawn(2)
  await settle()
  check('Lamp button', await page.getAttribute('#toggle-lamp', 'aria-pressed') === 'true' && await run('return app.renderer.lampOn'))
  const lit = await look()
  check('the lamp changes the picture', plain.tiles.some((v, i) => Math.abs(v - lit.tiles[i]) > 2))
  await page.click('#toggle-texture')
  await drawn(2)
  check('Fine texture button', await page.getAttribute('#toggle-texture', 'aria-pressed') === 'false')
  await open(`pixels=${values.pixels}&texture=0`)
  const bare = await look()
  check('texture=0 draws the planet', bare.mean > 15 && bare.white < 0.5, `mean ${bare.mean.toFixed(0)}`)
  check('texture=0 shows on its button', await page.getAttribute('#toggle-texture', 'aria-pressed') === 'false')

  // Land: the picture a click on a continent leads to.
  await open(`pixels=${values.pixels}`)
  await run(`app.go('planet', true)`)
  await settle()
  const coast = await run(`const w = app.canvas.clientWidth, h = app.canvas.clientHeight
    for (let r = 0; r < 0.4; r += 0.02) for (let a = 0; a < 6.2; a += 0.3) {
      const x = w * 0.5 + r * h * Math.cos(a), y = h * 0.5 + r * h * Math.sin(a), d = app.groundAt(x, y)
      if (!d || app.terrain.ground(d) < app.terrain.seaLevelM + 1) continue
      const life = app.nearestLife(app.world.surface.smooth(d).cell), up = life && app.where(life.cell)
      // Where organisms are near, a click leads down to them instead.
      if (!up || up[0] * d[0] + up[1] * d[1] + up[2] * d[2] < Math.cos(6 / app.world.radiusM)) return { x, y, d }
    }
    return null`)
  if (coast) {
    await page.mouse.click(coast.x, coast.y)
    await settle()
    const v = await view()
    const pic = await look()
    check('click on land flies there', v.distance < 60 && angle(v.dir, coast.d) * 80 < 12 && pic.mean > 8 && pic.white < 0.6,
      `${v.distance.toFixed(1)} m away, mean ${pic.mean.toFixed(0)}`)
  } else console.log('note: no land without organisms in sight, click on land not tried')

  if (values.out) {
    const out = resolve(values.out)
    mkdirSync(out, { recursive: true })
    await open('pixels=1')
    // A software rasteriser draws a frame in seconds, so the clock of the camera is moved by hand:
    // the way itself is the one the page flies after a click on the first sea bed of the list.
    await run(`const nav = app.nav, step = nav.update.bind(nav); let held = null
      app.handClock = null
      nav.update = (now) => {
        if (nav.flight && nav.flight !== held) app.handClock = (held = nav.flight).start
        return step(app.handClock ?? now)
      }`)
    await page.locator('#place-list button', { hasText: 'Sea bed' }).first().click()
    await page.waitForFunction(() => window.observatory.arriving === null && window.observatory.nav.flight, null, { polling: 50 })
    await drawn(2)
    const span = await run('const f = app.nav.flight; return f && { start: f.start, ms: f.path.durationMs }')
    if (!span) throw new Error('the flight was over before it was seen')
    let before = null
    for (let i = 0; i < FLIGHT_FRAMES; i++) {
      await run('app.handClock = arg; app.wake()', span.start + (span.ms * (i + 0.001)) / (FLIGHT_FRAMES - 1))
      await drawn(3)
      if (i === FLIGHT_FRAMES - 1) await settle()
      const path = join(out, `${String(i + 1).padStart(2, '0')}.png`)
      const pic = await look(await page.screenshot({ path }))
      const v = await view()
      const near = before === null || (v.distance <= before.distance * 1.001 || before.distance > 100)
      check(`flight ${i + 1}`, pic.mean > 8 && pic.white < 0.45 && pic.black < 0.75 && near,
        `${v.distance.toFixed(2)} m away, mean ${pic.mean.toFixed(0)}, near-white ${(100 * pic.white).toFixed(1)}%, black ${(100 * pic.black).toFixed(0)}%`)
      before = v
    }
  }
} catch (e) {
  problems.push(`stopped: ${e.message}`)
}
await Promise.all(missing)
await browser.close()
if (problems.length > 0) {
  console.error(`${problems.length} problem(s):`)
  for (const p of problems) console.error(`  ${p}`)
  process.exit(1)
}
console.log('every control answered')
