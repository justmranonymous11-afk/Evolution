// Opens every sheet in every state on the test page, works it with the keyboard, and fails if it does
// not answer as it should. The answers are the example answers of the contract and two whole lines from
// real history files, not a running world.
//
//   npx vite --port 5821        (in another shell; the test page is not part of the build)
//   node scripts/sheets.mjs [--url http://127.0.0.1:5821] [--size 1600x900] [--only line-cut,method]
//                           [--out <folder>] [--fonts <folder>] [--timeout 120]
//
// --fonts serves the font files from a folder while they are not in public/fonts.
import { existsSync, mkdirSync } from 'node:fs'
import { createRequire } from 'node:module'
import { basename, join, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const { chromium } = createRequire(import.meta.url)('playwright')
const { values } = parseArgs({
  options: {
    url: { type: 'string', default: 'http://127.0.0.1:5821' },
    size: { type: 'string', default: '1600x900' },
    only: { type: 'string', default: '' },
    out: { type: 'string', default: '' },
    fonts: { type: 'string', default: '' },
    timeout: { type: 'string', default: '120' },
  },
})
const [width, height] = values.size.split('x').map(Number)
const only = values.only === '' ? null : values.only.split(',')

const problems = []
let part = ''
const check = (what, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${part}: ${what}${detail === '' ? '' : `: ${detail}`}`)
  if (!ok) problems.push(`${part}: ${what}`)
}
if (values.out) mkdirSync(resolve(values.out), { recursive: true })

const browser = await chromium.launch({ args: ['--disable-gpu'] })
let context = null
let page = null
/** A fresh page on one case. `like` are the settings of a person's machine. */
async function visit(query, like = {}) {
  await context?.close()
  context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1, ...like })
  page = await context.newPage()
  page.setDefaultTimeout(Number(values.timeout) * 1000)
  if (values.fonts) {
    await page.route('**/fonts/*.woff2', (r) => {
      const path = join(resolve(values.fonts), basename(new URL(r.request().url()).pathname))
      return existsSync(path) ? r.fulfill({ path, contentType: 'font/woff2' }) : r.abort()
    })
  }
  page.on('console', (m) => {
    if (['error', 'warning'].includes(m.type()) && !/Failed to load resource|fonts\//.test(m.text())) problems.push(`${part}: console: ${m.text()}`)
  })
  page.on('pageerror', (e) => problems.push(`${part}: page error: ${e.stack ?? e}`))
  await page.goto(`${values.url}/test/sheets/page/index.html?${query}`)
  await page.waitForFunction(() => window.sheetsTest)
  await page.evaluate(() => document.fonts.ready.then(() => {}))
}
const shot = async (name, still = true) => {
  if (!values.out) return
  // Every drawing that is in the window is there, except while bodies go by.
  if (still) await page.waitForFunction(() => [...document.querySelectorAll(':is(.sheet, #picture):not([hidden]) canvas.portrait')].every((c) => {
    const box = c.getBoundingClientRect()
    return c.dataset.drawn !== undefined || box.bottom < 0 || box.top > innerHeight
  }))
  await page.waitForTimeout(250)
  await page.screenshot({ path: join(resolve(values.out), `${name}.png`) })
}
const text = (selector) => page.evaluate((s) => document.querySelector(s)?.innerText.replace(/\s+/g, ' ').trim() ?? null, selector)
const focus = () => page.evaluate(() => {
  const e = document.activeElement
  return e === document.body ? 'nothing' : (e.dataset.figure ?? e.innerText).replace(/\s+/g, ' ').trim()
})
const said = () => text('.line-words')
const waitFor = (selector, has) => page.waitForFunction(([s, h]) => document.querySelector(s)?.innerText.replace(/\s+/g, ' ').includes(h), [selector, has])
/** Presses Tab until the focus is on the button with this text, as a person without a mouse would. */
async function tabTo(name) {
  for (let i = 0; i < 80; i++) {
    if ((await focus()).startsWith(name)) return true
    await page.keyboard.press('Tab')
  }
  return false
}
async function openLine() {
  await tabTo('Follow its line back')
  await page.keyboard.press('Enter')
  await page.waitForSelector('[data-sheet="line"]')
}
const ready = () => page.waitForSelector('.line-stop')
/** Presses a key and lets the cut happen. */
async function press(key, times = 1) {
  for (let i = 0; i < times; i++) {
    await page.keyboard.press(key)
    await page.waitForTimeout(180)
  }
}
/** Controls smaller than 24 px, and anything that is wider than the sheet. */
const sizes = () => page.evaluate(() => {
  const sheet = document.querySelector('.sheet:not([hidden])')
  const small = [...sheet.querySelectorAll('button, a[href], summary')].filter((e) => e.getClientRects().length > 0 && !e.matches('.sheet p a, .sheet dd a'))
    .map((e) => [e.innerText.trim() || e.ariaLabel, ...[e.getBoundingClientRect()].map((b) => [Math.round(b.width * 10) / 10, Math.round(b.height * 10) / 10])[0]])
    .filter(([, w, h]) => Math.min(w, h) < 24)
  const body = sheet.querySelector('.sheet-body')
  return { small, wide: body.scrollWidth - body.clientWidth }
})
async function measure(what = '') {
  const { small, wide } = await sizes()
  // A short number inside a sentence may be narrow (the rule excepts targets in a sentence), not low.
  const bad = small.filter(([, w, h]) => h < 24 || (w < 24 && h < 24))
  check(`targets are 24 px or more${what}`, bad.length === 0, bad.map((b) => b.join(' ')).join('; '))
  check(`nothing is wider than the sheet${what}`, wide <= 0, `${wide} px`)
}
const cuts = () => page.evaluate(() => window.sheetsTest.cuts)

const parts = {
  async 'line-founder'() {
    await visit('case=line-founder')
    await shot('00_test_page')
    await openLine()
    await ready()
    check('the main button has the focus', (await focus()).startsWith('Hold to go back'), await focus())
    check('the first sentence counts the recorded parents', (await said()) === 'Behind it is a line of parents without a gap. 12 of them are on record.', await said())
    await shot('line_founder_now')
    await measure()
    await press('ArrowDown')
    check('a stop names the body', (await said()) === 'The same body at tick 9,000: organism 4,313, 7 parts.', await said())
    await press('End')
    const founder = 'Organism 7, tick 0. One of 16 single cells placed here by people. The line starts here.'
    check('a founder ends the line', (await said()) === founder, await said())
    const read = await page.evaluate(() => document.querySelector('.sheet .unseen[role=status]').textContent)
    check('the end is read out', read === founder, read)
    await shot('line_founder_end')
    await press('Home')
    check('Home goes back to now', (await said()).startsWith('Behind it'))
    await tabTo('Table')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.line-window table')
    check('the table has every step', await page.evaluate(() => document.querySelectorAll('.line-window tbody tr').length) === 13)
    await shot('line_founder_table')
    await page.keyboard.press('Escape')
    check('Escape closes it', await page.locator('[data-sheet]').count() === 0)
    check('the focus goes back to the button', (await focus()) === 'Follow its line back', await focus())
    check('the camera is free again', await page.evaluate(() => document.querySelector('#picture').hidden))
  },

  async 'line-cut'() {
    await visit('case=line-cut')
    await openLine()
    await ready()
    await shot('line_cut_now')
    await press('ArrowDown', 2)
    const stop = 'Its ancestor at tick 40,960: organism 87,891, 29 parts. 8 steps back.'
    check('an ancestor in a stored copy', (await said()) === stop, await said())
    check('the picture is that ancestor, and says so', (await text('#picture figcaption')) === 'Tick 40,960. Stored picture, not live.', await text('#picture figcaption'))
    await shot('line_cut_ancestor')
    await tabTo('Follow the other parent')
    await page.keyboard.press('Enter')
    await waitFor('.line-words', '87,889')
    check('the other parent, in the same copy, was dormant', (await said()) === 'Its ancestor at tick 40,960: organism 87,889. 9 steps back. Dormant here. There is no body to show.', await said())
    check('which parent is followed is said', (await text('.line-about')).startsWith('This follows the second parent where there is one.'), await text('.line-about'))
    await shot('line_other_parent_dormant')
    await tabTo('Follow the first parent')
    await page.keyboard.press('Enter')
    await waitFor('.line-words', '87,891')
    await press('End')
    check('the record is cut, and there were more', /^The record of this world starts at tick 40,000\. 14 steps back are recorded\. There were more: it is generation [\d,]+\.$/.test(await said()), await said())
    await shot('line_cut_end')
    // A number on the sheet opens its method on top, and gives the sheet back as it was.
    await page.evaluate(() => document.querySelector('.line-words button[data-figure="line_steps"]').focus())
    await page.keyboard.press('Enter')
    await page.waitForSelector('[data-sheet="method"] .origin')
    await shot('method_over_line')
    await page.keyboard.press('Escape')
    check('Escape closes only the method sheet', await page.locator('[data-sheet="line"]').isVisible())
    check('the focus is on the number again', (await focus()) === 'line_steps', await focus())
    check('the line stands where it stood', (await said()).startsWith('The record of this world starts'))
  },

  async 'line-hold'() {
    await visit('case=line-long')
    await openLine()
    await ready()
    await page.keyboard.down(' ')
    await page.waitForFunction(() => window.sheetsTest.cuts.length > 8)
    await shot('line_hold_running', false)
    check('the count runs', /^\d+ steps? back/.test(await said()), await said())
    await page.keyboard.up(' ')
    // A picture of the page takes longer than the whole run, so a new one for the release.
    await press('Home')
    const before = (await cuts()).length
    await page.keyboard.down(' ')
    await page.waitForFunction((c) => window.sheetsTest.cuts.length > c + 5, before)
    await page.keyboard.up(' ')
    await page.waitForFunction(() => !document.querySelector('.line-count'))
    const at = await said()
    check('a release rests on a stop', /^Its ancestor at tick /.test(at), at)
    await shot('line_hold_released')
    await page.waitForTimeout(600)
    check('and stays there', (await said()) === at)
    await page.keyboard.down(' ')
    await waitFor('.line-words', 'steps back')
    await page.waitForFunction(() => window.sheetsTest.cuts.at(-1).tick === 8192)
    await page.keyboard.up(' ')
    const all = (await cuts()).slice(before)
    const gaps = all.slice(1).map((c, i) => c.at - all[i].at)
    check('at most 8 cuts a second', Math.min(...gaps) >= 124, `shortest ${Math.min(...gaps).toFixed(0)} ms, ${gaps.length} cuts`)
    const ticks = all.filter((c) => c.tick >= 0).map((c) => c.tick)
    check('no stored copy is left out', ticks.every((t, i) => i === 0 || t === ticks[i - 1] || t === ticks[i - 1] - 8192))
    // With a pointer, on the button.
    await press('Home')
    await page.hover('.hold')
    await page.mouse.down()
    await page.waitForTimeout(900)
    await page.mouse.up()
    await page.waitForFunction(() => !document.querySelector('.line-count'))
    check('the button can be held too', /^Its ancestor|^The same body/.test(await said()), await said())
    // Looking around with the wheel, without going there.
    const stood = await said()
    await page.mouse.move(width - 100, height - 200)
    for (let i = 0; i < 12; i++) await page.mouse.wheel(0, 150)
    await page.waitForFunction(() => [...document.querySelectorAll('.line-stop canvas')].filter((c) => {
      const b = c.getBoundingClientRect()
      return b.top > 260 && b.bottom < innerHeight - 60
    }).length > 0)
    check('scrolling looks ahead and does not move the picture', (await said()) === stood)
    await page.click('.line-stop:has(canvas):not([aria-current])')
    await page.waitForTimeout(200)
    const clicked = await said()
    check('a click goes to a stop', clicked !== stood && /^Its ancestor|^The same body/.test(clicked), clicked)
    await page.keyboard.press(' ')
    await page.waitForFunction((t) => !document.querySelector('.line-count') && document.querySelector('.line-words').innerText.replace(/\s+/g, ' ').trim() !== t, clicked)
    check('Space goes on from there', true, await said())
  },

  async 'line-pages'() {
    await visit('case=line-pages&wait=1500')
    await openLine()
    await page.waitForSelector('.sheet-body .state')
    await shot('line_loading')
    await ready()
    check('the thread draws from the top while pages arrive', (await text('.line-tail')) === 'Waiting for the server record', await text('.line-tail'))
    await shot('line_pages_arriving')
    await waitFor('.line-stops', 'The record starts here')
    check('all pages are joined', await page.evaluate(() => document.querySelector('.line-strand:not(.bright) .knots').getAttribute('d').match(/M/g).length) === 15)
    await press('End')
    await press('ArrowUp')
    await tabTo('Follow the other parent')
    await page.keyboard.press('Enter')
    await waitFor('.line-words', '87,353')
    check('the other parent keeps the copy, on a later page too', (await said()) === 'Its ancestor at tick 40,000: organism 87,353, 4 parts. 10 steps back.', await said())
    await visit('case=line-pages-offline')
    await openLine()
    await page.waitForSelector('.line-tail .failed')
    check('a page that fails says so at its place', (await text('.line-tail')).startsWith('The family record does not answer.'), await text('.line-tail'))
    await shot('line_pages_offline')
  },

  async 'line-states'() {
    for (const [name, words] of [
      ['line-dormant', null], ['line-vent', null], ['line-no-bodies', null],
      ['line-offline', 'The family record does not answer.'], ['line-no-connection', 'The family record does not answer.'],
      ['line-old-server', 'The family record does not answer.'], ['line-not-on-record', ''], ['line-loading', 'Waiting for the server record'],
    ]) {
      await visit(`case=${name}`)
      await openLine()
      await page.waitForSelector(words === null ? '.line-stop' : '.sheet-body .state')
      if (words !== null) {
        check(name, (await said()).startsWith(words), await said())
        await measure(`, ${name}`)
      } else {
        if (name === 'line-dormant') await press('ArrowDown')
        else await press('End')
        const all = `${await said()} ${await text('.line-tail')}`
        const wanted = {
          'line-dormant': 'Dormant here. There is no body to show.',
          'line-vent': 'This cell formed at a vent at tick 6,200, from chemicals, when nothing else was alive.',
          'line-no-bodies': 'Bodies were not stored before tick',
        }[name]
        check(name, all.includes(wanted), all)
      }
      await shot(name.replaceAll('-', '_'))
    }
  },

  async 'line-ways'() {
    // Reduced motion: still pictures and a button for the next one.
    await visit('case=line-cut', { reducedMotion: 'reduce' })
    await openLine()
    await ready()
    check('reduced motion gives a button for the next picture', (await focus()).startsWith('Next'), await focus())
    await page.keyboard.press(' ')
    await page.waitForTimeout(200)
    check('Space shows the next one', (await said()).startsWith('The same body at tick 49,152'), await said())
    check('no animation runs', await page.evaluate(() => document.getAnimations().length) === 0)
    await shot('line_reduced_motion')
    // Without the planet the sheet has a picture of its own.
    await visit('case=line-cut&flat=1')
    await openLine()
    await ready()
    await press('ArrowDown', 2)
    await shot('line_without_planet')
    await press('Home')
    await page.keyboard.down(' ')
    await page.waitForFunction(() => document.querySelector('.line-stage canvas'))
    check('the picture in the sheet is never empty while it runs', await page.evaluate(() => {
      const c = document.querySelector('.line-stage canvas')
      return c.getContext('2d').getImageData(0, 0, c.width, c.height).data.some((v, i) => i % 4 === 3 && v > 0)
    }))
    await page.keyboard.up(' ')
    await press('Home')
    await press('ArrowDown', 2)
    check('the picture in the sheet is named', /^Body of organism 87,891 at tick 40,960, 29 parts$/.test(await page.getAttribute('.line-stage canvas', 'aria-label')))
    // A narrow screen, and text at twice its size.
    await visit('case=line-cut', { viewport: { width: 390, height: 844 }, hasTouch: true })
    await openLine()
    await ready()
    await press('ArrowDown', 2)
    await measure(', narrow')
    await shot('line_narrow')
    await visit('case=line-cut')
    await page.evaluate(() => { document.documentElement.style.fontSize = `${2 * parseFloat(getComputedStyle(document.documentElement).fontSize)}px` })
    await openLine()
    await ready()
    await press('ArrowDown', 2)
    await measure(', text at 200 %')
    await shot('line_text_200')
    await visit('case=line-cut', { forcedColors: 'active' })
    await openLine()
    await ready()
    await press('ArrowDown', 2)
    await shot('line_forced_colours')
  },

  async method() {
    await visit('case=method')
    check('a number is reached with Tab', await tabTo('organism_own_speed'))
    await page.keyboard.press('Enter')
    await page.waitForSelector('[data-sheet="method"] .method-block')
    await shot('method')
    const body = await text('.sheet-body')
    check('it starts with the value', body.startsWith('Own speed 0.573 mm/s at tick 40,960'), body.slice(0, 60))
    const order = ['Unit', 'What is counted', 'What it does not mean', 'Where it is computed', 'Which check covers it', 'Raw answer', 'Limits and scale factors', 'Where this world comes from']
    const places = order.map((o) => body.indexOf(o))
    check('it keeps the order of the plan', places.every((p, i) => p > (places[i - 1] ?? 0)), places.join(' '))
    check('it says where the world comes from', body.includes('Where this world comes from'))
    await measure()
    await page.evaluate(() => { document.querySelector('.origin').scrollIntoView() })
    await shot('method_origin')
    await page.keyboard.press('Escape')
    check('the focus goes back to the number', (await focus()) === 'organism_own_speed', await focus())
    await visit('case=method', { viewport: { width: 390, height: 844 } })
    await tabTo('organism_own_speed')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.method-block')
    await measure(', narrow')
    await shot('method_narrow')
    for (const [name, words] of [['method-offline', 'The description did not load'], ['method-loading', 'Waiting for the server record']]) {
      await visit(`case=${name}`)
      await tabTo('organism_own_speed')
      await page.keyboard.press('Enter')
      await waitFor('.sheet-body', words)
      check(name, (await text('.sheet-body')).startsWith('Own speed 0.573 mm/s'), await text('.sheet-body'))
      await shot(name.replaceAll('-', '_'))
    }
    await visit('case=method-no-check')
    await tabTo('living')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.method-block')
    await shot('method_no_check')
  },

  async chart() {
    await visit('case=chart')
    await page.waitForSelector('.plot svg')
    await shot('chart')
    await page.evaluate(() => document.querySelector('.plot').focus())
    await press('ArrowRight', 3)
    const read = await text('.readout')
    check('the arrow keys read the chart', /\d/.test(read ?? ''), read)
    await shot('chart_read_by_keyboard')
    await tabTo('Table')
    await page.keyboard.press('Enter')
    await page.waitForSelector('#chart table')
    check('the table replaces the drawing', !(await page.locator('.plot svg').isVisible()))
    await shot('chart_table')
  },

  async fate() {
    await visit('case=fate')
    const all = await page.evaluate(() => [...document.querySelectorAll('.fate')].map((p) => p.innerText.replace(/\s+/g, ' ').trim()))
    check('five fates give their sentences', all.length >= 5, all.join(' | '))
    await shot('fate_words')
  },
}
for (const [name, run] of Object.entries(parts)) {
  if (only && !only.includes(name)) continue
  part = name
  try {
    await run()
  } catch (e) {
    problems.push(`${name}: ${e.message}`)
    console.log(`FAIL ${name}: ${e.message}`)
    if (values.out) await page?.screenshot({ path: join(resolve(values.out), `failed_${name}.png`) }).catch(() => {})
  }
}
await browser.close()
console.log(problems.length === 0 ? 'All sheets answer as they should.' : `${problems.length} problems:\n${problems.join('\n')}`)
process.exit(problems.length === 0 ? 0 : 1)
