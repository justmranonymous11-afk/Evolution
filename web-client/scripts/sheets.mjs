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
async function tabTo(name, key = 'Tab') {
  for (let i = 0; i < 160; i++) {
    if ((await focus()).startsWith(name)) return true
    await page.keyboard.press(key)
  }
  // Going on would press whatever has the focus.
  throw new Error(`"${name}" is not reached with ${key}; the focus is on "${await focus()}"`)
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
/** What the sheets asked of the picture, and what they sent to the server. */
const did = () => page.evaluate(() => window.sheetsTest.fake.did)
const sent = (path) => page.evaluate((p) => window.sheetsTest.asked.filter((a) => a.method === 'POST' && a.path.startsWith(p)), path)
/** Opens the sheet of a case from the button on the test page, with the keyboard. */
async function openSheet(query, name, button, like = {}) {
  await visit(query, like)
  await tabTo(button)
  await page.keyboard.press('Enter')
  await page.waitForSelector(`[data-sheet="${name}"]`)
}
const body = () => text('.sheet:not([hidden]) .sheet-body')
async function has(words, what = words) {
  const all = await body()
  check(what, all.includes(words), all.includes(words) ? '' : all.slice(0, 300))
}
async function hasNot(words, what) {
  check(what, !(await body()).includes(words))
}
/** The sheet scrolled so that this element stands at its top. */
const scrollTo = (selector) => page.evaluate((s) => { document.querySelector(s)?.scrollIntoView({ block: 'start' }) }, selector)
/** The whole sheet in one picture, however long it is. */
async function whole(name) {
  if (!values.out) return
  const need = await page.evaluate(() => {
    const b = document.querySelector('.sheet:not([hidden]) .sheet-body')
    return innerHeight + b.scrollHeight - b.clientHeight
  })
  if (need > height) await page.setViewportSize({ width: page.viewportSize().width, height: Math.min(need + 4, 6000) })
  await page.waitForTimeout(250)
  await shot(name)
}
/** Rings, spots and words of the focus: whether it can be seen where it is. */
const focusSeen = () => page.evaluate(() => {
  const e = document.activeElement
  return e.matches(':focus-visible') && getComputedStyle(e).outlineStyle !== 'none' && parseFloat(getComputedStyle(e).outlineWidth) >= 1
})

const parts = {
  async 'line-founder'() {
    await visit('case=line-founder')
    await shot('00_test_page')
    await openLine()
    await ready()
    check('the main button has the focus', (await focus()).startsWith('Hold to go back'), await focus())
    check('the first sentence counts the recorded parents', (await said()) === 'Behind organism 4,313 is a line of parents without a gap. 12 of them are on record.', await said())
    await shot('line_founder_now')
    await measure()
    await press('ArrowDown')
    check('a stop names the body', /^The same body at tick 9,000: organism 4,313, 7 parts\. It was in place [\d,]+\.$/.test(await said()), await said())
    await press('End')
    const founder = 'Organism 7, tick 0. One of 16 single cells placed here by people. The line starts here.'
    check('a founder ends the line', (await said()) === founder, await said())
    const read = await page.evaluate(() => document.querySelector('.sheet .unseen[role=status]').textContent)
    check('the end is read out', read === founder, read)
    const back = () => page.getAttribute('.hold', 'aria-disabled')
    check('behind the end is nothing to go back to', await back() === 'true')
    await shot('line_founder_end')
    await press('Home')
    check('Home goes back to now', (await said()).startsWith('Behind organism '))
    check('and from there one can go back again', await back() === 'false')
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
    check('an ancestor in a stored copy, with its place', /^Its ancestor at tick 40,960: organism 87,891, 29 parts\. 8 steps back\. It was in place [\d,]+\.$/.test(await said()), await said())
    check('only the body is called stored', (await text('#picture figcaption')) === 'Tick 40,960. A stored body, not live. The place and the light are of now.', await text('#picture figcaption'))
    await has('The colour of its skin, its energy and its glow are not stored.', 'the sheet says what a stored body lacks')
    await shot('line_cut_ancestor')
    await tabTo('Follow the other parent')
    await page.keyboard.press('Enter')
    await waitFor('.line-words', '87,889')
    check('the other parent, in the same copy, was dormant', /^Its ancestor at tick 40,960: organism 87,889\. 9 steps back\. It was in place [\d,]+\. Dormant here\. There is no body to show\.$/.test(await said()), await said())
    check('which parent is followed is said', (await text('.line-about')).startsWith('This follows the second parent where there is one.'), await text('.line-about'))
    await shot('line_other_parent_dormant')
    await tabTo('Follow the first parent')
    await page.keyboard.press('Enter')
    await waitFor('.line-words', '87,891')
    await press('End')
    check('the record is cut, and there were more', /^The record of this world starts at tick 40,000\. 14 steps back are recorded\. There were more: organism [\d,]+ is generation [\d,]+\.$/.test(await said()), await said())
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
    const [there, next] = [clicked, await said()].map((t) => Number(/at tick ([\d,]+)/.exec(t)?.[1].replaceAll(',', '') ?? NaN))
    check('Space goes on from there', next < there, `${there} to ${next}`)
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
    check('the other parent keeps the copy, on a later page too', /^Its ancestor at tick 40,000: organism 87,353, 4 parts\. 10 steps back\. It was/.test(await said()), await said())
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
      ['line-old-server', 'The family record does not answer.'], ['line-not-on-record', 'Organism 9,380 is not in the record of this world.'], ['line-loading', 'Waiting for the server record'],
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
        const wanted = {
          'line-dormant': 'Dormant here. There is no body to show.',
          'line-vent': 'This cell formed at a vent at tick 6,200, from chemicals, when nothing else was alive.',
          'line-no-bodies': 'Bodies were not stored before tick',
        }[name]
        await waitFor('.line', wanted).catch(() => {})
        const all = `${await said()} ${await text('.line-tail')}`
        check(name, all.includes(wanted), all)
      }
      await shot(name.replaceAll('-', '_'))
    }
    await visit('case=line-genes-unknown')
    await openLine()
    await ready()
    await has('so the genes at birth are not known.', 'genes at birth that are not known are said')
    await shot('line_genes_unknown')
    await tabTo('Table')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.line-window table')
    check('and stand in the table as not known', (await text('.line-window tbody tr'))?.includes('not known'), await text('.line-window tbody tr'))
    await measure(', the table with genes')
    await shot('line_genes_unknown_table')
  },

  async 'line-no-body'() {
    await visit('case=line-no-body')
    await openLine()
    await ready()
    await press('ArrowDown', 2)
    await waitFor('.line-words', 'The stored body did not load.')
    check('the picture is live, and is not called stored', (await text('#picture figcaption')).startsWith('Live'), await text('#picture figcaption'))
    await has('The stored body did not load. The picture shows the living one.', 'a body that did not load is said')
    await shot('line_no_body')
    await tabTo('Retry', 'Shift+Tab').catch(() => tabTo('Retry'))
    await page.evaluate(() => { window.mended = true })
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => document.querySelector('#picture figcaption').textContent.includes('A stored body'))
    await hasNot('did not load', 'Retry brings the body')
    check('the focus is on the main button', (await focus()).startsWith('Hold to go back'), await focus())
  },

  async 'line-ways'() {
    // Reduced motion: still pictures and a button for the next one.
    await visit('case=line-cut', { reducedMotion: 'reduce' })
    await openLine()
    await ready()
    check('reduced motion gives a button for the next picture', (await focus()).startsWith('Next'), await focus())
    await page.keyboard.press(' ')
    await waitFor('.line-words', 'The same body').catch(() => {})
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

  async watch() {
    await openSheet('case=watch', 'watch', 'Look')
    await waitFor('.sheet-body', 'Pick one for me')
    check('the main button has the focus', (await focus()) === 'Pick one for me', await focus())
    await has('The server picks one living body at random. You watch it for 256 ticks, about 20 seconds, and say what you saw.')
    await has('An instrument finds what it was told to look for. You may see something nobody thought of measuring.', 'it says why a person is needed')
    await shot('watch_offer')
    await measure()

    // A whole watch with the keyboard alone.
    await openSheet('case=watch&speed=64', 'watch', 'Look')
    await waitFor('.sheet-body', 'Pick one for me')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'On the way to organism')
    check('the readings are hidden on the way', (await did()).includes('hide'))
    await shot('watch_on_the_way')
    await page.waitForSelector('.watch[data-phase="watching"]')
    await page.waitForTimeout(1500)
    await shot('watch_running')
    const line = await page.evaluate(() => Number(document.querySelector('[role=progressbar]').getAttribute('aria-valuenow')))
    check('a thin line fills', line > 0 && line < 256, line)
    await page.keyboard.press('w')
    check('W does not throw the watch away', await page.locator('.watch[data-phase="watching"]').count() === 1)
    await page.waitForSelector('.watch[data-phase="question"]')
    await waitFor('.sheet-body', 'Did it move by itself?')
    check('nothing measured is shown before the answer', !/\d mm|by its own force/.test(await body()))
    await shot('watch_question')
    await measure(', question')
    await page.keyboard.press('1')
    check('a key chooses, and the words are next', await page.evaluate(() => document.activeElement.matches('textarea')))
    await page.keyboard.type('It bent twice and then let go.')
    await shot('watch_question_chosen')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="done"]')
    const [answer] = await sent('api/watch/')
    check('the answer and the words are sent with the key of this browser', answer?.body.answer === 'moved_by_itself' && answer.body.text === 'It bent twice and then let go.' && /^[0-9a-f]{64}$/.test(answer.key))
    check('the readings are shown again', (await did()).at(-1) !== 'hide' && (await did()).includes('show'), (await did()).join(' '))
    await shot('watch_measured_disagree')
    await whole('watch_measured_disagree_whole')
    await measure(', measured')
    await has('You and the instrument disagree. Both are in the log.', 'a disagreement is said')
    await tabTo('Take another watch')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'Pick one for me')
    check('another one begins at the offer, with the focus', (await focus()) === 'Pick one for me', await focus())
    await page.keyboard.press('Escape')
    await page.waitForFunction(() => !document.querySelector('.sheet:not([hidden])'))
    check('the focus goes back to where it came from', (await focus()).startsWith('Look'), await focus())

    // The other answers.
    await openSheet('case=watch&speed=128', 'watch', 'Look')
    await waitFor('.sheet-body', 'Pick one for me')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="question"]')
    await page.keyboard.press('2')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="done"]')
    await shot('watch_measured_agree')

    // Left early.
    await openSheet('case=watch&speed=32', 'watch', 'Look')
    await waitFor('.sheet-body', 'Pick one for me')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="watching"]')
    await page.keyboard.press('Escape')
    await page.waitForTimeout(400)
    const [left] = await sent('api/watch/')
    check('a watch that is left is stored as not finished', left?.body.answer === 'not_finished', JSON.stringify(left?.body))
    check('leaving shows the readings and lets the body go', (await did()).includes('show') && (await did()).includes('let go'), (await did()).join(' '))
  },

  async 'watch-states'() {
    /** Through the ticks of a watch, then one of the answers. */
    const answer = async (key, start = true) => {
      if (start) await page.keyboard.press('Enter')
      await page.waitForSelector('.watch[data-phase="question"]')
      await page.keyboard.press(key)
      await tabTo('Put it in the log')
      await page.keyboard.press('Enter')
    }
    const begin = async (name, speed = 64) => {
      await openSheet(`case=${name}&speed=${speed}`, 'watch', 'Look')
      await waitFor('.sheet-body', 'Pick one for me')
      await page.waitForTimeout(300)
    }
    await begin('watch-died')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'It died while you were watching')
    await shot('watch_died')
    await has('It died while you were watching, at tick 41,056. That is a complete watch.')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="done"]')
    await shot('watch_died_done')
    check('died is the answer', (await sent('api/watch/'))[0]?.body.answer === 'died')

    await begin('watch-dormant', 16)
    await page.keyboard.press('Enter')
    await waitFor('.watch-tell', 'The body of this watch is dormant. It keeps its number and may wake.')
    check('an empty picture has a reason, and the watch goes on', await page.locator('.watch[data-phase="watching"]').count() === 1)
    await shot('watch_dormant')
    await page.waitForSelector('.watch[data-phase="question"]')
    await has('The body of this watch is dormant.', 'the question says which body is meant when it is not in the picture any more')
    await shot('watch_dormant_question')
    await answer('2', false)
    await page.waitForSelector('.watch[data-phase="done"]')
    await has('The body did not stay awake for the whole watch, so there is no measurement.', 'and why nothing was measured')
    await shot('watch_dormant_done')

    await begin('watch-stayed', 128)
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="question"]')
    await answer('3', false)
    await page.waitForSelector('.watch[data-phase="done"]')
    await has('start; its whole path is under this mark', 'a body that stayed has no line, and the legend says so')
    await has('You saw no movement of its own. The instrument measured', 'what the person said stands beside what was measured')
    check('and the legend has no line without a drawing', !(await body()).includes('its path\n'))
    await shot('watch_stayed')

    await openSheet('case=watch-paused&speed=0', 'watch', 'Look')
    await waitFor('.sheet-body', 'The world is paused, so there is nothing to watch.')
    check('a paused world has no button to begin', await page.locator('.sheet-body button').count() === 0)
    await shot('watch_paused')

    await begin('watch-old-server')
    await has('The log does not answer. You can watch, but it will not be counted.', 'without the log it says so before')
    await has('This page picks one living body at random. You watch it for 256 ticks', 'and that the page draws, not the server')
    await hasNot('The server picks', 'nothing claims a draw of the server')
    await shot('watch_log_away')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="question"]')
    await page.keyboard.press('3')
    await shot('watch_log_away_question')
    await tabTo('Done')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'This watch was not counted.')
    await shot('watch_not_counted')
    check('nothing is sent', (await sent('api/watch/')).length === 0)

    await begin('watch-log-stops')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'You can watch, but it will not be counted.')
    check('the reason comes back to the offer with the focus on the button', (await focus()) === 'Pick one for me', await focus())
    check('it is said once', (await text('.sheet-body')).split('will not be counted').length === 2, await text('.sheet-body'))
    await shot('watch_log_stops')

    await begin('watch-answer-lost')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="question"]')
    await page.keyboard.press('4')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'Retry')
    check('an answer that did not arrive can be sent again', (await focus()) === 'Retry', await focus())
    await shot('watch_answer_lost')

    for (const [name, words] of [['watch-limit', 'watches'], ['watch-nobody', 'awake']]) {
      await begin(name)
      await page.keyboard.press('Enter')
      await page.waitForSelector('.watch .said')
      const said = await text('.watch .said')
      check(name, said.includes(words), said)
      await shot(name.replaceAll('-', '_'))
    }
    // The share of the day is used up: the next watch is one without the log, not the same refusal again.
    await begin('watch-limit')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch .said')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'This watch will not be counted.')
    check('after the limit one can still watch', (await sent('api/watches')).length === 1, `${(await sent('api/watches')).length} request`)
    // Nobody writes this watch down, so nothing may say that it is stored.
    await begin('watch-gone-uncounted')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'It was no longer awake when you got there.')
    await page.waitForTimeout(600)
    await hasNot('is stored', 'an uncounted watch that did not come about is not called stored')
    check('and nothing is sent', (await sent('api/')).length === 0)
    await begin('watch-no-list')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'The list of living bodies does not answer.')
    check('a list that does not answer can be asked again', (await focus()) === 'Retry', await focus())
    await shot('watch_no_list')
    await page.evaluate(() => { window.mended = true })
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'On the way to organism')
    check('and Retry goes on', true)
    await begin('watch-died-before')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'It died at tick 40,961, before you got there.')
    check('a death before the watch is not a complete watch', (await sent('api/watch/'))[0]?.body.answer === 'not_finished', JSON.stringify((await sent('api/watch/'))[0]?.body))
    await hasNot('That is a complete watch.', 'and is not called one')
    await shot('watch_died_before')
    // The answer was stored, and only the reply was lost, twice.
    await begin('watch-stored-unsaid')
    await answer('2')
    await waitFor('.sheet-body', 'No answer came. It may or may not be stored. Retry sends the same again, and the log stores it only once.')
    check('a lost reply is not called "not stored"', !(await body()).includes('was not stored') && !(await body()).includes('Nothing was stored'), (await body()).slice(-160))
    await shot('watch_stored_unsaid')
    await page.keyboard.press('1')
    check('an answer that may be stored cannot be changed', await page.evaluate(() => document.querySelector('[data-answer="water_carried_it"]').getAttribute('aria-pressed') === 'true' && document.querySelector('.watch textarea').readOnly))
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => window.sheetsTest.asked.filter((a) => a.path.startsWith('api/watch/')).length === 2)
    await waitFor('.sheet-body', 'Retry')
    await page.waitForTimeout(200)
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="done"]')
    const tries = await sent('api/watch/')
    check('Retry sends the very same request, and it is stored once', tries.length === 3 && new Set(tries.map((t) => JSON.stringify(t.body))).size === 1 && await page.evaluate(() => window.stored.size) === 1, JSON.stringify(tries.map((t) => t.body.request_id)))
    await has('By its own force it moved 0 mm', 'the whole measurement is there after all')
    await shot('watch_stored_said')

    // Lost while it was opened: one watch, not two.
    await begin('watch-opened-unsaid')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'No answer came. A watch may have been opened. Retry asks for the same one again.')
    check('Retry has the focus', (await focus()) === 'Retry', await focus())
    await shot('watch_opened_unsaid')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="watching"]')
    const opens = await sent('api/watches')
    check('the same watch is asked for, so none stays open', opens.length === 2 && opens[0].body.request_id === opens[1].body.request_id && await page.evaluate(() => window.stored.size) === 1)
    await begin('watch-never-opened')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'Retry asks for the same one again.')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'You can watch, but it will not be counted.')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'This watch will not be counted.')
    check('after two lost answers one can watch without the log', (await sent('api/watches')).length === 2)

    // What the server says about the time of a watch.
    await begin('watch-begins-later')
    await page.keyboard.press('Enter')
    await answer('2', false)
    await page.waitForSelector('.watch[data-phase="done"]')
    const [timed] = await sent('api/watch/')
    check('a watch begins at the first tick that is measured', timed.body.from_tick >= 41030, timed.body.from_tick)
    await begin('watch-gone-at-once')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'The body that was picked is no longer awake. This watch is stored as not finished.')
    const [none] = await sent('api/watch/')
    check('a body that is gone at once: nobody goes there, and the watch is closed', !(await did()).some((d) => d.startsWith('go ')) && none.body.answer === 'not_finished' && none.body.from_tick === null && none.body.to_tick === null, JSON.stringify(none.body))
    await shot('watch_gone_at_once')
    await begin('watch-late')
    await answer('2')
    await waitFor('.sheet-body', 'Your answer came more than 30 minutes after the watch was opened. It is in the log, but it came too late to count.')
    check('an answer that came too late says so', true)
    await shot('watch_late')
    await begin('watch', 128)
    await answer('2')
    await waitFor('.sheet-body', 'fewer than 1.9 in 100 living bodies move visibly by themselves')
    await has('It is computed from 157 of these 180 watches: those whose body was drawn from all that were awake, each body once.', 'the limit names its watches')
    await hasNot('chosen place', 'and has no doubt left to say')
    await shot('watch_limit_by_lot')
    await begin('watch-no-lots', 128)
    await answer('2')
    await page.waitForSelector('.watch[data-phase="done"]')
    await hasNot('in 100 living bodies', 'without the counts of those draws there is no limit')

    await begin('watch-gone')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'It was no longer awake when you got there.')
    await waitFor('.sheet-body', 'This watch is stored as not finished.')
    check('a body that is gone is stored as not finished', (await sent('api/watch/'))[0]?.body.answer === 'not_finished')
    await shot('watch_gone')
    await page.evaluate(() => { window.sheetsTest.host.speed.set(16) })
    await waitFor('.sheet-body', 'about 16 seconds')
    await has('It was no longer awake when you got there. This watch is stored as not finished.')
    await begin('watch-interrupted')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'You took the camera.')
    check('the way on has the focus', (await focus()) === 'Go on to the body', await focus())
    await shot('watch_interrupted')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="watching"]')
    check('it goes on to the same body', (await did()).filter((d) => d.startsWith('go ')).length === 2)

    await openSheet('case=watch&speed=128', 'watch', 'Look', { viewport: { width: 390, height: 844 } })
    await waitFor('.sheet-body', 'Pick one for me')
    await measure(', narrow')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="watching"]')
    await shot('watch_running_narrow')
    await page.waitForSelector('.watch[data-phase="question"]')
    await page.keyboard.press('1')
    await measure(', narrow question')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.watch[data-phase="done"]')
    await measure(', narrow measured')
    await shot('watch_measured_narrow')
  },

  async looks() {
    await visit('case=watch&speed=64')
    for (const [what, near] of [['too far', { distance_m: 3.5, near_ms: 9000, by_person: true }], ['too short', { distance_m: 1, near_ms: 2900, by_person: true }], ['a flight', { distance_m: 1, near_ms: 9000, by_person: false }]]) {
      await page.evaluate((n) => { window.sheetsTest.fake.near.set({ cell: 12, ...n }) }, near)
      await page.waitForTimeout(200)
      check(`${what} is no look`, (await sent('api/looks')).length === 0)
    }
    await page.evaluate(() => { window.sheetsTest.fake.near.set({ cell: 1855, distance_m: 2, near_ms: 3100, by_person: true }) })
    await page.waitForTimeout(500)
    const first = await sent('api/looks')
    check('a quiet look counts by itself, once', first.length === 1 && first[0].body.cell === 1855, JSON.stringify(first.map((f) => f.body)))
    await page.evaluate(() => { window.sheetsTest.fake.near.set(null) })
    await page.evaluate(() => { window.sheetsTest.fake.near.set({ cell: 1855, distance_m: 2, near_ms: 3100, by_person: true }) })
    await page.waitForTimeout(500)
    check('the same place is not counted twice in a visit', (await sent('api/looks')).length === 1)
  },

  async keep() {
    // A whole keep with the keyboard alone.
    await openSheet('case=keep', 'keep', 'Keep')
    await page.waitForSelector('.keep input')
    check('the first field has the focus', await page.evaluate(() => document.activeElement.matches('.keep input')))
    await shot('keep_form')
    await measure()
    await page.keyboard.type('Long one')
    await page.keyboard.press('Tab')
    await page.keyboard.type('It held on to the same stone the whole time.')
    await page.keyboard.press('Tab')
    await page.keyboard.type('Mira')
    await shot('keep_filled')
    await page.keyboard.press('Tab')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'Specimen')
    await page.waitForFunction(() => !document.querySelector('.keep input'))
    const [one] = await sent('api/specimens')
    check('the three fields are sent', one?.body.name === 'Long one' && one.body.signed === 'Mira' && one.body.organism === 88871, JSON.stringify(one?.body))
    await shot('keep_done')
    await measure(', done')
    check('the file can be loaded', (await page.getAttribute('.sheet-body a[download]', 'href')).startsWith('api/specimen/'))
    await tabTo('See specimen')
    await page.keyboard.press('Enter')
    await page.waitForSelector('[data-sheet="collection"] .specimen')
    await shot('keep_then_collection')

    for (const name of ['keep-dead', 'keep-old-server']) {
      await openSheet(`case=${name}`, 'keep', 'Keep')
      await page.waitForTimeout(500)
      const said = await body()
      check(name, said.length > 0 && !(await page.locator('.keep input').count()), said)
      await shot(name.replaceAll('-', '_'))
    }
    for (const name of ['keep-too-late', 'keep-genes', 'keep-already', 'keep-limit', 'keep-busy']) {
      await openSheet(`case=${name}`, 'keep', 'Keep')
      await page.waitForSelector('.keep input')
      await page.keyboard.type('Long one')
      await page.keyboard.press('Enter')
      await page.waitForFunction(() => /[a-z]/.test(document.querySelector('.keep :is(.state, .lead)')?.textContent ?? '') && !/Waiting/.test(document.querySelector('.keep :is(.state, .lead)').textContent))
      const again = await page.locator('.keep input').count() > 0
      check(name, again === (name === 'keep-busy'), await text('.keep :is(.state, .lead)'))
      await shot(name.replaceAll('-', '_'))
    }
    await openSheet('case=keep-stored-unsaid', 'keep', 'Keep')
    await page.waitForSelector('.keep input')
    await page.keyboard.type('Grey fan')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'No answer came. It may or may not be stored.')
    check('Retry has the focus, and the words stay', (await focus()) === 'Retry' && (await page.inputValue('.keep input')) === 'Grey fan', await focus())
    check('words that may be stored cannot be changed', await page.evaluate(() => [...document.querySelectorAll('.keep :is(input, textarea)')].every((f) => f.readOnly)))
    await shot('keep_stored_unsaid')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'Specimen 1.')
    const kept = await sent('api/specimens')
    check('the same request goes out again and is stored once', kept.length === 2 && JSON.stringify(kept[0].body) === JSON.stringify(kept[1].body) && await page.evaluate(() => window.stored.size) === 1)
    await shot('keep_stored_said')
    await openSheet('case=keep-genes-unknown', 'keep', 'Keep')
    await page.waitForSelector('.keep input')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'A virus changed its genes before the record began, so the genes at birth are not known.')
    check('genes at birth that are not known are called not known', true)
    await shot('keep_genes_unknown')
    await openSheet('case=keep-no-deaths', 'keep', 'Keep')
    await page.waitForSelector('.keep input')
    await page.keyboard.press('Enter')
    await waitFor('.sheet-body', 'This body is gone, so it cannot be kept. Deaths are on record only from tick')
    check('a body that is gone without a death on record', await page.locator('.keep input').count() === 0, await body())
    await shot('keep_no_deaths')

    // Another body is chosen in the picture while the sheet is open.
    const choose = (id) => page.evaluate((i) => { window.sheetsTest.fake.selected.set({ id: i, cell: 5, awake: true }) }, id)
    await openSheet('case=keep', 'keep', 'Keep')
    await page.waitForSelector('.keep input')
    await choose(4242)
    await waitFor('.sheet h2', 'Keep organism 4,242')
    check('an empty form goes with the body that is chosen', true, await text('.sheet h2'))
    await page.waitForSelector('.keep input')
    await page.focus('.keep input')
    await page.keyboard.type('Long one')
    await choose(4343)
    await waitFor('.sheet-body', 'This is about organism 4,242, not about organism 4,343, which is chosen in the picture.')
    check('a form with words stays with its body', (await page.inputValue('.keep input')) === 'Long one' && (await text('.sheet h2')) === 'Keep organism 4,242', await text('.sheet h2'))
    await shot('keep_other_chosen')

    await openSheet('case=keep', 'keep', 'Keep', { viewport: { width: 390, height: 844 } })
    await page.waitForSelector('.keep input')
    await measure(', narrow')
    await shot('keep_narrow')
  },

  async collection() {
    await openSheet('case=collection', 'collection', 'The collection')
    await page.waitForSelector('.specimen')
    await shot('collection')
    await measure()
    await page.waitForFunction(() => document.querySelector('.wall-bar p').textContent !== '')
    await tabTo('Line has ended')
    await page.keyboard.press('Enter')
    check('the filter can be set with the keyboard', await page.evaluate(() => document.activeElement.getAttribute('aria-pressed')) === 'true')
    await openSheet('case=collection-many', 'collection', 'The collection')
    await page.waitForSelector('.specimen')
    await shot('collection_many')
    await whole('collection_many_whole')
    await openSheet('case=collection-others', 'collection', 'The collection')
    await page.waitForSelector('.specimen')
    await shot('collection_others')
    await openSheet('case=collection-empty', 'collection', 'The collection')
    await waitFor('.sheet-body', 'Nothing has been kept yet.')
    await shot('collection_empty')
    await openSheet('case=collection-offline', 'collection', 'The collection')
    await waitFor('.sheet-body', 'Retry')
    await shot('collection_offline')
    await openSheet('case=collection-many', 'collection', 'The collection', { viewport: { width: 390, height: 844 } })
    await page.waitForSelector('.specimen')
    await measure(', narrow')
    await shot('collection_narrow')
  },

  async log() {
    await openSheet('case=log', 'log', 'Log')
    await page.waitForSelector('.since .lead')
    await page.waitForSelector('.log-row')
    await shot('log')
    await whole('log_whole')
    await measure()
    await has('Since you were last here')
    await has('Nothing is removed: corrections are new entries.', 'the header says that nothing is removed')
    await page.setViewportSize({ width, height })
    await tabTo('Check the log')
    await page.keyboard.press('Enter')
    await waitFor('.log-entries', 'The chain holds.')
    await shot('log_check')
    await tabTo('Write a note', 'Shift+Tab')
    await page.keyboard.press('Enter')
    check('a note begins in its field', await page.evaluate(() => document.activeElement.matches('.note-form textarea')))
    await page.keyboard.type('Two of them lie on each other near the ridge.')
    await shot('log_note')
    const promised = Number((/with tick ([\d,]+)/.exec(await text('.note-form'))?.[1] ?? '').replaceAll(',', ''))
    await page.waitForTimeout(700)
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await waitFor('.log-entries', 'Waiting for the owner to read it. It is stored.')
    check('the note is sent with the tick that the form promised', (await sent('api/notes'))[0]?.body.tick === promised, `${promised}, sent ${(await sent('api/notes'))[0]?.body.tick}`)
    await tabTo('Watches')
    await page.keyboard.press('Enter')
    await page.waitForTimeout(400)
    check('the kinds filter the entries', (await page.evaluate(() => window.sheetsTest.asked.at(-1).path === 'api/log')))
    await tabTo('Delete my words', 'Shift+Tab')
    await page.keyboard.press('Enter')
    check('deleting asks first, and the safe answer has the focus', (await focus()) === 'Keep them', await focus())
    await shot('log_delete_asks')
    check('nothing is sent yet', (await sent('api/mine/')).length === 0)
    await page.keyboard.press('Shift+Tab')
    await page.keyboard.press('Enter')
    await waitFor('.log-yours', 'deleted')
    check('one\'s words are deleted', (await sent('api/mine/')).length === 1)
    await shot('log_deleted')

    const note = async (name) => {
      await openSheet(`case=${name}`, 'log', 'Log')
      await page.waitForSelector('.log-row')
      await tabTo('Write a note')
      await page.keyboard.press('Enter')
      await page.keyboard.type('Twice.')
      // The world has gone on since the form was opened.
      await page.evaluate(() => { window.sheetsTest.host.tick.set(40960) })
      await tabTo('Put it in the log')
      await page.keyboard.press('Enter')
    }
    await note('log-note-refused')
    await waitFor('.log-desk', 'This world has not reached tick')
    check('after a refusal the focus is on the button and the words stay', (await focus()) === 'Retry' && (await page.inputValue('.note-form textarea')) === 'Twice.', await focus())
    await shot('log_note_refused')
    await openSheet('case=log-note-stored-unsaid&speed=0', 'log', 'Log')
    await page.waitForSelector('.log-row')
    await tabTo('Write a note')
    await page.keyboard.press('Enter')
    await page.keyboard.type('Twice.')
    await tabTo('Put it in the log')
    await page.keyboard.press('Enter')
    await waitFor('.log-desk', 'No answer came. It may or may not be stored.')
    await page.keyboard.press('Enter')
    await waitFor('.log-entries', 'Entry 468. Waiting for the owner to read it. It is stored.')
    const notes = await sent('api/notes')
    check('a note whose reply was lost goes out again and is stored once', notes.length === 2 && notes[0].body.request_id === notes[1].body.request_id && await page.evaluate(() => window.stored.size) === 1)

    await openSheet('case=log-words-on-disk', 'log', 'Log')
    await page.waitForSelector('.log-row')
    await has('Looks are counted without this key. Nobody can tell whose they were, so they are not in the file.', 'the file does not promise looks')
    await tabTo('Delete my words', 'Shift+Tab')
    await page.keyboard.press('Enter')
    await tabTo('Delete them now', 'Shift+Tab')
    await page.keyboard.press('Enter')
    await waitFor('.log-yours', "a file on the server's disk still has the words")
    check('words that are still on the disk are said to be', true)
    await page.evaluate(() => { document.querySelector('.log-yours').scrollIntoView({ block: 'end' }) })
    await shot('log_words_on_disk')
    await openSheet('case=log-next-day', 'log', 'Log')
    await waitFor('.log-list', 'is out: anybody can now check which bodies were drawn that day.')
    check('the secret of a day that is over is in the log', true)
    await shot('log_next_day')
    await openSheet('case=log-secret-only', 'log', 'Log')
    await waitFor('.sheet-body', 'Nobody has written in this log yet. The first words could be yours.')
    await has('1 entry since', 'a log with only the secret of the day')
    await shot('log_secret_only')
    await openSheet('case=log-record-offline', 'log', 'Log')
    await waitFor('.since', 'The family record does not answer.')
    check('a family record that is away is said, and the log goes on', await page.waitForSelector('.log-row').then(() => true))
    await shot('log_record_offline')

    await openSheet('case=log-first-visit', 'log', 'Log')
    await page.waitForSelector('.log-row')
    await hasNot('Since you were last here', 'a first visit has no such block')
    await shot('log_first_visit')
    await page.evaluate(() => { document.querySelector('button.log-seq').focus() })
    await page.keyboard.press('Enter')
    await page.waitForSelector('.log-more')
    await shot('log_details')
    await hasNot('It is about an earlier world.', 'an entry about this world is not called one about another')
    const other = async (kind) => {
      await page.evaluate(([k]) => {
        window.sheetsTest.fake.world.set({ id: k === 'prepared' ? 999 : 0, key: 'ffffffffffffffff', name: 'x', kind: k })
        const b = document.querySelector('button.log-seq[aria-expanded="true"]') ?? document.querySelector('button.log-seq')
        if (b.getAttribute('aria-expanded') === 'true') b.click()
        b.click()
      }, [kind])
      return text('.log-more')
    }
    check('in another main world the entry is about an earlier one', (await other('main')).startsWith('It is about an earlier world.'), await other('main'))
    check('in a prepared world it is only not about that one', (await other('prepared')).startsWith('It is not about this prepared world.'), await other('prepared'))
    await openSheet('case=log-broken', 'log', 'Log')
    await page.waitForSelector('.log-row')
    await tabTo('Check the log')
    await page.keyboard.press('Enter')
    await waitFor('.log-entries', 'The chain does not hold.')
    await shot('log_broken')
  },

  async 'log-states'() {
    for (const [name, words] of [
      ['log-since-founders', 'Since you were last here'], ['log-little', 'Little changed. That is a result too.'], ['log-long-away', 'Everyone here now comes from 41 of the 1,240'],
      ['log-restarted', 'What you kept is still in the collection.'],
    ]) {
      await openSheet(`case=${name}`, 'log', 'Log')
      await waitFor('.since', words)
      check(name, true, await text('.since'))
      await shot(name.replaceAll('-', '_'))
    }
    await openSheet('case=log-long-away', 'log', 'Log')
    await page.waitForSelector('.remain')
    await tabTo('Table')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.since table')
    await shot('log_since_table')
    for (const [name, words] of [['log-empty', 'The log is empty. The first entry could be yours.'], ['log-offline', 'The log does not answer.'], ['log-old-server', 'does not answer']]) {
      await openSheet(`case=${name}`, 'log', 'Log')
      await waitFor('.sheet-body', words)
      check(name, true, await body())
      await shot(name.replaceAll('-', '_'))
    }
    await openSheet('case=log', 'log', 'Log', { viewport: { width: 390, height: 844 } })
    await page.waitForSelector('.log-row')
    await page.waitForSelector('.remain')
    await measure(', narrow')
    await shot('log_narrow')
    await scrollTo('.log-list')
    await shot('log_narrow_entries')
  },

  async question() {
    await openSheet('case=question', 'question', 'Question')
    await page.waitForSelector('.quadrant svg')
    await page.waitForSelector('.day')
    await shot('question')
    await whole('question_whole')
    await measure()
    await page.setViewportSize({ width, height })
    const all = await body()
    for (const words of ['Nobody knows.', 'None of the 2 worlds tested under the present physics has passed.', '4 earlier worlds reached both numbers in at least one stored test, under physics that is no longer used.', 'Passing: none yet', 'Tested under the present physics: 2 worlds. Passed: 0. Fastest: 0.297 times drift.', 'This bar has not changed since 26 November 2026.', 'Tests that do not count']) {
      check(`it says "${words}"`, all.includes(words))
    }
    check('the outlined corner is empty', await page.evaluate(() => {
      const c = document.querySelector('.quadrant .corner rect').getBoundingClientRect()
      return ![...document.querySelectorAll('.quadrant')[0].querySelectorAll('.spot')].some((s) => {
        const b = s.getBoundingClientRect()
        const [x, y] = [(b.left + b.right) / 2, (b.top + b.bottom) / 2]
        return x > c.left && x < c.right && y > c.top && y < c.bottom
      })
    }))
    await page.evaluate(() => { document.querySelector('.quadrant .spot[tabindex="0"]').focus() })
    const before = await text('.spot-words')
    await page.keyboard.press('ArrowRight')
    check('the arrow keys go from test to test', (await text('.spot-words')) !== before, await text('.spot-words'))
    await shot('question_by_keyboard')
    await tabTo('Table')
    await page.keyboard.press('Enter')
    await page.waitForSelector('.quadrant-pair table')
    await shot('question_table')
    await measure(', table')
    await scrollTo('.question-apart')
    await page.evaluate(() => { document.querySelector('.question-apart .spot[tabindex="0"]').focus() })
    await page.keyboard.press('ArrowRight')
    await scrollTo('.question-apart')
    await shot('question_apart')
  },

  async 'question-states'() {
    for (const [name, words] of [
      ['question-not-tested', 'This world has not been tested yet.'], ['question-nobody-fits', 'No body in this world could be tested.'], ['question-no-tests', 'Nobody knows.'],
      ['question-prepared', 'This world is not tested'], ['question-old-server', 'does not answer'],
    ]) {
      await openSheet(`case=${name}`, 'question', 'Question')
      await waitFor('.sheet-body', words)
      check(name, true, (await body()).slice(0, 400))
      await page.waitForTimeout(300)
      await shot(name.replaceAll('-', '_'))
    }
    await openSheet('case=question-passed', 'question', 'Question')
    await page.waitForSelector('.dishes')
    check('the title changes', (await text('.sheet h2')) === 'Something here swims.', await text('.sheet h2'))
    await has('Repeated 3 times. 2 passed.')
    await shot('question_passed')
    await tabTo('See the test')
    await page.keyboard.press('Enter')
    await page.waitForFunction(() => document.activeElement.matches('.question-test h3'))
    check('"See the test" leads to the two dishes', await page.locator('.dishes .trails').count() === 2, await focus())
    await whole('question_passed_whole')
    await measure(', passed')
    await openSheet('case=question-repeat-untested', 'question', 'Question')
    await page.waitForSelector('.question-repeats li')
    const repeats = await page.evaluate(() => [...document.querySelectorAll('.question-repeats li')].map((l) => l.innerText.replace(/\s+/g, ' ').trim()))
    check('a repeat without values neither passed nor failed', repeats.filter((r) => r === 'not known No body in this world could be tested.').length === 1, repeats.join(' | '))
    await openSheet('case=question', 'question', 'Question', { viewport: { width: 390, height: 844 } })
    await page.waitForSelector('.quadrant svg')
    await measure(', narrow')
    await shot('question_narrow')
    await scrollTo('.quadrant-pair')
    await shot('question_narrow_chart')
    await openSheet('case=question', 'question', 'Question', { forcedColors: 'active' })
    await page.waitForSelector('.quadrant svg')
    await shot('question_forced_colours')
    await openSheet('case=question', 'question', 'Question')
    await page.waitForSelector('.quadrant svg')
    await page.evaluate(() => { document.documentElement.style.fontSize = '200%' })
    await page.waitForTimeout(400)
    await measure(', text at 200 %')
    await shot('question_text_200')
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
