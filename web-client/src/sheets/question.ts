/** The question (plan, section 9): two bars, every stored swim test, and what nobody knows yet. */
import { dayBars } from '../draw/days'
import { keyOf, type Quadrant, quadrant, type Spot } from '../draw/quadrant'
import { svg } from '../draw/svg'
import { withTable } from '../draw/table'
import { frameOf, trails } from '../draw/trails'
import { make } from '../hud/dom'
import { type Answer, type SwimTest, watchesThatTell } from '../net/contract'
import { FOR_GOOD, type Records, records } from '../net/records'
import { figure } from './figure'
import type { Host, Sheet, SheetFrameHost, SheetName, Stop, WorldRef } from './host'
import {
  apart, AWAY, barWords, COLUMNS, countedWords, directionWords, dotsOf, FLOOR, gainWords, hereWords, hollow, hollowWords, type Met, NOBODY, NONE_YET, notDrawn,
  openingWords, PASSED_TITLE, passedWords, passing, type Question, REASONS, type Reason, reasonsOf, repeatsOf, reachOf, ruleWords, speedMet, speedWords,
  steeringMet, tableRows, TITLE, topOf, tried, unchangedWords, untestable, worldName, worldOf,
} from './question_model'
import { noAnswer, waiting } from './states'
import { counted, mm, n, replaced, sentence, shortDate } from './words'

type Paths = Answer<'GET /api/test/{id}'>

/** Rem. The main chart is as large as the plan says, the one apart is smaller. */
const MAIN = 26
const ASIDE = 17
const SHAPES: Record<Reason, Spot['shape']> = { older_physics: 'small', older_way: 'triangle', variant: 'diamond', not_recorded: 'small' }

export function questionSheet(has: (sheet: SheetName) => boolean, source: Records = records): Sheet<'question'> {
  return {
    title: TITLE,
    size: 46,
    place: 'question',
    mount(root, host, argument, frame): Stop {
      const gone = new AbortController()
      let view: Stop = () => {}
      let asked: string | null = null
      const place = make('div', { class: 'question' }, waiting())
      root.append(place)
      const ask = async (world: WorldRef): Promise<void> => {
        place.replaceChildren(waiting())
        const got = await source.get('GET /api/question/{world}', { words: { world: world.id }, query: { world_key: world.key }, signal: gone.signal, keep_ms: 30_000 }).catch(() => null)
        if (!got) return
        view()
        if (got.state !== 'answered') {
          view = () => {}
          place.replaceChildren(noAnswer(got, AWAY, () => void ask(world)))
          return
        }
        view = show(place, frame, host, got.value, argument?.test ?? null, has, source, gone.signal)
      }
      const stopWorld = host.world.follow((world) => {
        const now = world && `${world.id}/${world.key}`
        if (!world || now === asked) return
        asked = now
        void ask(world)
      })
      return () => {
        stopWorld()
        gone.abort()
        view()
      }
    },
  }
}

function show(place: HTMLElement, frame: SheetFrameHost, host: Host, q: Question, wanted: string | null, has: (sheet: SheetName) => boolean, source: Records, signal: AbortSignal): Stop {
  const stops: Stop[] = []
  const passed = passing(q)
  frame.retitle(passed ? PASSED_TITLE : TITLE)
  /** Where the paths of a test are shown, once somebody asks for them. */
  const test = make('div', { class: 'question-test' })
  const seeTest = (t: SwimTest, focus: boolean): void => void showTest(test, t, source, signal, focus)

  const first: HTMLElement[] = passed
    ? [make('p', { class: 'lead' }, ...replaced(passedWords(passed), [[n(passed.tick), figure('tick', n(passed.tick), passed.tick)], [n(passed.bodies), figure('bodies_tested', n(passed.bodies), passed.tick)]])),
        ...(passed.has_paths ? [test] : []), repeats(q, passed)]
    : [make('p', { class: 'lead' }, openingWords(q))]

  const main = mainChart(q, wanted, seeTest)
  const others = apart(q)
  const unable = untestable(q)
  place.replaceChildren(
    ...first,
    make('p', {}, barWords(q)),
    main.root,
    make('p', { class: 'question-count' }, countedWords(q)),
    make('p', {}, hereWords(q)),
    ...unable.map((t) => make('p', { class: 'quiet' }, `${worldName(t)}, tick ${n(t.tick)}: ${NOBODY}`)),
    ...(passed?.has_paths ? [] : [test]),
    acts(host, has),
    make('p', { class: 'quiet' }, unchangedWords(q), ' Hash of the file with the bars: ', make('code', { title: q.bars.gates_blake3 }, q.bars.gates_blake3.slice(0, 16)), '.'),
  )
  stops.push(main.stop)
  if (passed?.has_paths) seeTest(passed, false)
  if (others.length > 0) {
    const aside = apartChart(q, others, wanted)
    place.append(aside.root)
    stops.push(aside.stop)
  }
  const days = make('section', { class: 'question-days' })
  place.append(days)
  void showDays(days, q, source, signal)
  return () => { for (const s of stops) s() }
}

function acts(host: Host, has: (sheet: SheetName) => boolean): HTMLElement {
  const bar = make('div', { class: 'bar' })
  const add = (text: string, run: () => void, kind = 'act'): void => {
    const b = make('button', { type: 'button', class: kind }, text)
    b.addEventListener('click', run)
    bar.append(b)
  }
  if (has('watch')) add('Take a watch', () => host.open('watch', null), 'act main')
  if (has('expect')) add('Say what you expect', () => host.open('expect', null))
  return bar
}

// ---------------------------------------------------------------- the charts

const RING: Record<Met, string> = {
  met: 'M7 1.5a5.5 5.5 0 1 1 0 11a5.5 5.5 0 1 1 0 -11Z',
  'not met': 'M7 1.5a5.5 5.5 0 1 1 0 11a5.5 5.5 0 1 1 0 -11Z',
  'not known': 'M10.9 3.1a5.5 5.5 0 1 1 -7.8 0',
}
/** A filled ring for met, an open one for not met, one with a gap for not known; always with the word. */
function standing(met: Met, word: string = met): HTMLElement {
  return make('span', { class: 'met', 'data-met': met }, svg('svg', { width: 14, height: 14, viewBox: '0 0 14 14', 'aria-hidden': 'true' }, svg('path', { d: RING[met] })), word)
}

const spotName = (t: SwimTest): string => [
  `${worldName(t)}, tick ${n(t.tick)}`, t.speed_over_drift === null ? null : `${speedWords(t.speed_over_drift)} times drift`,
  t.steering_gain_mm === null ? null : `steering gain ${gainWords(t.steering_gain_mm)} mm`,
  directionWords(t), counted(t.bodies, 'body tested', 'bodies tested'), ruleWords(t), t.not_counted?.text,
].filter(Boolean).join(', ')

/** One test in words: its two values against the two bars. */
function describe(q: Question, t: SwimTest, see: ((t: SwimTest) => void) | null): HTMLElement[] {
  const about = `${worldName(t)}, tick ${n(t.tick)}`
  const row = (met: Met, value: Node, unit: string): HTMLElement => make('div', { class: 'spot-value' }, make('p', {}, value, make('span', {}, unit)), standing(met))
  const rule = ruleWords(t)
  const steers = directionWords(t)
  const out = [
    make('h3', {}, worldName(t)),
    make('p', { class: 'quiet' }, `Tick ${n(t.tick)}${t.repeat_of === null ? '' : ', a repeat'}${t.counts_now ? '' : `, settings \u201c${t.profile}\u201d`}`),
    ...(t.speed_over_drift === null ? [] : [row(speedMet(q, t), figure('speed_over_drift', speedWords(t.speed_over_drift), t.tick, { label: `Speed in multiples of drift, ${about}` }), ' times drift')]),
    ...(t.steering_gain_mm === null ? [] : [row(steeringMet(q, t), figure('steering_gain', gainWords(t.steering_gain_mm), t.tick, { label: `Steering gain, ${about}` }), ' mm steering gain')]),
    ...(tried(t) ? [] : [make('p', {}, NOBODY)]),
    ...(steers === null || !t.directions ? [] : [make('p', {}, ...replaced(steers, [[n(t.directions.positive), figure('positive_trials', n(t.directions.positive), t.tick, { label: `Directions that steer to food, ${about}` })]]), '.')]),
    make('p', {}, figure('bodies_tested', n(t.bodies), t.tick, { label: `Bodies tested, ${about}` }), t.bodies === 1 ? ' body tested' : ' bodies tested',
      ...(t.group_rule === null ? ['.'] : [', group rule ', figure('group_rule', String(t.group_rule), t.tick, { label: `Rule for the group, ${about}` }), '.'])),
    ...(rule === null ? [] : [make('p', { class: 'quiet' }, rule)]),
    ...(t.not_counted ? [make('p', { class: 'spot-why' }, t.not_counted.text)] : []),
  ]
  if (see && t.has_paths) {
    const b = make('button', { type: 'button', class: 'act' }, 'See the test')
    b.addEventListener('click', () => see(t))
    out.push(b)
  }
  return out
}

interface Charted {
  root: HTMLElement
  stop: Stop
}

function mainChart(q: Question, wanted: string | null, see: (t: SwimTest, focus: boolean) => void): Charted {
  const { dots, history } = dotsOf(q)
  const passed = q.counted.passed
  /** With many worlds only this one is named in the drawing. */
  const few = dots.filter((d) => d.kind === 'world').length <= 3
  const spots = dots.map((d): Spot => ({
    x: d.gain, y: d.speed, shape: d.kind, hollow: hollow(d.test), name: spotName(d.test),
    ...(d.kind === 'world' && (d.test.this_world || few) ? { label: d.test.this_world ? 'this world' : `seed ${d.test.seed}` } : {}),
  }))
  const at = (id: string | null): number | null => {
    const i = dots.findIndex((d) => d.test.id === id)
    return i < 0 ? null : i
  }
  const chosen = at(wanted) ?? at(q.here.newest_test) ?? at(q.counted.fastest) ?? (dots.length > 0 ? dots.length - 1 : null)
  const beside = make('div', { class: 'spot-words' })
  const tell = (i: number | null): void => beside.replaceChildren(...(i === null ? [] : describe(q, dots[i].test, (t) => see(t, true))))
  const chart = quadrant({
    title: 'Swim tests under the present physics. Up: speed in multiples of drift. Across: steering gain in millimetres. The corner beyond both bars is where a test passes.',
    side: MAIN, reach: reachOf(dots.map((d) => d.gain)), low: FLOOR, top: topOf(dots.map((d) => d.speed)),
    xBar: q.bars.steering_gain_mm_above, yBar: q.bars.speed_over_drift_above,
    names: { y: 'Speed, in multiples of drift', x: 'Steering gain, mm', left: 'farther from food', right: 'closer to food' },
    notes: { fast: 'Fast, not to food', steady: 'To food, too slow' },
    corner: { text: passed === 0 ? NONE_YET : `Passing: ${counted(passed, 'world')}`, taken: dots.some((d) => d.test.reached_both), filled: passed > 0 },
    spots, history: history.map((d) => dots.indexOf(d)), chosen, choose: tell, xFormat: gainWords,
  })
  tell(chosen)
  const kinds = new Set(dots.map((d) => d.kind))
  const key = make('ul', { class: 'legend quadrant-key' },
    ...(kinds.has('world') ? [keyOf({ shape: 'world', hollow: false }, 'a tested world, its newest test')] : []),
    ...(kinds.has('past') ? [keyOf({ shape: 'past', hollow: false }, 'this world earlier')] : []),
    ...(kinds.has('repeat') ? [keyOf({ shape: 'repeat', hollow: false }, 'a repeat of the test that passed')] : []),
    ...hollowWords(dots.map((d) => d.test)).map((w) => keyOf({ shape: 'world', hollow: true }, w)))
  const counting = q.tests.filter((t) => t.counts_now)
  return framed(chart, make('div', { class: 'quadrant-side' }, beside, key), () => ({ caption: 'Tests under the present physics, newest first', columns: COLUMNS.slice(0, -1), rows: tableRows(counting).map((r) => r.slice(0, -1)) }))
}

function framed(chart: Quadrant, side: HTMLElement, table: () => { caption: string; columns: string[]; rows: (string | number | null)[][] }): Charted {
  const bar = make('div', { class: 'bar' })
  side.append(bar)
  const drawing = make('div', { class: 'quadrant-room' }, chart.root)
  const pair = withTable(drawing, table, bar, (on) => pair.root.classList.toggle('as-table', on))
  pair.root.classList.add('quadrant-pair')
  pair.root.append(side)
  if (table().rows.length === 0) bar.remove()
  return { root: pair.root, stop: () => chart.stop() }
}

/** Tests that do not count now have a chart of their own, smaller, with their own scale across and with their reasons. */
function apartChart(q: Question, tests: SwimTest[], wanted: string | null): Charted {
  const shown = tests.filter((t) => t.speed_over_drift !== null && t.steering_gain_mm !== null)
  const spots = shown.map((t): Spot => ({
    x: t.steering_gain_mm as number, y: t.speed_over_drift as number, shape: SHAPES[t.not_counted?.reason ?? 'not_recorded'], hollow: hollow(t), name: spotName(t),
  }))
  const found = shown.findIndex((t) => t.id === wanted)
  const chosen = found >= 0 ? found : null
  const beside = make('div', { class: 'spot-words' })
  const tell = (i: number | null): void => beside.replaceChildren(...(i === null ? [make('p', { class: 'quiet' }, 'Each mark is one test. Point at one, or use the arrow keys, to read it.')] : describe(q, shown[i], null)))
  const chart = quadrant({
    title: 'Tests that do not count.',
    side: ASIDE, reach: reachOf(shown.map((t) => t.steering_gain_mm as number)), low: FLOOR, top: topOf(shown.map((t) => t.speed_over_drift as number)),
    xBar: q.bars.steering_gain_mm_above, yBar: q.bars.speed_over_drift_above,
    names: { y: 'Speed, in multiples of drift', x: 'Gain, mm', left: '', right: '' },
    corner: { text: '', taken: true, filled: false }, spots, chosen, choose: tell, xFormat: gainWords,
  })
  tell(chosen)
  const reasons = reasonsOf(shown)
  const key = make('ul', { class: 'legend quadrant-key' }, ...reasons.map((r) => keyOf({ shape: SHAPES[r.reason], hollow: false }, `${REASONS[r.reason]}, ${counted(r.tests.length, 'test')}`)),
    ...hollowWords(shown).map((w) => keyOf({ shape: SHAPES[shown.find(hollow)?.not_counted?.reason ?? 'not_recorded'], hollow: true }, w)))
  const both = shown.filter((t) => t.reached_both)
  const left = notDrawn(tests)
  const pair = framed(chart, make('div', { class: 'quadrant-side' }, beside, key), () => ({ caption: 'Tests that do not count now', columns: COLUMNS, rows: tableRows(tests) }))
  const root = make('section', { class: 'question-apart' },
    make('h3', {}, 'Tests that do not count'),
    make('p', { class: 'quiet' }, `They are drawn apart, with another scale across, because their physics or their way of measuring is not the present one, or because people changed the world.${both.length === 0 ? '' : ` ${counted(both.length, 'test')} of ${counted(new Set(both.map(worldOf)).size, 'world')} ${both.length === 1 ? 'lies' : 'lie'} beyond both bars.`}`),
    pair.root, ...(left === null ? [] : [make('p', { class: 'quiet' }, left)]))
  return { root, stop: pair.stop }
}

// ---------------------------------------------------------------- one test, its repeats, the watches

/** The same body, started at the same place: once with its own senses, once with shuffled ones. */
async function showTest(place: HTMLElement, t: SwimTest, source: Records, signal: AbortSignal, focus: boolean): Promise<void> {
  place.replaceChildren(waiting())
  const got = await source.get('GET /api/test/{id}', { words: { id: t.id }, signal, keep_ms: FOR_GOOD }).catch(() => null)
  if (!got) return
  if (got.state !== 'answered') {
    place.replaceChildren(noAnswer(got, AWAY, () => void showTest(place, t, source, signal, focus)))
    return
  }
  const p: Paths = got.value
  const frame = frameOf([[0, 0], p.food_mm as [number, number], ...p.own_senses.path_mm as [number, number][], ...p.shuffled.path_mm as [number, number][]])
  const ended = (closer: number): string => `It ended ${mm(Math.abs(closer))} mm ${closer < 0 ? 'farther from' : 'closer to'} the food.`
  const dish = (title: string, kind: 'own' | 'shuffled', run: Paths['own_senses']): HTMLElement => make('div', {},
    trails({ title, label: ended(run.closer_mm), trails: [{ kind, points: run.path_mm as [number, number][] }], marks: [{ at: p.food_mm as [number, number], name: 'food' }], frame, round: true }),
    make('p', {}, ended(run.closer_mm)))
  const heading = make('h3', { tabindex: '-1' }, `The test at tick ${n(p.tick)}`)
  place.replaceChildren(heading,
    make('div', { class: 'dishes' }, dish('Its own senses', 'own', p.own_senses), dish('Senses shuffled', 'shuffled', p.shuffled)),
    make('p', { class: 'quiet' }, `Organism ${n(p.organism)}, seen from above. The same body, the same start, the same scale. It is the one with the middle gain of its group.`))
  if (focus) {
    heading.focus({ preventScroll: true })
    place.scrollIntoView({ block: 'nearest' })
  }
}

function repeats(q: Question, passed: SwimTest): HTMLElement {
  const all = repeatsOf(q, passed.id)
  if (all.length === 0) return make('p', {}, 'The test has not been repeated yet.')
  const good = all.filter((t) => t.reached_both).length
  const result = (t: SwimTest): HTMLElement[] => tried(t) ? [
    standing(t.reached_both ? 'met' : 'not met', t.reached_both ? 'passed' : 'not passed'),
    make('span', {}, [t.speed_over_drift === null ? null : `${speedWords(t.speed_over_drift)} times drift`,
      t.steering_gain_mm === null ? null : `${gainWords(t.steering_gain_mm)} mm`].filter(Boolean).join(', ')),
    make('span', { class: 'quiet' }, directionWords(t) ?? ''),
  ] : [standing('not known'), make('span', {}, NOBODY)]
  return make('section', { class: 'question-repeats' }, make('h3', {}, `Repeated ${n(all.length)} ${all.length === 1 ? 'time' : 'times'}. ${n(good)} passed.`),
    make('ul', {}, ...all.map((t) => make('li', {}, ...result(t)))))
}

/** Where the instrument and the people meet: what people answered in this world. */
async function showDays(place: HTMLElement, q: Question, source: Records, signal: AbortSignal): Promise<void> {
  const got = await source.get('GET /api/watches/{world}', { words: { world: q.world }, query: { world_key: q.world_key }, signal, keep_ms: 0 }).catch(() => null)
  if (got?.state !== 'answered') return
  const w = got.value
  const all = watchesThatTell(w.counts)
  if (all === 0) return
  const days = w.days.map((d) => ({ day: d.day_utc, name: shortDate(d.day_utc).replace(/ \d{4}$/, ''), all: watchesThatTell(d.counts), moved: d.counts.moved_by_itself }))
  const words = 'In {moved} of {all} watches a person saw a body move by itself.'
  const pair = withTable(dayBars(days, `Watches for each day. ${days.map((d) => `${d.name}: ${d.moved} of ${d.all}`).join(', ')}.`), () => ({
    caption: 'Watches for each day', columns: ['Day', 'Saw it move by itself', 'Watches that tell', 'Could not tell', 'Not finished', 'Died'],
    rows: w.days.map((d) => [shortDate(d.day_utc), d.counts.moved_by_itself, watchesThatTell(d.counts), d.counts.could_not_tell, d.counts.not_finished, d.counts.died]),
  }))
  place.replaceChildren(make('h3', {}, 'What people saw in this world'),
    make('p', {}, ...sentence(words, {
      moved: figure('watch_counts', n(w.counts.moved_by_itself), w.tick, { label: 'Watches in which a person saw a body move by itself' }), all: figure('watch_counts', n(all), w.tick, { label: 'Watches that tell' }),
    })), pair.root)
}
