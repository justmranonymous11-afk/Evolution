/** The test page: every sheet in every state, by its address. `?case=line-founder&still=1&flat=1&wait=300`. */
import { plot } from '../../../src/draw/plot'
import { roundRange } from '../../../src/draw/scale'
import { type Answer, parse } from '../../../src/net/contract'
import { fateLines } from '../../../src/sheets/fate'
import { figure } from '../../../src/sheets/figure'
import type { Arrival, SheetArguments, WorldRef } from '../../../src/sheets/host'
import { sheets, start } from '../../../src/sheets/index'
import { sentence } from '../../../src/sheets/words'
import { fakeHost } from './host'
import { asked, changed, example, headOf, history, long, manySpecimens, NOT_HERE, type Reply, type Route, serve } from './server'

const query = new URLSearchParams(location.search)
const at = (prefix: string, reply: Reply): Route => (path) => path.startsWith(prefix) ? reply : null
/** Only for what the page sends. */
const post = (prefix: string, reply: Reply | ((body: Record<string, unknown>) => Reply)): Route => (path, _, a) =>
  a.method === 'POST' && path.startsWith(prefix) ? typeof reply === 'function' ? reply(a.body ?? {}) : reply : null
/**
 * A log that stores what comes, once for each `request_id` as the real one does, and whose first `lost` answers do not arrive.
 * What it stored lies in `window.stored`.
 */
const loses = (prefix: string, reply: Reply | ((body: Record<string, unknown>) => Reply), lost = 1): Route => {
  const first = new Map<unknown, { asked: string; answer: Reply }>()
  let left = lost
  return post(prefix, (body) => {
    Object.assign(window, { stored: first })
    const asked = JSON.stringify(body)
    const known = first.get(body.request_id)
    if (known && known.asked !== asked) return example('keep.refused_bad_parameter')
    const answer = known?.answer ?? (typeof reply === 'function' ? reply(body) : reply)
    first.set(body.request_id, { asked, answer })
    return left-- > 0 ? 'offline' : answer
  })
}
/** Only until the script says that the fault is over. */
const until = (route: Route): Route => (...a) => 'mended' in window ? null : route(...a)
const about = at('api/about', example('about.server'))

interface Case {
  name: string
  sheet: 'line' | 'method' | 'chart' | 'fate' | 'watch' | 'keep' | 'collection' | 'log' | 'question'
  world: string
  tick: number
  id?: number
  routes: Route[]
  speed?: number
  arrives?: Arrival[]
  /** Where this browser was last: world key, tick, and hours ago. */
  before?: [key: string, tick: number, hours: number]
  kept?: number[]
}
const Z = headOf('line_from_zero')
const C = headOf('line_continued')
const KEY_C = '211fa1650a6f6237'
const answered = (body: Record<string, unknown>): Reply => example({
  moved_by_itself: 'watch.answered', water_carried_it: 'watch.answered_agree', died: 'watch.died', not_finished: 'watch.not_finished',
}[body.answer as string] ?? 'watch.answered_agree')
const peopleLog: Route[] = [
  post('api/watches', example('watch.opened')), post('api/watch/', answered), post('api/notes', example('note.waiting')), post('api/looks', example('look.stored')),
  post('api/specimens', example('keep.kept')), post('api/mine/delete_words', example('mine.deleted_words')),
  at('api/watches/', example('watches.none_moved')), at('api/looks/', example('looks.all')), at('api/specimens', example('collection.two')),
  at('api/log/check', example('log_check.holds')), at('api/log', example('log.newest')), at('api/mine', example('mine.export')),
  at('api/organism/', example('organism.carried')),
]
const look = (name: string, more: Partial<Case> = {}): Case => ({ name, sheet: 'watch', world: KEY_C, tick: 40960, speed: 13, routes: peopleLog, ...more })
const keeping = (name: string, routes: Route[] = []): Case => ({ name, sheet: 'keep', world: KEY_C, tick: 40960, id: 88871, routes: [...routes, ...peopleLog] })
const wall = (name: string, routes: Route[] = []): Case => ({ name, sheet: 'collection', world: KEY_C, tick: 40960, routes: [...routes, ...peopleLog] })
const logs = (name: string, routes: Route[] = [], more: Partial<Case> = {}): Case => ({ name, sheet: 'log', world: KEY_C, tick: 40960, routes: [...routes, ...peopleLog], ...more })
const asks = (name: string, reply: Reply, more: Route[] = []): Case => ({ name, sheet: 'question', world: KEY_C, tick: 100352, routes: [...more, at('api/question/', reply), at('api/test/', example('test.paths')), at('api/watches/', example('watches.none_moved'))] })
const sinceRoute = (name: string): Route => at('api/since/', example(name))
const cases: Case[] = [
  look('watch'),
  look('watch-dormant', { routes: [
    at('api/organism/', example('organism.refused_dormant')), at('api/fate/', example('fate.dormant')),
    post('api/watch/', changed('watch.answered_agree', () => ({ measured: null, disagree: null }))), ...peopleLog,
  ] }),
  look('watch-stayed', { routes: [
    post('api/watch/', changed('watch.answered_agree', () => ({ measured: {
      every_ticks: 4, own_mm: 0, water_mm: 0, rose_mm: 0,
      body_path_mm: Array.from({ length: 65 }, () => [0, 0, 0]), water_path_mm: Array.from({ length: 65 }, (_, i) => [0.004 * i, -0.012 * i, 0]),
    } }))), ...peopleLog,
  ] }),
  look('watch-died', { routes: [at('api/organism/', example('organism.refused_dead')), at('api/fate/', changed('fate.dead', () => ({ death: { tick: 41056, cause: 'senescence' } }))), ...peopleLog] }),
  look('watch-paused', { speed: 0 }),
  look('watch-old-server', { routes: [at('api/organisms/', example('organisms.place'))] }),
  look('watch-log-stops', { routes: [post('api/watches', example('watch.refused_log_offline')), at('api/organisms/', example('organisms.place')), ...peopleLog] }),
  look('watch-answer-lost', { routes: [post('api/watch/', example('watch.refused_log_offline')), ...peopleLog] }),
  look('watch-limit', { routes: [post('api/watches', example('watch.refused_limit_watches')), at('api/organisms/', example('organisms.place')), ...peopleLog] }),
  look('watch-nobody', { routes: [post('api/watches', example('watch.refused_nobody_awake')), ...peopleLog] }),
  look('watch-gone', { arrives: ['gone', 'arrived'] }),
  look('watch-gone-uncounted', { arrives: ['gone', 'arrived'], routes: [at('api/organisms/', example('organisms.place'))] }),
  look('watch-no-list', { routes: [until(at('api/organisms/', 'offline')), at('api/organisms/', example('organisms.place'))] }),
  look('watch-died-before', { routes: [at('api/organism/', example('organism.refused_dead')), at('api/fate/', changed('fate.dead', () => ({ death: { tick: 40961, cause: 'senescence' } }))), ...peopleLog] }),
  // The server stores the answer, but its reply is lost.
  look('watch-stored-unsaid', { routes: [loses('api/watch/', answered, 2), ...peopleLog] }),
  look('watch-opened-unsaid', { routes: [loses('api/watches', example('watch.opened')), ...peopleLog] }),
  look('watch-never-opened', { routes: [post('api/watches', 'offline'), at('api/organisms/', example('organisms.place')), ...peopleLog] }),
  look('watch-late', { routes: [post('api/watch/', example('watch.answered_late')), ...peopleLog] }),
  look('watch-gone-at-once', { routes: [post('api/watches', example('watch.opened_gone')), ...peopleLog] }),
  look('watch-begins-later', { routes: [post('api/watches', changed('watch.opened', () => ({ begin_from_tick: 41030 }))), ...peopleLog] }),
  // A server that does not know which bodies were drawn from all that are awake.
  look('watch-no-lots', { routes: [post('api/watch/', changed('watch.answered_agree', () => ({ counts_by_lot: undefined }))), ...peopleLog] }),
  look('watch-interrupted', { arrives: ['interrupted', 'arrived'] }),
  keeping('keep'),
  keeping('keep-dead', [at('api/fate/', example('fate.dead'))]),
  keeping('keep-too-late', [post('api/specimens', example('keep.refused_died_before_keep'))]),
  keeping('keep-genes', [post('api/specimens', example('keep.refused_genes_do_not_match'))]),
  keeping('keep-already', [post('api/specimens', example('keep.refused_already_kept'))]),
  keeping('keep-limit', [post('api/specimens', example('keep.refused_limit_specimens'))]),
  keeping('keep-busy', [post('api/specimens', example('watch.refused_log_busy'))]),
  keeping('keep-old-server', [at('api/', NOT_HERE)]),
  keeping('keep-stored-unsaid', [loses('api/specimens', example('keep.kept'))]),
  keeping('keep-genes-unknown', [post('api/specimens', example('keep.genes_unknown'))]),
  keeping('keep-no-deaths', [post('api/specimens', example('keep.refused_deaths_not_recorded'))]),
  wall('collection'), wall('collection-others', [at('api/specimens', example('collection.others_see'))]),
  wall('collection-many', [at('api/specimens', manySpecimens())]),
  wall('collection-empty', [at('api/specimens', example('collection.empty'))]), wall('collection-offline', [at('api/specimens', 'offline')]),
  logs('log', [sinceRoute('since.continued')], { before: [KEY_C, 40000, 5] }),
  logs('log-since-founders', [sinceRoute('since.from_zero')], { world: Z.key, tick: 9000, before: [Z.key, 8192, 26], kept: [2442, 91, 201] }),
  logs('log-little', [sinceRoute('since.little_changed')], { before: [KEY_C, 40800, 1], kept: [88871] }),
  logs('log-long-away', [at('api/since/', changed('since.from_zero', (s) => ({ from_tick: 2048, then: { ...s['then'] as object, total: 1240, row_tick: 2048 }, born: 6043, died: 3000, causes: [{ cause: 'atp_starvation', count: 2100 }, { cause: 'senescence', count: 900 }], survivors: { left: 41, lines: (s['survivors'] as { lines: object[] }).lines.slice(0, 41) } })))], { world: Z.key, tick: 9000, before: [Z.key, 2048, 300] }),
  logs('log-restarted', [sinceRoute('since.refused_world_restarted')], { before: [Z.key, 9000, 30], kept: [5] }),
  logs('log-first-visit'),
  logs('log-broken', [at('api/log/check', example('log_check.broken'))]),
  logs('log-note-stored-unsaid', [loses('api/notes', example('note.waiting'))]),
  logs('log-words-on-disk', [post('api/mine/delete_words', example('mine.deleted_words_later'))]),
  logs('log-next-day', [at('api/log', example('log.lots'))]),
  // The first entry of every log is the secret of its first day.
  logs('log-secret-only', [at('api/log/check', example('log_check.holds')), at('api/log', changed('log.lots', (l) => ({ total: 1, look_days: [], entries: (l['entries'] as object[]).slice(-1) })))]),
  logs('log-record-offline', [at('api/since/', example('line.refused_offline'))], { before: [KEY_C, 40000, 5] }),
  logs('log-note-refused', [post('api/notes', example('since.refused_tick_ahead'))]),
  logs('log-empty', [at('api/log', example('log.empty'))]),
  logs('log-offline', [at('api/log', example('log.refused_offline'))]),
  logs('log-old-server', [at('api/', NOT_HERE)], { before: [KEY_C, 40000, 5] }),
  asks('question', example('question.tested')),
  asks('question-not-tested', example('question.not_tested_yet')),
  asks('question-nobody-fits', example('question.nobody_fits')),
  asks('question-no-tests', example('question.no_tests')),
  asks('question-passed', example('question.passed')),
  asks('question-repeat-untested', changed('question.passed', (q) => ({
    tests: (q['tests'] as Record<string, unknown>[]).map((t, i, all) => i === all.findIndex((o) => o.repeat_of !== null)
      ? { ...t, speed_over_drift: null, steering_gain_mm: null, directions: null, reached_both: false, bodies: 0, has_paths: false } : t),
  }))),
  asks('question-prepared', example('question.prepared')),
  asks('question-old-server', NOT_HERE, [at('api/', NOT_HERE)]),
  { name: 'line-founder', sheet: 'line', world: Z.key, tick: Z.tick, id: Z.id, routes: [history('line_from_zero')] },
  { name: 'line-cut', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued')] },
  { name: 'line-pages', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued', { page: 5 })] },
  { name: 'line-pages-offline', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued', { page: 5, after: 10 })] },
  { name: 'line-long', sheet: 'line', world: C.key, tick: 100, id: C.id, routes: [long('line_continued', 24)] },
  { name: 'line-genes-unknown', sheet: 'line', world: KEY_C, tick: 47192, id: 112867, routes: [at('api/line/', changed('line.dormant_step', (l) => ({
    steps: (l['steps'] as object[]).map((s) => ({ ...s, genome_hash: null, birth_genes: 'unknown' })),
  }))), at('api/portrait/', example('portrait.awake'))] },
  { name: 'line-dormant', sheet: 'line', world: KEY_C, tick: 47192, id: 112867, routes: [at('api/line/', example('line.dormant_step')), at('api/portrait/0/40960', example('portrait.dormant')), at('api/portrait/', example('portrait.awake'))] },
  { name: 'line-no-body', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [until(at('api/portrait/', example('portrait.refused_no_copy'))), history('line_continued')] },
  { name: 'line-vent', sheet: 'line', world: Z.key, tick: 9000, id: 5300, routes: [at('api/line/', example('line.vent_cell')), at('api/portrait/', example('portrait.single_cell'))] },
  { name: 'line-no-bodies', sheet: 'line', world: KEY_C, tick: 47192, id: 112915, routes: [at('api/line/', example('line.no_portraits'))] },
  { name: 'line-offline', sheet: 'line', world: KEY_C, tick: 47192, id: 112915, routes: [at('api/line/', example('line.refused_offline'))] },
  { name: 'line-no-connection', sheet: 'line', world: KEY_C, tick: 47192, id: 112915, routes: [at('api/', 'offline')] },
  { name: 'line-old-server', sheet: 'line', world: KEY_C, tick: 47192, id: 112915, routes: [] },
  { name: 'line-not-on-record', sheet: 'line', world: KEY_C, tick: 47192, id: 999, routes: [at('api/line/', example('line.refused_not_on_record'))] },
  { name: 'line-loading', sheet: 'line', world: KEY_C, tick: 47192, id: 112915, routes: [at('api/', 'never')] },
  { name: 'method', sheet: 'method', world: KEY_C, tick: 47192, routes: [about] },
  { name: 'method-no-check', sheet: 'method', world: KEY_C, tick: 47192, routes: [about] },
  { name: 'method-offline', sheet: 'method', world: KEY_C, tick: 47192, routes: [at('api/', 'offline')] },
  { name: 'method-loading', sheet: 'method', world: KEY_C, tick: 47192, routes: [at('api/', 'never')] },
  { name: 'chart', sheet: 'chart', world: KEY_C, tick: 98304, routes: [about] },
  { name: 'fate', sheet: 'fate', world: KEY_C, tick: 40960, routes: [about] },
]
const chosen = cases.find((c) => c.name === query.get('case')) ?? cases[0]
if (query.get('case') !== 'live') serve([...chosen.routes, about], Number(query.get('wait') ?? 30))

const world: WorldRef = query.get('case') === 'live'
  ? { id: 0, key: null, name: 'canonical', kind: 'main' }
  : { id: 0, key: chosen.world, name: 'canonical', kind: 'main' }
if (chosen.before) {
  const [key, tick, hours] = chosen.before
  const last = { world_key: key, tick, utc: new Date(Date.now() - hours * 3_600_000).toISOString() }
  localStorage.setItem('genesis.visit', JSON.stringify({ last, from: null }))
  localStorage.setItem('genesis.marked', JSON.stringify((chosen.kept ?? []).map((id) => ({ world_key: key, id, mark: 'kept' }))))
}
const fake = fakeHost({
  speed: Number(query.get('speed') ?? chosen.speed ?? 13), arrives: chosen.arrives ?? ['arrived'],
  places: [{ cell: 1855, living: 61, depth_m: 4 }, { cell: 951, living: 40, depth_m: 6 }],
  world, tick: chosen.tick, drawn: !query.has('flat'), still: query.has('still') || matchMedia('(prefers-reduced-motion: reduce)').matches,
}, sheets)
const { host, frame, cuts } = fake
start(host)

const find = (id: string): HTMLElement => document.getElementById(id) as HTMLElement
const live = query.get('case') === 'live'
find('case').textContent = live ? 'A running server.' : `Case: ${chosen.name}. Example answers, not a running world.`
if (live) find('stamp').textContent = 'Test page'
const opener = (text: string, open: () => void): void => {
  const b = document.createElement('button')
  b.type = 'button'
  b.textContent = text
  b.addEventListener('click', open)
  find('openers').append(b)
}
const line: SheetArguments['line'] = { id: Number(query.get('id') ?? chosen.id ?? 112915) }
if (chosen.sheet === 'line') opener('Follow its line back', () => host.open('line', line))
else if (chosen.sheet === 'watch') opener('Look', () => host.open('watch', null))
else if (chosen.sheet === 'keep') opener('Keep', () => host.open('keep', { id: chosen.id ?? 0 }))
else if (chosen.sheet === 'collection') opener('The collection', () => host.open('collection', query.has('number') ? { number: Number(query.get('number')) } : null))
else if (chosen.sheet === 'log') opener('Log', () => host.open('log', query.has('seq') ? { seq: Number(query.get('seq')) } : null))
else if (chosen.sheet === 'question') opener('Question', () => host.open('question', query.has('test') ? { test: query.get('test') as string } : null))
else if (chosen.sheet === 'method') {
  const own = chosen.name === 'method-no-check'
  const p = document.createElement('p')
  p.append(...sentence(own ? 'Living {v}' : 'While pushing, it moves {v} against the water.', {
    v: own ? figure('living', '8,167', 47192) : figure('organism_own_speed', '0.573 mm/s', 40960, { about: { id: 73166 } }),
  }))
  find('openers').append(p)
} else if (chosen.sheet === 'fate') {
  for (const name of ['fate.awake', 'fate.dormant', 'fate.dead', 'fate.line_ended', 'fate.dead_not_recorded']) {
    const reply = example(name)
    if (typeof reply === 'string') continue
    const parsed = parse('GET /api/fate/{world}/{id}', reply.answer)
    if (parsed.ok) find('chart').append(document.createElement('hr'), ...fateLines(parsed.value))
  }
} else {
  const reply = example('series.eruption')
  const other = example('series.continued')
  if (typeof reply === 'string' || typeof other === 'string') throw new Error('no series')
  const s = reply.answer as Answer<'GET /api/series/{world}'>
  const o = other.answer as Answer<'GET /api/series/{world}'>
  const [low, high] = roundRange([...s.rows, ...o.rows].map((r) => r.living), { zero: true })
  const chart = plot({
    title: 'Living bodies over time in two worlds from the same copy',
    x: { label: 'Tick', low: s.rows[0].tick, high: s.rows[s.rows.length - 1].tick },
    y: { label: 'Living', low, high },
    marks: [
      { kind: 'rule', name: 'eruption', axis: 'x', at: s.events[0].tick },
      { kind: 'line', name: 'untouched', points: o.rows.map((r) => [r.tick, r.living]) },
      { kind: 'line', name: 'with the eruption', ink: 'accent', dashed: true, points: s.rows.map((r) => [r.tick, r.living]) },
    ],
    shape: { ratio: 0.55 },
    table: () => ({
      caption: 'Living bodies in two worlds', columns: ['Tick', 'With the eruption', 'Untouched'],
      rows: s.rows.map((r) => [r.tick, r.living, o.rows.find((q) => q.tick === r.tick)?.living ?? null]),
    }),
  })
  find('chart').append(chart.root)
}
find('cases').append(...cases.map((c) => {
  const a = document.createElement('a')
  const q = new URLSearchParams(query)
  q.set('case', c.name)
  a.href = `?${q}`
  a.textContent = c.name
  if (c === chosen) a.setAttribute('aria-current', 'page')
  return a
}))
Object.assign(window, { sheetsTest: { host, frame, cuts, asked, fake } })
