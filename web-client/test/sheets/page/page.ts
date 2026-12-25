/** The test page: every sheet in every state, by its address. `?case=line-founder&still=1&flat=1&wait=300`. */
import { plot } from '../../../src/draw/plot'
import { roundRange } from '../../../src/draw/scale'
import { type Answer, parse } from '../../../src/net/contract'
import { fateLines } from '../../../src/sheets/fate'
import { figure } from '../../../src/sheets/figure'
import type { SheetArguments, WorldRef } from '../../../src/sheets/host'
import { sheets, start } from '../../../src/sheets/index'
import { sentence } from '../../../src/sheets/words'
import { fakeHost } from './host'
import { example, headOf, history, long, type Reply, type Route, serve } from './server'

const query = new URLSearchParams(location.search)
const at = (prefix: string, reply: Reply): Route => (path) => path.startsWith(prefix) ? reply : null
const about = at('api/about', example('about.server'))

interface Case {
  name: string
  sheet: 'line' | 'method' | 'chart' | 'fate'
  world: string
  tick: number
  id?: number
  routes: Route[]
}
const Z = headOf('line_from_zero')
const C = headOf('line_continued')
const KEY_C = '211fa1650a6f6237'
const cases: Case[] = [
  { name: 'line-founder', sheet: 'line', world: Z.key, tick: Z.tick, id: Z.id, routes: [history('line_from_zero')] },
  { name: 'line-cut', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued')] },
  { name: 'line-pages', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued', { page: 5 })] },
  { name: 'line-pages-offline', sheet: 'line', world: C.key, tick: C.tick, id: C.id, routes: [history('line_continued', { page: 5, after: 10 })] },
  { name: 'line-long', sheet: 'line', world: C.key, tick: 100, id: C.id, routes: [long('line_continued', 24)] },
  { name: 'line-dormant', sheet: 'line', world: KEY_C, tick: 47192, id: 112867, routes: [at('api/line/', example('line.dormant_step')), at('api/portrait/0/40960', example('portrait.dormant')), at('api/portrait/', example('portrait.awake'))] },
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
const { host, frame, cuts } = fakeHost({
  world, tick: chosen.tick, drawn: !query.has('flat'), still: query.has('still') || matchMedia('(prefers-reduced-motion: reduce)').matches,
}, sheets)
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
Object.assign(window, { sheetsTest: { host, frame, cuts } })
