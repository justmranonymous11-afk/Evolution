/** The first block of the log: what happened since this browser was last here. */
import { remain } from '../draw/remain'
import { withTable } from '../draw/table'
import { make } from '../hud/dom'
import { CAUSE_WORDS } from '../net/contract'
import type { Marks, Seen } from '../net/people'
import type { Records } from '../net/records'
import { figure } from './figure'
import type { WorldRef } from './host'
import { drawnOf, mostDeaths, type Said, type Since, sinceWords, STILL_KEPT } from './since_model'
import { failed, waiting } from './states'
import { counted, n, replaced, spanOf } from './words'

/**
 * Fills `root`, or leaves it empty: on a first visit, and while the server has no answer, there is no
 * such block at all. A record that is away is said.
 */
export async function showSince(root: HTMLElement, world: WorldRef, from: Seen | null, marks: Marks, source: Records, signal: AbortSignal, now = Date.now()): Promise<void> {
  if (from === null || world.key === null) return
  const heading = make('h3', { class: 'log-heading' }, 'Since you were last here')
  root.replaceChildren(heading, waiting('Waiting for the record of the time between'))
  const ids = marks.of(from.world_key)
  const got = await source.get('GET /api/since/{world}', {
    words: { world: world.id }, query: { tick: from.tick, world_key: from.world_key, ids: ids.length === 0 ? null : ids.join(',') }, signal, keep_ms: 60_000,
  })
  if (got.state === 'refused' && got.refusal.code !== 'offline') {
    const text = got.refusal.text_key === 'world_restarted' && marks.keptAny ? `${got.refusal.text} ${STILL_KEPT}` : got.refusal.text
    root.replaceChildren(heading, make('p', { class: 'lead' }, text))
    return
  }
  if (got.state === 'refused') {
    root.replaceChildren(heading, failed(got.refusal.text, () => { showSince(root, world, from, marks, source, signal).catch(() => {}) }))
    return
  }
  if (got.state !== 'answered') {
    root.replaceChildren()
    return
  }
  const s = got.value
  heading.append(make('span', { class: 'quiet' }, ` ${counted(s.tick - s.from_tick, 'tick')}, ${spanOf(Math.max(0, now - Date.parse(from.utc)))}`))
  root.replaceChildren(heading, make('div', { class: 'since-words' }, ...sinceWords(s).map((w) => make('p', { class: 'lead' }, ...pieces(w, s)))), ...drawing(s))
}

/** The numbers of a sentence as buttons. */
function pieces(w: Said, s: Since): (Node | string)[] {
  const f = figure
  if (w.rule === 'counts') {
    const most = mostDeaths(s)
    return replaced(w.text, [
      [n(s.born), f('births', n(s.born), s.tick)], [n(s.died), f('deaths', n(s.died), s.tick)],
      ...(most ? [[most.cause, f('death_cause', most.cause, s.tick)] as [string, Node]] : []),
    ])
  }
  if (w.rule === 'survivors') {
    const { left } = s.survivors
    return replaced(w.text, [[n(left), f('survivors', n(left), s.tick)], [n(s.then.total), f('living', n(s.then.total), s.from_tick, { label: 'Awake or dormant when you left' })]])
  }
  return [w.text]
}

function drawing(s: Since): HTMLElement[] {
  const { lines, left } = s.survivors
  if (lines.length === 0) return []
  const most = lines.length < left ? `The ${n(lines.length)} with the most descendants are drawn.` : ''
  const label = `On the left the ${n(s.then.total)} who were here at tick ${n(s.from_tick)}, on the right the ${n(s.now.total)} who are here at tick ${n(s.tick)}. Lines join the ${n(left)} of whom something remains.`
  const total = (count: number, tick: number, name: string): Node[] => [
    make('p', {}, figure('living', n(count), tick, { label: `Awake or dormant at tick ${n(tick)}` })), make('p', { class: 'quiet' }, name)]
  const pair = withTable(make('div', {},
    remain(drawnOf(s), label, total(s.then.total, s.from_tick, 'when you left'), total(s.now.total, s.tick, 'now')),
    make('p', { class: 'quiet remain-note' }, `Awake and dormant, counted through both parents. A line is drawn only where the body or a descendant remains; a thicker line has more descendants. ${most}`.trim())),
  () => ({
    caption: `Born ${n(s.born)}, died ${n(s.died)}. Those of whom something remains, most descendants first.`,
    columns: ['Organism', 'Still here itself', 'Descendants now'],
    rows: lines.map((l) => [n(l.id), l.itself ? 'yes' : 'no', l.now]),
  }))
  const causes = s.causes.length < 2 ? [] : [make('details', { class: 'since-causes' }, make('summary', {}, 'All causes of death'),
    make('dl', { class: 'facts' }, ...s.causes.map((c) => make('div', {}, make('dt', {}, CAUSE_WORDS[c.cause]), make('dd', {}, n(c.count))))))]
  return [pair.root, ...causes]
}
