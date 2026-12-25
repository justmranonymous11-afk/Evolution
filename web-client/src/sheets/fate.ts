/** What became of a body that is not awake, for the card (plan, section 4.1). */
import { make } from '../hud/dom'
import { type Answer, CAUSE_WORDS, fateWords } from '../net/contract'
import { type Records, records } from '../net/records'
import { figure } from './figure'
import type { Host, Stop } from './host'
import { n, replaced } from './words'

export type Fate = Answer<'GET /api/fate/{world}/{id}'>

/** The sentences of `fateWords`, with a button for each number and for the cause. */
export function fateLines(f: Fate): HTMLElement[] {
  const about = { id: f.id, ...(f.cell === null ? {} : { cell: f.cell }) }
  const d = f.descendants
  return fateWords(f).map((text, i) => {
    const pieces: [string, Node][] = []
    if (f.state === 'dead' && i === 0 && f.death !== null && f.death.tick !== null) {
      const { tick, cause } = f.death
      pieces.push([n(tick), figure('tick', n(tick), tick, { label: 'Tick of death', about })],
        [CAUSE_WORDS[cause], figure('death_cause', CAUSE_WORDS[cause], tick, { about })])
    } else if (f.state === 'dead' && f.line_ended) pieces.push([n(d.at_tick), figure('descendants', n(d.at_tick), d.at_tick, { label: 'Counted at tick', about })])
    else if (f.state === 'dead') {
      pieces.push([n(d.living), figure('descendants', n(d.living), d.at_tick, { label: 'Living descendants', about })],
        [n(d.dormant), figure('descendants', n(d.dormant), d.at_tick, { label: 'Dormant descendants', about })])
    }
    return make('p', { class: 'fate' }, ...replaced(text, pieces))
  })
}

/**
 * Fills `root` when the server has answered, and leaves it as it is until then: a server without this
 * address gives no sentence. `found` is told what became of the body.
 */
export function showFate(root: HTMLElement, host: Host, id: number, found: (f: Fate) => void = () => {}, source: Records = records): Stop {
  const gone = new AbortController()
  const world = host.world.value
  if (world) {
    source.get('GET /api/fate/{world}/{id}', { words: { world: world.id, id }, query: { world_key: world.key }, signal: gone.signal, keep_ms: 5000 }).then((got) => {
      if (got.state !== 'answered') return
      root.replaceChildren(...fateLines(got.value))
      found(got.value)
    }, () => {})
  }
  return () => gone.abort()
}
