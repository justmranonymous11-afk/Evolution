/** "Since you were last here": at most four sentences, by fixed rules in a fixed order (plan, section 7.2). */
import { type Answer, CAUSE_WORDS, littleChanged } from '../net/contract'
import { n, percent } from './words'

export type Since = Answer<'GET /api/since/{world}'>
type Followed = Since['followed'][number]

export const LITTLE = 'Little changed. That is a result too.'
export const NO_TIME = 'No tick has passed in this world since then.'
export const STILL_KEPT = 'What you kept is still in the collection.'

/**
 * The most common cause, when it is certain: with enough deaths of unknown cause it could be another
 * one, and then nothing is said.
 */
export function mostDeaths(s: Since): { cause: string; share: string } | null {
  const known = s.causes.filter((c) => c.cause !== 'not_recorded').sort((a, b) => b.count - a.count)
  const unknown = s.causes.find((c) => c.cause === 'not_recorded')?.count ?? 0
  const [first, second] = known
  if (!first || first.count <= (second?.count ?? 0) + unknown) return null
  return { cause: CAUSE_WORDS[first.cause], share: percent(first.count, s.died) }
}

/** The one thing to say about a body that this browser kept or followed. A line that ended comes first. */
export function changedOne(all: Followed[]): Followed | null {
  const changed = all.filter((f) => f.changed)
  return changed.find((f) => f.line_ended) ?? changed.find((f) => f.state === 'dead') ?? changed[0] ?? null
}

/** When nothing became of any of them, what is so now. The sentence names the rule by which it chose one. */
export function sameWords(all: Followed[]): string | null {
  const left = (f: Followed): number => f.descendants.living + f.descendants.dormant
  const most = all.reduce<Followed | null>((a, b) => a !== null && left(a) >= left(b) ? a : b, null)
  if (most && left(most) > 0) {
    const { living, dormant } = most.descendants
    const who = all.length === 1 ? `Organism ${n(most.id)}, which you looked at or kept, now has`
      : `Of ${n(all.length)} bodies you looked at or kept, organism ${n(most.id)} has the most descendants now:`
    return `${who} ${n(living)} living and ${n(dormant)} dormant${all.length === 1 ? ' descendants' : ''}.`
  }
  const here = all.find((f) => f.state === 'awake') ?? all.find((f) => f.state === 'dormant')
  return here ? `Organism ${n(here.id)}, which you looked at or kept, is still ${here.state}. It has no descendants so far.` : null
}

export function followedWords(f: Followed): string {
  const who = `Organism ${n(f.id)}`
  if (f.state === 'dormant') return `${who} is dormant now. It keeps its number and may wake.`
  if (f.state === 'awake') return f.woke_between === null ? `${who} is awake again.` : `${who} woke between tick ${n(f.woke_between[0])} and tick ${n(f.woke_between[1])}.`
  const died = f.death === null || f.death.tick === null ? `${who} died.` : `${who} died at tick ${n(f.death.tick)}.`
  if (f.line_ended) return `${died} Its line has ended.`
  const { living, dormant } = f.descendants
  if (dormant === 0) return `${died} ${n(living)} ${living === 1 ? 'descendant lives' : 'descendants live'}.`
  return living === 0
    ? `${died} ${n(dormant)} ${dormant === 1 ? 'descendant is' : 'descendants are'} left, dormant.`
    : `${died} ${n(living)} living and ${n(dormant)} dormant descendants are left.`
}

export interface Said {
  /** Which rule it follows. */
  rule: 'counts' | 'survivors' | 'followed' | 'little'
  text: string
}

export function sinceWords(s: Since): Said[] {
  // A paused world, or a page that was opened again at once.
  if (s.tick === s.from_tick) return [{ rule: 'little', text: NO_TIME }]
  const out: Said[] = []
  const most = mostDeaths(s)
  out.push({
    rule: 'counts',
    text: `${n(s.born)} ${s.born === 1 ? 'was' : 'were'} born and ${n(s.died)} died.${most ? ` Most deaths: ${most.cause}, ${most.share} %.` : ''}`,
  })
  if (s.then.total > 0 && s.now.total > 0) {
    out.push({ rule: 'survivors', text: `Everyone here now comes from ${n(s.survivors.left)} of the ${n(s.then.total)} who were here when you left.` })
  }
  const one = changedOne(s.followed)
  const about = one ? followedWords(one) : sameWords(s.followed)
  if (about !== null) out.push({ rule: 'followed', text: about })
  if (littleChanged(s.then, s.now)) out.push({ rule: 'little', text: LITTLE })
  return out
}

// ---------------------------------------------------------------- the drawing

export interface Strand {
  id: number
  /** Share of the height from the top, on the left and on the right. */
  from: number
  to: number
  /** Its thickness follows its descendants, from 0 to 1. */
  weight: number
}

export interface Drawn {
  /** Heights as shares of the larger of the two totals. */
  left: number
  right: number
  /** The part of the left column that still has somebody here. */
  remain: number
  strands: Strand[]
}

/**
 * Two columns as high as the two counts, and one line for each named body that is still here or has
 * descendants here. The lines begin inside the part that remains and end all over the right column,
 * since everyone there comes from them.
 */
export function drawnOf(s: Since): Drawn {
  const most = Math.max(1, s.then.total, s.now.total)
  const left = s.then.total / most
  const right = s.now.total / most
  const remain = s.then.total === 0 ? 0 : left * s.survivors.left / s.then.total
  const { lines } = s.survivors
  const top = Math.max(1, ...lines.map((l) => l.now + (l.itself ? 1 : 0)))
  return {
    left, right, remain,
    strands: lines.map((l, i) => {
      const at = (i + 0.5) / lines.length
      return { id: l.id, from: at * remain, to: at * right, weight: Math.sqrt((l.now + (l.itself ? 1 : 0)) / top) }
    }),
  }
}
