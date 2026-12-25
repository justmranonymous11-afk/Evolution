/** The method sheet: how a number was measured, always in the same order (plan, section 8). */
import { make } from '../hud/dom'
import type { Answer, FigureKey } from '../net/contract'
import { FOR_GOOD, type Records, records } from '../net/records'
import type { Host, Sheet, SheetArguments, Stop } from './host'
import { noAnswer, waiting } from './states'
import { n } from './words'

export type About = Answer<'GET /api/about'>
type Item = About['checks']['items'][number]

export const STANDING_WORDS: Record<Item['standing'], string> = {
  pass: 'It passes now.',
  fail: 'It fails now.',
  open: 'It is open: neither passed nor failed yet.',
}
const NO_CHECK = 'No check covers this number yet.'
const NO_ENGINE = 'The report does not say which version of the engine these checks ran on.'

/** Failures first, then what is open, then what passes; each group in the order of the report. */
export const byStanding = (items: Item[]): Item[] =>
  (['fail', 'open', 'pass'] as const).flatMap((s) => items.filter((i) => i.standing === s))

/** "A computer model with rules written by people. ..." with the numbers of the server's answer. */
export function originWords(a: About): string {
  const list = a.scales.map((s) => `${s.label.toLowerCase()} ${unitValue(s.value, s.unit)}`).join(', ')
  const c = a.checks
  return `A computer model with rules written by people. The planet is small on purpose; scale factors: ${list}. `
    + `${n(c.passed)} of ${n(c.items.length)} checks pass, ${n(c.failed)} ${c.failed === 1 ? 'fails' : 'fail'}, ${n(c.open)} ${c.open === 1 ? 'is' : 'are'} open.`
}

export const unitValue = (value: number, unit: string): string =>
  `${value.toLocaleString('en', { maximumSignificantDigits: 6 })} ${unit.replace('m/s2', 'm/s\u00b2')}`.trim()

/**
 * The address of the raw answer with what is known filled in, or null when a part of it is not known:
 * a link to the answer about another body would be worse than none.
 */
export function rawAddress(source: string, known: Record<string, number | null | undefined>): string | null {
  let whole = true
  const path = source.replace(/\{(\w+)\}/g, (_, word: string) => {
    const v = known[word]
    if (v === null || v === undefined) whole = false
    return String(v)
  })
  return whole && path.startsWith('/api/') ? path.slice(1) : null
}

const block = (title: string, ...inside: (Node | string)[]): HTMLElement =>
  make('section', { class: 'method-block' }, make('h3', {}, title), ...inside)

const short = (commit: string): string => commit.slice(0, 7)

export function methodSheet(source: Records = records): Sheet<'method'> {
  return {
    title: 'How it was measured',
    size: 32,
    place: null,
    mount(root, host, argument): Stop {
      const gone = new AbortController()
      const { label, value, tick } = argument
      const answer = make('div', { class: 'method' })
      root.append(
        make('div', { class: 'method-value' },
          make('p', { class: 'method-name' }, label),
          make('p', { class: 'method-number' }, value),
          ...(tick === null ? [] : [make('p', { class: 'quiet' }, `at tick ${n(tick)}`)])),
        answer,
      )
      const ask = (): void => {
        answer.replaceChildren(waiting())
        source.get('GET /api/about', { signal: gone.signal, keep_ms: FOR_GOOD }).then(
          (got) => {
            answer.replaceChildren(...(got.state === 'answered' ? describe(got.value, host, argument) : [noAnswer(got, 'The description did not load', ask)]))
          },
          () => {},
        )
      }
      ask()
      return () => gone.abort()
    },
  }
}

function describe(a: About, host: Host, argument: SheetArguments['method']): HTMLElement[] {
  const entry = a.figures.find((f) => f.key === argument.figure)
  return entry
    ? [...explain(a, entry, host, argument), origin(a)]
    : [make('p', { class: 'state' }, 'This server has no description of this number.'), origin(a)]
}

function explain(a: About, f: About['figures'][number], host: Host, argument: SheetArguments['method']): HTMLElement[] {
  const check = f.check === null ? null : a.checks.items.find((c) => c.name === f.check) ?? null
  // A number that says what it is about is never read as one about something else.
  const about = argument.id !== undefined || argument.cell !== undefined
  const path = rawAddress(f.source, {
    world: host.world.value?.id, tick: argument.tick,
    id: about ? argument.id : host.selected.value?.id,
    cell: about ? argument.cell : host.near.value?.cell,
  })
  const parts = [
    ...a.limits.filter((l) => f.limits.includes(l.key)),
    ...a.scales.filter((s) => f.scales.includes(s.key)),
  ]
  return [
    make('p', { class: 'quiet' }, `Unit: ${f.unit}`),
    block('What is counted', make('p', {}, f.counted)),
    block('What it does not mean', make('p', {}, f.not)),
    block('Where it is computed',
      make('p', {}, make('code', {}, `${f.computed.file}, ${f.computed.function}`)),
      make('p', { class: 'quiet' }, ...(a.engine_commit === null
        ? ['This program does not know the commit it was built from.']
        : ['Engine commit ', make('code', { title: a.engine_commit }, short(a.engine_commit)),
            a.engine_changed ? '. The program was built from files that were changed after it.' : '.']))),
    block('Which check covers it', ...(check
      ? [make('p', {}, `\u201c${check.name}\u201d. ${STANDING_WORDS[check.standing]}`),
          ...(a.checks.engine_commit === null ? [make('p', { class: 'quiet' }, NO_ENGINE)] : [])]
      : [make('p', {}, NO_CHECK)])),
    block('Raw answer', make('p', {}, path === null
      ? make('code', {}, f.source)
      : make('a', { href: path, target: '_blank', rel: 'noopener' }, `/${path}`))),
    block('Limits and scale factors', parts.length === 0
      ? make('p', {}, 'None applies to this number.')
      : make('dl', { class: 'facts' }, ...parts.map((p) => make('div', {},
          make('dt', {}, p.label), make('dd', {}, unitValue(p.value, p.unit)), make('dd', { class: 'quiet' }, p.meaning))))),
  ]
}

/** The last page of every method sheet. */
function origin(a: About): HTMLElement {
  const row = (i: Item): HTMLElement => make('li', { 'data-standing': i.standing },
    make('span', { class: 'standing' }, i.standing === 'pass' ? 'passes' : i.standing === 'fail' ? 'fails' : 'open'), i.name)
  const listed = byStanding(a.checks.items)
  const first = listed.filter((i) => i.standing !== 'pass')
  const rest = listed.filter((i) => i.standing === 'pass')
  return make('section', { class: 'origin' },
    make('h3', {}, 'Where this world comes from'),
    make('p', {}, originWords(a)),
    ...(a.checks.engine_commit === null ? [make('p', { class: 'quiet' }, NO_ENGINE)] : []),
    make('ul', { class: 'checks' }, ...first.map(row)),
    ...(rest.length === 0 ? [] : [make('details', {},
      make('summary', {}, `The ${n(rest.length)} checks that pass`), make('ul', { class: 'checks' }, ...rest.map(row)))]),
  )
}

/** Whether every key the page can ask about has a description; for the tests of both lanes. */
export const missingDescriptions = (a: About, keys: readonly FigureKey[]): FigureKey[] =>
  keys.filter((k) => !a.figures.some((f) => f.key === k))
