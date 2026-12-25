/** The collection (plan, section 7.1): every kept body on one wall, at one common scale, newest first. */
import { commonWidth } from '../draw/body'
import { type Portrait, portrait, scaleBarOf } from '../draw/portrait'
import { make } from '../hud/dom'
import type { Answer } from '../net/contract'
import { type People, people } from '../net/people'
import { figure } from './figure'
import type { Sheet, Stop } from './host'
import { personWords } from './person'
import { empty, unread, waiting } from './states'
import { counted, n, sentence } from './words'

export type Specimen = Answer<'GET /api/specimens'>['items'][number]

const PAGE = 24
/** Rem. */
const WIDE = 12.2
const HIGH = 9
export const NONE = 'Nothing has been kept yet.'
export const NONE_ENDED = 'No line of a kept body has ended.'

/** What is known about its line at the last stored copy. */
export function statusWords(s: Specimen): string {
  if (s.status === null) return 'Its descendants are counted at the next stored copy.'
  if (s.status.line_ended) return 'Line ended'
  const { living, dormant } = s.status
  return `{living} living ${living === 1 ? 'descendant' : 'descendants'}${living === 0 && dormant > 0 ? `, ${n(dormant)} dormant` : ''}`
}

export function collectionSheet(log: People = people): Sheet<'collection'> {
  return {
    title: 'The collection',
    size: 46,
    place: 'log',
    mount(root, _host, argument): Stop {
      const gone = new AbortController()
      let items: Specimen[] = []
      let drawings: Portrait[] = []
      let ended = false
      let wanted = argument?.number ?? null

      const head = make('p', { class: 'quiet' })
      const filter = make('button', { type: 'button', class: 'act small', 'aria-pressed': 'false' }, 'Line has ended')
      const legend = make('div', { class: 'wall-scale' })
      const bar = make('div', { class: 'wall-bar', hidden: '' }, head, legend, filter)
      const wall = make('ul', { class: 'wall' })
      const foot = make('div', { class: 'wall-foot' })
      root.append(bar, wall, foot)
      filter.addEventListener('click', () => {
        ended = !ended
        filter.setAttribute('aria-pressed', String(ended))
        items = []
        void load(null)
      })

      const draw = (from: number): void => {
        const width = commonWidth(items.flatMap((s) => s.body ? [s.body.length_mm] : []))
        for (const s of items.slice(from)) wall.append(card(s, drawings))
        for (const d of drawings) d.scale(width)
        legend.replaceChildren(...(drawings.length > 0 ? [scaleBarOf(width, WIDE, 0.5)] : []))
      }

      const load = async (before: number | null): Promise<void> => {
        const mine = ended
        if (before === null) {
          for (const d of drawings) d.drop()
          drawings = []
          wall.replaceChildren()
        }
        foot.replaceChildren(waiting())
        try {
          const got = await log.records.get('GET /api/specimens', { query: { before, limit: PAGE, line_ended: ended ? 'true' : null }, signal: gone.signal, keep_ms: 0 })
          if (mine !== ended) return
          if (got.state !== 'answered') {
            foot.replaceChildren(unread(got, () => void load(before)))
            return
          }
          const { total, next_before } = got.value
          const from = items.length
          items = [...items, ...got.value.items]
          bar.hidden = total === 0 && !ended
          head.textContent = ended ? `${counted(total, 'kept body', 'kept bodies')} whose line has ended.` : `${counted(total, 'body', 'bodies')} kept, newest first.`
          foot.replaceChildren(...(items.length === 0 ? [empty(ended ? NONE_ENDED : NONE)] : next_before === null ? [] : [more(next_before)]))
          draw(from)
          show()
        } catch {
          return
        }
      }
      const more = (before: number): HTMLElement => {
        const b = make('button', { type: 'button', class: 'act' }, 'Show older ones')
        b.addEventListener('click', () => {
          const at = items.length
          void load(before).then(() => wall.querySelectorAll<HTMLElement>('.specimen')[at]?.focus())
        })
        return b
      }
      /** The specimen this sheet was opened for. */
      const show = (): void => {
        const card = wanted === null ? null : wall.querySelector<HTMLElement>(`[data-number="${wanted}"]`)
        if (!card) return
        wanted = null
        card.classList.add('here')
        card.scrollIntoView({ block: 'nearest' })
        card.focus({ preventScroll: true })
      }
      void load(null)
      return () => {
        gone.abort()
        for (const d of drawings) d.drop()
      }
    },
  }
}

function card(s: Specimen, drawings: Portrait[]): HTMLElement {
  const name = s.words.state === 'shown' || s.words.state === 'waiting' ? s.words.name : null
  let picture: HTMLElement
  if (s.body) {
    const p = portrait(`specimen/${s.digest}`, s.body, s.pigment_nm, WIDE, HIGH, `Body of organism ${n(s.organism)} at tick ${n(s.tick)}, ${counted(s.body.parts.length, 'part')}`)
    drawings.push(p)
    picture = p.root
  } else picture = make('p', { class: 'wall-none quiet' }, 'It was dormant when it was kept. There is no body to show.')
  const about = { id: s.organism, cell: s.cell }
  const living = s.status?.living ?? 0
  const at = s.status?.at_tick ?? null
  const status = statusWords(s)
  return make('li', { class: 'specimen', 'data-number': String(s.number), tabindex: '-1' },
    make('div', { class: 'wall-picture' }, picture),
    make('h3', {}, `Specimen ${n(s.number)}`),
    ...(name === null ? [] : [make('p', { class: 'person-name' }, name)]),
    make('p', {}, `Organism ${n(s.organism)}, `, ...(s.body ? [figure('organism_nodes', counted(s.body.parts.length, 'part'), s.tick, { label: `Parts of organism ${n(s.organism)}`, about })] : ['dormant'])),
    make('p', { class: 'quiet' }, ...sentence('Kept at tick {t}', { t: figure('tick', n(s.tick), s.tick, { label: `Specimen ${n(s.number)}, kept at tick` }) })),
    make('p', { class: s.status?.line_ended ? 'wall-ended' : 'quiet' }, ...(status.includes('{living}')
      ? sentence(status, { living: figure('descendants', n(living), at, { label: `Living descendants of organism ${n(s.organism)}`, about }) }) : [status]),
      ...(at === null ? [] : [make('span', {}, `counted at tick ${n(at)}`)])),
    ...(s.world_runs ? [] : [make('p', { class: 'quiet' }, 'Its world has ended.')]),
    ...[personWords(s.words, { name: false })].filter((w) => w !== null),
    make('a', { class: 'wall-load', href: `api/specimen/${s.number}`, download: `genesis-specimen-${s.number}.json`, 'aria-label': `Download specimen ${n(s.number)}` }, 'Download'))
}
