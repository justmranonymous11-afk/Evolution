/** Keep (plan, section 7.1): one body is copied into the collection. It changes nothing in the world. */
import { make } from '../hud/dom'
import { type Answer, fill, NAME_MAX, REFUSALS, WORDS_MAX } from '../net/contract'
import { type Marks, marks, type People, people, tidy } from '../net/people'
import { type Got, type Records, records } from '../net/records'
import { covered, retitle } from './heading'
import type { Sheet, SheetName, Stop, WorldRef } from './host'
import { personWords, wordField } from './person'
import { failed, waiting, whyNot } from './states'
import { n, sentence } from './words'
import { figure } from './figure'

type Kept = Answer<'POST /api/specimens'>

const TEXT = 'Its genes, body, place and parents are copied into the collection. This does not help it or harm it. The world does not know. When its line is gone, it can still be tested.'
const AWAY = 'The log does not answer. Nothing can be kept now.'
const NOT_HERE = 'Nothing is kept from this page: a program runs it, or it shows a prepared world.'

export function keepSheet(has: (sheet: SheetName) => boolean, log: People = people, own: Marks = marks, source: Records = records): Sheet<'keep'> {
  return {
    title: 'Keep',
    size: 32,
    place: 'log',
    mount(root, host, { id }): Stop {
      const gone = new AbortController()
      /** The world this sheet has asked about, with its key. */
      let begun: string | null = null
      retitle(root, `Keep organism ${n(id)}`)
      const place = make('div', { class: 'keep' }, waiting())
      root.append(make('p', { class: 'lead' }, TEXT), place)

      const collection = (number: number | null): Node[] => {
        if (!has('collection')) return []
        const b = make('button', { type: 'button', class: 'act' }, number === null ? 'See the collection' : `See specimen ${n(number)}`)
        b.addEventListener('click', () => host.open('collection', number === null ? null : { number }))
        return [b]
      }
      const end = (text: string, ...more: Node[]): void => {
        const p = make('p', { class: 'state said', tabindex: '-1' }, text)
        place.replaceChildren(p, make('div', { class: 'bar' }, ...more, ...collection(null)))
        p.focus({ preventScroll: true })
      }

      /** Whether there is a log, and whether the body still lives, before a person writes anything. */
      const begin = async (w: WorldRef): Promise<void> => {
        place.replaceChildren(waiting())
        try {
          const [there, fate] = await Promise.all([
            log.records.get('GET /api/specimens', { query: { limit: 1 }, signal: gone.signal, keep_ms: 0 }),
            source.get('GET /api/fate/{world}/{id}', { words: { world: w.id, id }, query: { world_key: w.key }, signal: gone.signal, keep_ms: 0 }),
          ])
          if (there.state !== 'answered') place.replaceChildren(failed(there.state === 'refused' && there.refusal.text_key !== 'log_offline' ? there.refusal.text : AWAY, () => void begin(w)))
          else if (fate.state === 'answered' && fate.value.state === 'dead' && fate.value.death?.tick != null) {
            place.replaceChildren(make('p', { class: 'state said' }, fill(REFUSALS.died_before_keep.text, { tick: fate.value.death.tick })), make('div', { class: 'bar' }, ...collection(null)))
          } else if (w.key !== null) form(w)
          // Nothing may be stored about a world before its key is known, which comes in a moment.
          else place.replaceChildren(waiting())
        } catch {
          return
        }
      }

      const form = (w: WorldRef): void => {
        const name = wordField('A name, if you like', NAME_MAX, 1, null, () => void send())
        const seen = wordField('What you noticed', WORDS_MAX, 3, null, () => void send())
        const signed = wordField('Signed', NAME_MAX, 1, 'Empty means \u201cunsigned\u201d.', () => void send())
        const go = make('button', { type: 'button', class: 'act main' }, 'Keep it')
        const said = make('p', { class: 'state said', role: 'status' })
        go.addEventListener('click', () => void send())
        const send = async (): Promise<void> => {
          if (go.disabled) return
          go.disabled = true
          said.textContent = 'Waiting for the log'
          const got = await log.send('POST /api/specimens', {
            world: w.id, world_key: w.key as string, organism: id,
            name: tidy(name.input.value, NAME_MAX), text: tidy(seen.input.value, WORDS_MAX), signed: tidy(signed.input.value, NAME_MAX),
          })
          if (got.state === 'answered') own.add(got.value.world_key, id, 'kept')
          if (gone.signal.aborted) return
          if (got.state === 'answered') done(got.value)
          else refused(got, go, said)
        }
        place.replaceChildren(name.root, seen.root, signed.root, make('div', { class: 'bar' }, go), said)
        // The name is the first thing to write, but Enter keeps the body with every field empty too.
        if (!covered(root)) name.input.focus({ preventScroll: true })
      }

      /** The form and its words stay when asking again may help. */
      const refused = (got: Exclude<Got<Kept>, { state: 'answered' }>, go: HTMLButtonElement, said: HTMLElement): void => {
        const text = whyNot(got, REFUSALS.log_offline.text)
        const final = got.state === 'refused' && got.refusal.code !== 'offline' && got.refusal.text_key !== 'log_busy'
        if (!final) {
          said.textContent = text
          go.textContent = 'Retry'
          go.disabled = false
          go.focus({ preventScroll: true })
          return
        }
        const { values, text_key } = got.refusal
        const number = text_key === 'already_kept' && typeof values.number === 'number' ? values.number : null
        end(text, ...(number === null ? [] : collection(number)))
      }

      const done = (k: Kept): void => {
        begun = 'done'
        if (!k.genes_match) {
          end(REFUSALS.genes_do_not_match.text)
          return
        }
        const first = make('p', { class: 'lead', tabindex: '-1' }, `Specimen ${n(k.number)}. Genes checked against its birth record.`)
        const words = personWords(k.words)
        place.replaceChildren(first,
          make('p', { class: 'quiet' }, ...sentence('It was kept at tick {t}, as entry {seq} of the log.', { t: figure('tick', n(k.tick), k.tick), seq: n(k.seq) }),
            k.state === 'dormant' ? ' It was dormant, so there is no body to show.' : ''),
          ...(words ? [words] : []),
          make('div', { class: 'bar' }, ...collection(k.number),
            make('a', { class: 'act', href: `api/specimen/${k.number}`, download: `genesis-specimen-${k.number}.json` }, 'Download')))
        // The offer has been taken.
        root.querySelector('p.lead')?.remove()
        root.prepend(place)
        first.focus({ preventScroll: true })
      }

      const stopWorld = host.world.follow((w) => {
        if (!w || begun === `${w.id}/${w.key}` || begun === 'done') return
        if (!host.mayStore) {
          begun = 'done'
          place.replaceChildren(make('p', { class: 'state' }, NOT_HERE))
          return
        }
        begun = `${w.id}/${w.key}`
        void begin(w)
      })
      return () => {
        stopWorld()
        gone.abort()
      }
    },
  }
}
