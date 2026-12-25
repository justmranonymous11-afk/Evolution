/** The log (plan, section 7.2): what changed since the last visit, then every entry, newest first. */
import { make } from '../hud/dom'
import { type Entry, LOG_KINDS, type LogKind, NAME_MAX, WORDS_MAX } from '../net/contract'
import { type Marks, marks, type People, people, tidy, type Visits, visits } from '../net/people'
import type { Host, Sheet, SheetArguments, SheetName, Stop } from './host'
import {
  checkWords, dayWords, EMPTY, entryWords, HEAD, joinedDays, KIND_WORDS, type LogPage, rowsOf, WAITS, waitsUnseen,
} from './log_model'
import { personWords, WAITING, wordField } from './person'
import { showSince } from './since'
import { empty, maybeStored, UNSURE, unread, waiting, whyNotStored, whyUnread } from './states'
import { clockOf, counted, dateOf, n, sentence } from './words'

const PAGE = 50
const NO_NOTES = 'Notes can be written on the main world, by a person.'
const ABOUT_KEY = 'The log knows this browser only by a random key that it keeps here. No name, account or address is stored.'
const SURE = 'This deletes everything you wrote with this browser: names, notes and signatures. The entries stay, without words. It cannot be undone.'

export function logSheet(has: (sheet: SheetName) => boolean, log: People = people, own: Marks = marks, seen: Visits = visits): Sheet<'log'> {
  return {
    title: 'The log',
    size: 46,
    place: 'log',
    mount(root, host, argument): Stop {
      const view = new LogView(root, host, argument, has, log, own, seen)
      return () => view.stop()
    },
  }
}

const button = (text: string, run: () => void, kind = 'act'): HTMLButtonElement => {
  const b = make('button', { type: 'button', class: kind }, text)
  b.addEventListener('click', run)
  return b
}

class LogView {
  private readonly host: Host
  private readonly has: (sheet: SheetName) => boolean
  private readonly log: People
  private readonly gone = new AbortController()
  private readonly stopWorld: Stop

  private readonly since = make('section', { class: 'since' })
  private readonly head = make('p', { class: 'quiet log-head' })
  private readonly tools = make('div', { class: 'bar' })
  private readonly said = make('p', { class: 'state said', role: 'status' })
  private readonly desk = make('div', { class: 'log-desk' })
  private readonly kinds = make('div', { class: 'log-kinds', role: 'group', 'aria-label': 'Which entries' })
  private readonly list = make('div', { class: 'log-list' })
  private readonly foot = make('div', { class: 'log-foot' })
  private readonly yours = make('section', { class: 'log-yours', hidden: '' })

  private kind: LogKind | null = null
  private pages: LogPage[] = []
  /** The list starts just below this entry; null: at the newest. */
  private from: number | null = null
  private wanted: number | null = null
  private way = 0

  constructor(root: HTMLElement, host: Host, argument: SheetArguments['log'], has: (sheet: SheetName) => boolean, log: People, own: Marks, seen: Visits) {
    this.host = host
    this.has = has
    this.log = log
    if (argument) {
      this.from = argument.seq + 1
      this.wanted = argument.seq
    }
    root.append(this.since, make('section', { class: 'log-entries' },
      make('h3', { class: 'log-heading' }, 'Entries'), this.head, this.tools, this.said, this.desk, this.kinds, this.list, this.foot), this.yours)
    let asked: string | null = null
    this.stopWorld = host.world.follow((world) => {
      if (!world?.key || asked === world.key) return
      asked = world.key
      showSince(this.since, world, seen.before, own, log.records, this.gone.signal).catch(() => {})
    })
    this.toolbar()
    void this.load(null)
  }

  stop(): void {
    this.stopWorld()
    this.gone.abort()
  }

  // --- above the entries -------------------------------------------------------------------------

  private toolbar(): void {
    const { host } = this
    if (this.has('collection')) this.tools.append(button('The collection', () => host.open('collection', null)))
    this.tools.append(button('Write a note', () => this.write(null)), button('Check the log', () => void this.check()))
    this.tools.hidden = true
    const kind = (k: LogKind | null, text: string): HTMLButtonElement => {
      const b = button(text, () => {
        this.kind = k
        for (const o of this.kinds.children) o.setAttribute('aria-pressed', String(o === b))
        void this.load(null)
      }, 'act small')
      b.setAttribute('aria-pressed', String(k === null))
      return b
    }
    this.kinds.append(kind(null, 'All'), ...LOG_KINDS.map((k) => kind(k, KIND_WORDS[k][1])))
    this.kinds.hidden = true
  }

  /** The server computes the whole chain again. */
  private async check(): Promise<void> {
    this.said.textContent = 'The whole chain is computed again'
    const got = await this.log.records.get('GET /api/log/check', { signal: this.gone.signal, keep_ms: 0 }).catch(() => null)
    if (!got) return
    if (got.state !== 'answered') {
      this.said.textContent = whyUnread(got)
      return
    }
    const c = got.value
    this.said.classList.toggle('fault', !c.holds)
    this.said.replaceChildren(checkWords(c), make('span', { class: 'quiet' }, ` Checked on ${dateOf(c.checked_utc)}, ${clockOf(c.checked_utc)} UTC. Newest hash `, make('code', { title: c.newest_hash }, c.newest_hash.slice(0, 16)), '.'))
  }

  private write(about: number | null): void {
    const { host } = this
    const world = host.world.value
    if (!host.mayStore || !world?.key) {
      this.said.textContent = NO_NOTES
      return
    }
    const key = world.key
    // What a person writes is about the moment in which they began, and the form promises this tick.
    const tick = host.tick.value
    const cell = about === null ? host.near.value?.cell ?? null : null
    const organism = about === null ? host.selected.value?.id ?? null : null
    const where = about !== null ? `About entry ${n(about)}.`
      : `It is stored with tick ${n(tick)}${organism === null ? '' : `, organism ${n(organism)}`}${cell === null ? '' : `, place ${n(cell)}`}.`
    const words = wordField('Your note', WORDS_MAX, 3, null, () => void send())
    const signed = wordField('Signed', NAME_MAX, 1, 'Empty means \u201cunsigned\u201d.', () => void send())
    const said = make('p', { class: 'state said', role: 'status' })
    const go = button('Put it in the log', () => void send(), 'act main')
    const close = (): void => {
      this.desk.replaceChildren()
      ;[...this.tools.children].find((b): b is HTMLElement => b.textContent === 'Write a note')?.focus({ preventScroll: true })
    }
    const stored = (seq: number): void => {
      close()
      this.said.classList.remove('fault')
      this.said.textContent = `Entry ${n(seq)}. ${WAITING}`
      this.wanted = null
      this.from = null
      void this.load(null)
    }
    /** The last answer was lost: the log is asked before anything is sent again. */
    let unsure = false
    const send = async (): Promise<void> => {
      const text = tidy(words.input.value, WORDS_MAX)
      if (go.disabled) return
      if (text === '') {
        said.textContent = 'There is nothing in the note yet.'
        words.input.focus()
        return
      }
      go.disabled = true
      said.textContent = 'Waiting for the log'
      const entry = unsure ? await this.log.stored((e) => e.kind === 'note' && e.world_key === key && e.tick === tick && e.cell === cell
        && e.organism === organism && e.data.about_seq === about && e.words.text === text) : null
      if (entry) {
        if (!this.gone.signal.aborted) stored(entry.seq)
        return
      }
      const got = entry === undefined ? { state: 'offline' } as const
        : await this.log.send('POST /api/notes', { world: world.id, world_key: key, tick, cell, organism, about_seq: about, text, signed: tidy(signed.input.value, NAME_MAX) })
      if (this.gone.signal.aborted) return
      if (got.state !== 'answered') {
        // The words stay in the field.
        unsure = maybeStored(got)
        said.textContent = unsure ? UNSURE : whyNotStored(got)
        go.textContent = 'Retry'
        go.disabled = false
        go.focus({ preventScroll: true })
        return
      }
      stored(got.value.seq)
    }
    this.desk.replaceChildren(make('div', { class: 'note-form' }, words.root, signed.root, make('p', { class: 'quiet' }, where),
      make('div', { class: 'bar' }, go, button('Leave it', close)), said))
    words.input.focus()
  }

  // --- the entries --------------------------------------------------------------------------------

  private async load(before: number | null): Promise<void> {
    const way = ++this.way
    if (before === null) this.pages = []
    this.foot.replaceChildren(waiting())
    if (before === null) this.list.replaceChildren()
    const got = await this.log.records.get('GET /api/log', { query: { before: before ?? this.from, limit: PAGE, kind: this.kind }, signal: this.gone.signal, keep_ms: 0 }).catch(() => null)
    if (!got || way !== this.way) return
    if (got.state !== 'answered') {
      this.foot.replaceChildren(unread(got, () => void this.load(before)))
      return
    }
    const page = got.value
    this.pages.push(page)
    const none = page.total === 0
    this.tools.hidden = false
    this.kinds.hidden = none
    this.head.replaceChildren(...(none ? [] : sentence(HEAD, { total: n(page.total), date: dateOf(page.log_began_utc) })))
    this.rows(before)
    this.foot.replaceChildren(...(none ? [empty(EMPTY)] : this.list.childElementCount === 0 ? [empty('No entry of this kind.')] : []),
      ...(page.next_before === null ? [] : [button('Show older entries', () => void this.older(page.next_before as number))]),
      ...(this.from === null ? [] : [button('Go to the newest', () => {
        this.from = null
        void this.load(null)
      })]))
    if (!none && this.yours.hidden) this.mine()
  }

  private async older(before: number): Promise<void> {
    const at = this.list.querySelectorAll('.log-row').length
    await this.load(before)
    this.list.querySelectorAll<HTMLElement>('.log-row')[at]?.querySelector('button')?.focus()
  }

  private rows(before: number | null): void {
    const entries = this.pages.flatMap((p) => p.entries)
    const days = this.kind === null || this.kind === 'look' ? joinedDays(this.pages) : []
    // Looks are grouped for each day, also when they are asked for alone.
    const rows = rowsOf(this.kind === 'look' ? [] : entries, days)
    const open = new Set([...this.list.querySelectorAll<HTMLElement>('[aria-expanded="true"]')].map((b) => b.dataset.seq))
    this.list.replaceChildren()
    let day = ''
    let group: HTMLElement | null = null
    for (const row of rows) {
      const on = 'day' in row ? row.day.day_utc : row.entry.utc.slice(0, 10)
      if (on !== day || !group) {
        day = on
        group = make('ol', { class: 'log-day', 'aria-label': dateOf(on) })
        this.list.append(make('h4', {}, dateOf(on)), group)
      }
      group.append('day' in row
        ? make('li', { class: 'log-row' }, make('span', { class: 'log-seq' }), make('span', { class: 'log-when quiet' }, 'all day'), make('span', { class: 'log-tick' }), make('span', { class: 'log-kind' }, 'look'), make('span', { class: 'log-text' }, dayWords(row.day)))
        : this.row(row.entry, open.has(String(row.entry.seq))))
    }
    if (before !== null || this.wanted === null) return
    const here = this.list.querySelector<HTMLElement>(`[data-seq="${this.wanted}"]`)
    this.wanted = null
    here?.closest('.log-row')?.classList.add('here')
    here?.click()
    here?.focus({ preventScroll: true })
    here?.scrollIntoView({ block: 'center' })
  }

  private row(e: Entry, open: boolean): HTMLElement {
    const words = personWords(e.words)
    const text = make('div', { class: 'log-text' }, make('p', {}, entryWords(e), ...(e.mine ? [make('span', { class: 'log-mine' }, 'yours')] : [])),
      ...(words ? [words] : waitsUnseen(e) ? [make('p', { class: 'quiet' }, WAITS)] : []))
    const seq = button(n(e.seq), () => turn(seq.getAttribute('aria-expanded') !== 'true'), 'log-seq')
    seq.dataset.seq = String(e.seq)
    seq.setAttribute('aria-label', `Entry ${n(e.seq)}, details`)
    let more: HTMLElement | null = null
    const turn = (on: boolean): void => {
      seq.setAttribute('aria-expanded', String(on))
      more?.remove()
      more = on ? this.details(e) : null
      if (more) text.append(more)
    }
    turn(open)
    return make('li', { class: 'log-row', 'data-kind': e.kind }, seq,
      make('time', { class: 'log-when', datetime: e.utc }, clockOf(e.utc)),
      make('span', { class: 'log-tick quiet' }, e.tick === null ? '' : `tick ${n(e.tick)}`),
      make('span', { class: 'log-kind' }, KIND_WORDS[e.kind][0]), text)
  }

  /** Where it was, what it is about, and its link in the chain. */
  private details(e: Entry): HTMLElement {
    const { host } = this
    const world = host.world.value
    const here = e.world_key !== null && e.world_key === world?.key
    const elsewhere = e.world_key === null || here || !world?.key ? null
      : world.kind === 'prepared' ? 'It is not about this prepared world.' : 'It is about an earlier world.'
    const acts: HTMLElement[] = []
    const { cell, organism } = e
    if (here && cell !== null) acts.push(button('Go to this place', () => void host.go({ to: 'place', cell }), 'act small'))
    if (here && organism !== null && this.has('line')) acts.push(button('Follow its line back', () => host.open('line', { id: organism }), 'act small'))
    if (e.kind === 'specimen' && this.has('collection')) acts.push(button('See the specimen', () => host.open('collection', { number: e.data.number }), 'act small'))
    if (e.kind === 'test' && this.has('question')) acts.push(button('See it on the chart', () => host.open('question', { test: e.data.test }), 'act small'))
    if (host.mayStore && host.world.value?.key) acts.push(button('Write about this entry', () => this.write(e.seq), 'act small'))
    const facts = [
      elsewhere,
      organism === null ? null : `Organism ${n(organism)}.`,
      cell === null ? null : `Place ${n(cell)} of 2,562.`,
    ].filter((t) => t !== null)
    return make('div', { class: 'log-more' },
      ...(facts.length === 0 ? [] : [make('p', { class: 'quiet' }, facts.join(' '))]),
      make('p', { class: 'quiet' }, `${dateOf(e.utc)}, ${clockOf(e.utc)} UTC. Hash `, make('code', { title: e.hash }, e.hash.slice(0, 16)), ', made from the hash before it, ', make('code', { title: e.prev }, e.prev.slice(0, 16)), '.'),
      ...(acts.length === 0 ? [] : [make('div', { class: 'bar' }, ...acts)]))
  }

  // --- one's own words ------------------------------------------------------------------------------

  private mine(): void {
    const said = make('p', { class: 'state said', role: 'status' })
    const ask = make('div', { class: 'bar' })
    const plain = (): void => ask.replaceChildren(button('Download what this browser wrote', () => void load()), button('Delete my words', () => sure()))
    const load = async (): Promise<void> => {
      said.textContent = 'Waiting for the log'
      const got = await this.log.records.get('GET /api/mine', { signal: this.gone.signal, keep_ms: 0 }).catch(() => null)
      if (!got) return
      if (got.state !== 'answered') {
        said.textContent = whyUnread(got)
        return
      }
      if (got.value.entries.length === 0) {
        said.textContent = 'This browser has written nothing yet.'
        return
      }
      const url = URL.createObjectURL(new Blob([JSON.stringify(got.value, null, 1)], { type: 'application/json' }))
      const a = make('a', { href: url, download: `genesis-log-${got.value.exported_utc.slice(0, 10)}.json` })
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 10_000)
      said.textContent = `${counted(got.value.entries.length, 'entry', 'entries')} written to the file.`
    }
    const sure = (): void => {
      said.textContent = SURE
      const no = button('Keep them', () => {
        said.textContent = ''
        plain()
        ;(ask.lastElementChild as HTMLElement).focus()
      })
      ask.replaceChildren(button('Delete them now', () => void remove()), no)
      no.focus()
    }
    const remove = async (): Promise<void> => {
      for (const b of ask.querySelectorAll('button')) b.disabled = true
      said.textContent = 'Waiting for the log'
      const got = await this.log.send('POST /api/mine/delete_words', null)
      if (this.gone.signal.aborted) return
      plain()
      ;(ask.lastElementChild as HTMLElement).focus()
      if (got.state !== 'answered') {
        said.textContent = whyUnread(got)
        return
      }
      said.textContent = got.value.deleted === 0 ? 'There were no words of yours in the log.' : `The words of ${counted(got.value.deleted, 'entry', 'entries')} are deleted. The entries stay, and the chain still holds.`
      await this.load(null)
    }
    plain()
    this.yours.hidden = false
    this.yours.replaceChildren(make('h3', { class: 'log-heading' }, 'What you wrote'), make('p', { class: 'quiet' }, ABOUT_KEY), said, ask)
  }
}
