/** The places at the top right and the three acts. What has no sheet has no button. */
import type { SheetName, Sheets } from '../sheets/host'
import { button, find, make, setText } from './dom'

export interface ActsHost {
  open(name: SheetName): void
  world(): void
  help(): void
}

const ROOMS: { name: SheetName; label: string; key: string }[] = [
  { name: 'time', label: 'Time', key: 'T' },
  { name: 'question', label: 'Question', key: 'Q' },
  { name: 'log', label: 'Log', key: 'N' },
]

/** An act stands for the first of its sheets that exists. */
const ACTS = [
  { id: 'act-look', label: 'Look', key: 'W', sheets: ['watch'] },
  { id: 'act-keep', label: 'Keep', key: 'K', sheets: ['keep', 'collection'] },
  { id: 'act-ask', label: 'Ask', key: 'A', sheets: ['expect', 'what_if'] },
] as const satisfies { id: string; label: string; key: string; sheets: SheetName[] }[]
type ActId = typeof ACTS[number]['id']

interface Act {
  label: string
  root: HTMLButtonElement
  does: HTMLElement
}

export class Acts {
  private readonly rooms = new Map<string, HTMLButtonElement>()
  private readonly acts = new Map<ActId, Act>()
  private why: string | null = null

  constructor(sheets: Sheets, host: ActsHost) {
    const nav = find('rooms')
    const room = (name: string, label: string, run: () => void, key: string | null): void => {
      const b = button(label, run, { 'data-room': name, ...(key ? { 'aria-keyshortcuts': key } : {}) })
      this.rooms.set(name, b)
      nav.append(b)
    }
    room('world', 'World', host.world, null)
    for (const r of ROOMS) if (sheets[r.name]) room(r.name, r.label, () => host.open(r.name), r.key)
    const help = button('?', host.help, { 'data-room': 'help', 'aria-label': 'Keys and picture', 'aria-keyshortcuts': '?' })
    this.rooms.set('help', help)
    nav.append(help)
    const bar = find('acts')
    for (const a of ACTS) {
      const name = a.sheets.find((n) => sheets[n])
      if (!name) continue
      const root = button(a.label, () => { if (this.why === null) host.open(name) }, { id: a.id, 'aria-keyshortcuts': a.key })
      const does = make('span', { class: 'does' }, sheets[name]?.title ?? '')
      root.append(' ', does)
      this.acts.set(a.id, { label: a.label, root, does })
      bar.append(root)
    }
    bar.hidden = this.acts.size === 0
    this.mark('world')
  }

  /** Which place is marked as the one the person is in. */
  mark(place: string): void {
    for (const [name, b] of this.rooms) {
      if (name === place) b.setAttribute('aria-current', 'page')
      else b.removeAttribute('aria-current')
    }
  }

  /** What an act would do now, under its word. */
  says(id: ActId, does: string): void {
    const act = this.acts.get(id)
    if (act) setText(act.does, does)
  }

  /** Off with a reason, which stands beside the buttons and is part of their names; null switches them on. */
  off(why: string | null): void {
    if (why === this.why) return
    this.why = why
    for (const { label, root: b } of this.acts.values()) {
      // They stay reachable, so that a person who cannot see them learns why they are off.
      b.setAttribute('aria-disabled', String(why !== null))
      if (why === null) {
        b.removeAttribute('title')
        b.removeAttribute('aria-label')
      } else {
        b.title = why
        b.setAttribute('aria-label', `${label}. ${why}`)
      }
    }
    const bar = find('acts')
    bar.dataset.why = why ?? ''
  }
}
