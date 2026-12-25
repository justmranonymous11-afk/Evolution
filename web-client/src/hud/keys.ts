/** One place for keys: the newest listener first, wherever the focus is, except while a person types. */
import type { Stop } from '../sheets/host'

type Listener = (key: string, down: boolean) => boolean

const TYPED = new Set(['text', 'search', 'email', 'number', 'password', 'tel', 'url', 'date', 'time'])

export const isTyping = (e: EventTarget | null): boolean =>
  e instanceof HTMLTextAreaElement || e instanceof HTMLSelectElement
  || (e instanceof HTMLInputElement && TYPED.has(e.type)) || (e instanceof HTMLElement && e.isContentEditable)

const STORED = 'genesis.letters'

export class Keys {
  private readonly listeners: Listener[] = []
  /** The letters of the frame itself, asked last. */
  private readonly letters = new Map<string, () => void>()
  private readonly escape: () => void
  /** Any key, before it does anything. */
  onKey: () => void = () => {}

  constructor(escape: () => void) {
    this.escape = escape
    const listen = (e: KeyboardEvent, down: boolean): void => {
      if (down) this.onKey()
      if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return
      const typing = isTyping(e.target)
      if (typing && e.key !== 'Escape') return
      // The first Escape leaves the field and keeps the words; the next one closes the sheet.
      if (typing && down) this.leave(e.target as HTMLElement)
      const used = this.listeners.toReversed().some((run) => run(e.key, down)) || (down && !typing && this.own(e))
      if (!used) return
      e.preventDefault()
      e.stopPropagation()
    }
    window.addEventListener('keydown', (e) => listen(e, true), true)
    window.addEventListener('keyup', (e) => listen(e, false), true)
  }

  add(run: Listener): Stop {
    this.listeners.push(run)
    return () => {
      const i = this.listeners.indexOf(run)
      if (i >= 0) this.listeners.splice(i, 1)
    }
  }

  letter(key: string, run: () => void): void {
    this.letters.set(key, run)
  }

  /** Single letters can be switched off, for people whose tools type them. */
  get lettersOn(): boolean {
    return localStorage.getItem(STORED) !== 'off'
  }

  set lettersOn(on: boolean) {
    if (on) localStorage.removeItem(STORED)
    else localStorage.setItem(STORED, 'off')
  }

  private leave(field: HTMLElement): void {
    field.blur()
    field.closest('.sheet')?.querySelector<HTMLElement>('h2')?.focus({ preventScroll: true })
  }

  private own(e: KeyboardEvent): boolean {
    if (e.key === 'Escape') {
      this.escape()
      return true
    }
    if (e.repeat || !this.lettersOn) return false
    const run = this.letters.get(e.key.toLowerCase())
    run?.()
    return run !== undefined
  }
}
