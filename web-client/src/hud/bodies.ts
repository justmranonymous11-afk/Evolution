/** The bodies in view as real buttons, nearest first, so that a keyboard and a screen reader reach them. */
import { button, count, find } from './dom'
import { formatLength } from '../camera/scale'

export interface InView {
  id: number
  parts: number
  /** Eye to body, metres. */
  away: number
  /** CSS pixels. */
  x: number
  y: number
  radius: number
}

const MOST = 24
/** Touch targets are never smaller than this, CSS pixels. */
const LEAST_PX = 24

export class BodyButtons {
  private readonly root = find('bodies')
  private readonly buttons = new Map<number, HTMLButtonElement>()
  private readonly choose: (id: number) => void
  /** Those that have a button now, nearest first. */
  inView: InView[] = []

  constructor(choose: (id: number) => void) {
    this.choose = choose
  }

  get focused(): number | null {
    const e = document.activeElement
    return e instanceof HTMLElement && this.root.contains(e) ? Number(e.dataset.id) : null
  }

  /** The order stays as it is while one of them has the focus, so that Tab goes on where it was. */
  update(inView: InView[]): void {
    const near = inView.sort((a, b) => a.away - b.away).slice(0, MOST)
    this.inView = near
    const held = this.focused
    const wanted = new Set(near.map((b) => b.id))
    for (const [id, b] of this.buttons) {
      if (wanted.has(id) || id === held) continue
      b.remove()
      this.buttons.delete(id)
    }
    for (const body of near) {
      let b = this.buttons.get(body.id)
      if (!b) {
        b = button('', () => this.choose(body.id), { 'data-id': String(body.id) })
        this.buttons.set(body.id, b)
        this.root.append(b)
      }
      b.setAttribute('aria-label', `Organism ${count(body.id)}, ${body.parts} ${body.parts === 1 ? 'part' : 'parts'}, ${formatLength(body.away)} away`)
      const size = Math.max(2 * body.radius, LEAST_PX)
      b.style.width = b.style.height = `${size.toFixed(0)}px`
      b.style.transform = `translate(${(body.x - size / 2).toFixed(1)}px, ${(body.y - size / 2).toFixed(1)}px)`
    }
    if (held === null) this.root.append(...near.map((b) => this.buttons.get(b.id) as HTMLButtonElement))
  }
}
