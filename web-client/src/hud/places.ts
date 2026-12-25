/** The "Go to" list. It folds away among bodies, where it would cover them. */
import { button, find, make } from './dom'

export interface PlaceRow {
  title: string
  detail: string
  /** Missing: there is no such place now, and the row says so. */
  go: (() => void) | null
}

export interface PlaceGroup {
  heading: string | null
  rows: PlaceRow[]
}

export class PlaceList {
  private readonly box = find('places')
  private readonly list = find('place-list')
  private readonly fold = find('fold-places')
  private shown = ''

  constructor() {
    this.fold.addEventListener('click', () => this.folded = !this.folded)
  }

  get folded(): boolean {
    return this.fold.getAttribute('aria-expanded') !== 'true'
  }

  set folded(folded: boolean) {
    this.fold.setAttribute('aria-expanded', String(!folded))
    this.list.hidden = folded
  }

  /** Open it and go to its first row, for the key G. */
  enter(): void {
    this.folded = false
    this.list.querySelector('button')?.focus()
  }

  set(groups: PlaceGroup[]): void {
    const text = JSON.stringify(groups.map((g) => [g.heading, g.rows.map((r) => [r.title, r.detail, r.go !== null])]))
    if (text === this.shown) return
    this.shown = text
    this.box.hidden = groups.every((g) => g.rows.length === 0)
    // The rows are made again, so the focus is put back on the row it was on.
    const at = [...this.list.querySelectorAll('button')].indexOf(document.activeElement as HTMLButtonElement)
    this.list.replaceChildren(...groups.filter((g) => g.rows.length > 0).flatMap((g) => [
      ...(g.heading === null ? [] : [make('h2', {}, g.heading)]),
      make('ul', {}, ...g.rows.map((r) => {
        const b = button('', () => r.go?.(), r.go ? {} : { 'aria-disabled': 'true' })
        b.append(make('b', {}, r.title), make('span', {}, r.detail))
        return make('li', {}, b)
      })),
    ]))
    if (at >= 0) this.list.querySelectorAll('button')[at]?.focus()
  }
}
