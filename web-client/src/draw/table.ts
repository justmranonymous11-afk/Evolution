/** The same numbers as a drawing, as a table, and the switch between the two. */
import { make } from '../hud/dom'

export interface Table {
  /** What the table shows, in one sentence. */
  caption: string
  columns: string[]
  /** Null: not known, or it does not apply. */
  rows: (string | number | null)[][]
}

const cell = (v: string | number | null): string => v === null ? '\u2013' : typeof v === 'number' ? v.toLocaleString('en', { maximumFractionDigits: 6 }) : v

export function tableOf(t: Table): HTMLElement {
  const head = make('tr', {}, ...t.columns.map((c) => make('th', { scope: 'col' }, c)))
  const rows = t.rows.map((r) => make('tr', {}, ...r.map((v, i) =>
    i === 0 ? make('th', { scope: 'row' }, cell(v)) : make('td', typeof v === 'number' ? { class: 'number' } : {}, cell(v)))))
  const table = make('table', {}, make('caption', {}, t.caption), make('thead', {}, head), make('tbody', {}, ...rows))
  // Its own place to scroll, reached with the Tab key.
  return make('div', { class: 'table', role: 'region', 'aria-label': t.caption, tabindex: '0' }, table)
}

export interface WithTable {
  root: HTMLElement
  /** Call it when the numbers changed; the table is only built while it is shown. */
  changed(): void
  /** True while the table is shown in place of the drawing. */
  readonly on: boolean
}

/** A drawing with its "Table" switch. The switch sits in `bar` when one is given. */
export function withTable(drawing: HTMLElement, numbers: () => Table, bar?: HTMLElement, turned: (on: boolean) => void = () => {}): WithTable {
  const button = make('button', { type: 'button', class: 'act small', 'aria-pressed': 'false' }, 'Table')
  const place = make('div', { hidden: '' })
  let on = false
  const fill = (): void => place.replaceChildren(tableOf(numbers()))
  button.addEventListener('click', () => {
    on = !on
    button.setAttribute('aria-pressed', String(on))
    if (on) fill()
    else place.replaceChildren()
    place.hidden = !on
    drawing.hidden = on
    turned(on)
  })
  const root = make('div', { class: 'with-table' })
  if (bar) bar.append(button)
  else root.append(make('div', { class: 'bar' }, button))
  root.append(drawing, place)
  return { root, changed: () => { if (on) fill() }, get on() { return on } }
}
