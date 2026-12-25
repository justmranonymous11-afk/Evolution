/** Small DOM helpers. */
import type { FigureKey } from '../net/contract'
import { figureAttributes } from '../sheets/host'
import { sheets } from '../sheets/index'

export function find<T extends Element = HTMLElement>(id: string): T {
  const e = document.getElementById(id)
  if (!e) throw new Error(`missing element #${id}`)
  return e as unknown as T
}

export function make<K extends keyof HTMLElementTagNameMap>(
  tag: K, attributes: Record<string, string> = {}, ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag)
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v)
  e.append(...children)
  return e
}

export function button(text: string, run: () => void, attributes: Record<string, string> = {}): HTMLButtonElement {
  const b = make('button', { type: 'button', ...attributes }, text)
  b.addEventListener('click', run)
  return b
}

export const setText = (e: Element, text: string): void => {
  if (e.textContent !== text) e.textContent = text
}

/** A button that was made anew meanwhile: the same figure and name, or the same words in the same kind of place. */
export function alike(e: Element | null, within: ParentNode): HTMLElement | null {
  if (!(e instanceof HTMLElement) || e.tagName !== 'BUTTON') return null
  const { figure, label } = e.dataset
  const row = e.parentElement?.className
  return [...within.querySelectorAll<HTMLElement>('button')].find((o) => figure === undefined
    ? o.textContent === e.textContent && o.className === e.className && o.parentElement?.className === row
    : o.dataset.figure === figure && o.dataset.label === label) ?? null
}

/** What a number is, for the sheet that says how it was measured. */
export interface Measured {
  key: FigureKey
  tick: number | null
  /** The body it is about. */
  id?: number
}

/** A definition list whose rows are created once and then only change text. */
export class Readings {
  private readonly list: HTMLElement
  private readonly rows = new Map<string, HTMLElement>()

  constructor(list: HTMLElement) {
    this.list = list
  }

  /**
   * `null` hides a row. A measured number is a button that opens its method sheet, once there is such a
   * sheet. `under` is a sentence below the row.
   */
  set(name: string, value: string | null, measured: Measured | null = null, under: string | null = null): void {
    let cell = this.rows.get(name)
    if (!cell) {
      if (value === null) return
      const open = measured !== null && sheets.method !== undefined
      cell = open ? make('button', { type: 'button', class: 'figure' }) : make('span')
      this.rows.set(name, cell)
      this.list.append(make('div', {}, make('dt', {}, name), make('dd', {}, cell), make('dd', { class: 'under' })))
    }
    const row = cell.closest('div') as HTMLElement
    if (row.hidden !== (value === null)) row.hidden = value === null
    if (value === null) return
    if (cell.textContent !== value || (measured && cell.dataset.tick !== String(measured.tick))) {
      setText(cell, value)
      if (measured && cell instanceof HTMLButtonElement) {
        for (const [k, v] of Object.entries(figureAttributes(measured.key, name, value, measured.tick, measured))) cell.setAttribute(k, v)
      }
    }
    const note = row.lastElementChild as HTMLElement
    note.hidden = under === null
    setText(note, under ?? '')
  }
}

export const count = (n: number): string => Math.round(n).toLocaleString('en')
