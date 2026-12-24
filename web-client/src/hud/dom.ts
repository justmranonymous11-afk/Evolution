/** Small DOM helpers. */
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

/** A definition list whose rows are created once and then only change text. */
export class Readings {
  private readonly list: HTMLElement
  private readonly rows = new Map<string, HTMLElement>()

  constructor(list: HTMLElement) {
    this.list = list
  }

  /** `null` hides a row. */
  set(name: string, value: string | null): void {
    let cell = this.rows.get(name)
    if (!cell) {
      if (value === null) return
      cell = make('dd')
      this.rows.set(name, cell)
      this.list.append(make('div', {}, make('dt', {}, name), cell))
    }
    const row = cell.parentElement as HTMLElement
    if (row.hidden !== (value === null)) row.hidden = value === null
    if (value !== null && cell.textContent !== value) cell.textContent = value
  }
}

export const count = (n: number): string => Math.round(n).toLocaleString('en')
