/**
 * The frame of a sheet: heading, close button, width, focus and Escape. One sheet is open at a time.
 * The one exception is the method sheet, which lies on top of the sheet whose number it explains and
 * gives it back unchanged when it closes.
 */
import { make } from '../hud/dom'
import { type Host, type Reading, reading, type Settable, type Sheet, type SheetArguments, type SheetName, type Sheets, type Stop } from './host'

/** Sheets that explain a detail of the one below. */
const ON_TOP: SheetName[] = ['method']

interface Layer {
  name: SheetName
  sheet: Sheet
  root: HTMLElement
  body: HTMLElement
  heading: HTMLElement
  stop: Stop
  stopKeys: Stop
  /** What had the focus when it was opened. */
  opener: Element | null
}

let numbers = 0

export class SheetFrame {
  private readonly host: Host
  private readonly sheets: Sheets
  private readonly place: HTMLElement
  /** Gets the focus when nothing that opened the sheet is there any more. */
  private readonly home: HTMLElement | null
  private readonly layers: Layer[] = []
  private readonly name: Settable<SheetName | null> = reading<SheetName | null>(null)

  /** `place` is an empty element over the picture; it covers nothing while no sheet is open. */
  constructor(host: Host, sheets: Sheets, place: HTMLElement, home: HTMLElement | null = null) {
    this.host = host
    this.sheets = sheets
    this.place = place
    this.home = home
  }

  /** The sheet in front, or null. */
  get current(): Reading<SheetName | null> {
    return this.name
  }

  has(name: SheetName): boolean {
    return this.sheets[name] !== undefined
  }

  open<N extends SheetName>(name: N, argument: SheetArguments[N]): void {
    const sheet = this.sheets[name] as Sheet | undefined
    if (!sheet) return
    const front = this.layers.at(-1)
    if (front?.name === name) {
      // The same sheet about something else: the frame stays, and so does what opened it.
      front.stop()
      front.body.replaceChildren()
      front.stop = sheet.mount(front.body, this.host, argument)
      front.body.scrollTop = 0
      if (!front.root.contains(document.activeElement)) front.heading.focus({ preventScroll: true })
      return
    }
    const opener = document.activeElement
    const over = front !== undefined && ON_TOP.includes(name)
    // A sheet opened from a sheet takes its place, and closing it leads back to where the visit began.
    const first = over || front === undefined ? opener : this.layers[0].opener
    if (over) front.root.hidden = true
    else while (this.layers.length > 0) this.drop()
    this.raise(name, sheet, argument, first)
  }

  /** Closes the sheet in front. The focus goes back to what opened it. */
  close(): void {
    const closed = this.layers.at(-1)
    if (!closed) return
    this.drop()
    const below = this.layers.at(-1)
    if (below) below.root.hidden = false
    this.name.set(below?.name ?? null)
    const back = present(closed.opener) ?? alike(closed.opener, below?.body ?? document) ?? below?.heading ?? this.home
    back?.focus({ preventScroll: below === undefined })
  }

  private raise(name: SheetName, sheet: Sheet, argument: SheetArguments[SheetName], opener: Element | null): void {
    const id = `sheet-heading-${++numbers}`
    const heading = make('h2', { id, tabindex: '-1' }, sheet.title)
    const close = make('button', { type: 'button', class: 'sheet-close', 'aria-label': 'Close' }, '\u00d7')
    close.addEventListener('click', () => this.close())
    const body = make('div', { class: 'sheet-body' })
    const root = make('section', {
      class: `sheet sheet-${sheet.size}`, role: 'dialog', 'aria-labelledby': id, 'data-sheet': name,
    }, make('header', { class: 'sheet-head' }, heading, close), body)
    this.place.append(root)
    // Before the sheet's own keys, so those are asked first and Escape gets here only when unused.
    const stopKeys = this.host.keys((key, down) => {
      if (key !== 'Escape' || !down || this.layers.at(-1)?.root !== root) return false
      this.close()
      return true
    })
    const layer: Layer = { name, sheet, root, body, heading, stop: () => {}, stopKeys, opener }
    this.layers.push(layer)
    this.name.set(name)
    heading.focus({ preventScroll: true })
    // The sheet may move the focus on to its main button.
    layer.stop = sheet.mount(body, this.host, argument)
  }

  private drop(): void {
    const layer = this.layers.pop()
    if (!layer) return
    layer.stop()
    layer.stopKeys()
    layer.root.remove()
  }
}

const present = (e: Element | null): HTMLElement | null =>
  e instanceof HTMLElement && e !== document.body && e.isConnected && e.getClientRects().length > 0 ? e : null

/** A number that was written anew meanwhile: the button with the same figure and name. */
function alike(e: Element | null, within: ParentNode): HTMLElement | null {
  if (!(e instanceof HTMLElement) || e.dataset.figure === undefined) return null
  return [...within.querySelectorAll<HTMLElement>('[data-figure]')]
    .find((o) => o.dataset.figure === e.dataset.figure && o.dataset.label === e.dataset.label) ?? null
}
