/**
 * The frame of a sheet: heading, close button, width, focus. One is open at a time. Only the sheet
 * that explains a number lies on top of the one the number is in, and gives it back when it closes.
 */
import type { Sheet, SheetFrameHost, Stop } from '../sheets/host'
import { button, find, make, setText } from './dom'

export interface Pane {
  /** The same name again gives the open sheet its new argument. */
  name: string
  title: string
  size: Sheet['size']
  /** Which place at the top right is marked while it is open. */
  place: string | null
  /** Lies on top of the open sheet. */
  over?: boolean
  mount(root: HTMLElement, frame: SheetFrameHost): Stop
}

interface Layer {
  pane: Pane
  box: HTMLElement
  heading: HTMLElement
  root: HTMLElement
  unmount: Stop
  opener: Element | null
}

let made = 0

export class SheetFrame {
  private readonly home = find('sheets')
  private readonly layers: Layer[] = []
  private readonly changed: (front: Pane | null) => void
  /** Gets the focus when nothing that opened the sheet is there any more. */
  private readonly fallback: HTMLElement

  constructor(fallback: HTMLElement, changed: (front: Pane | null) => void) {
    this.fallback = fallback
    this.changed = changed
  }

  get front(): Pane | null {
    return this.layers.at(-1)?.pane ?? null
  }

  show(pane: Pane): void {
    const front = this.layers.at(-1)
    if (front?.pane.name === pane.name) {
      front.unmount()
      front.root.replaceChildren()
      front.pane = pane
      setText(front.heading, pane.title)
      front.unmount = this.fill(front)
      front.root.scrollTop = 0
      if (!front.box.contains(document.activeElement)) front.heading.focus({ preventScroll: true })
      return
    }
    const from = document.activeElement
    const over = front !== undefined && pane.over === true
    // Closing a sheet that was opened from a sheet leads back to where the visit began.
    const opener = over || front === undefined ? from : this.layers[0].opener
    if (over) front.box.hidden = true
    else this.drop()
    const id = `sheet-heading-${++made}`
    const heading = make('h2', { id, tabindex: '-1' }, pane.title)
    const root = make('div', { class: 'sheet-body' })
    const box = make('section', { class: `sheet sheet-${pane.size}`, role: 'dialog', 'aria-labelledby': id, 'data-sheet': pane.name },
      make('header', { class: 'sheet-head' }, heading, button('Close', () => this.close(), { class: 'plain' })), root)
    this.home.append(box)
    const layer: Layer = { pane, box, heading, root, opener, unmount: () => {} }
    this.layers.push(layer)
    this.changed(pane)
    heading.focus({ preventScroll: true })
    // The sheet may move the focus on to where its work begins.
    layer.unmount = this.fill(layer)
  }

  private fill(layer: Layer): Stop {
    const { layers } = this
    return layer.pane.mount(layer.root, {
      retitle: (title) => setText(layer.heading, title),
      get covered() { return layers.at(-1) !== layer },
    })
  }

  /** Close the sheet in front. The focus goes back to what opened it. */
  close(): void {
    const layer = this.layers.at(-1)
    if (!layer) return
    this.pop()
    const below = this.layers.at(-1)
    if (below) below.box.hidden = false
    this.changed(below?.pane ?? null)
    const back = present(layer.opener) ?? alike(layer.opener, below?.root ?? document) ?? below?.heading ?? this.fallback
    back.focus({ preventScroll: below === undefined })
    // Whatever cannot take the focus now must not drop it.
    if (document.activeElement !== back) (below?.heading ?? this.fallback).focus({ preventScroll: true })
  }

  closeAll(): void {
    while (this.layers.length > 1) this.pop()
    this.close()
  }

  private drop(): void {
    while (this.layers.length > 0) this.pop()
  }

  private pop(): void {
    const layer = this.layers.pop()
    layer?.unmount()
    layer?.box.remove()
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
