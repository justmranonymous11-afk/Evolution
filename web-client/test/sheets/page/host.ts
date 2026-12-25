/** A small host for the test page: the picture is a flat canvas that shows stored bodies. */
import { type Portrait, portrait } from '../../../src/draw/portrait'
import { SheetFrame } from '../../../src/sheets/frame'
import {
  figureOf, type Host, reading, type Sheets, type StoredBody, type WorldRef,
} from '../../../src/sheets/host'

const find = (selector: string): HTMLElement => document.querySelector<HTMLElement>(selector) as HTMLElement

export interface FakeOptions {
  world: WorldRef | null
  tick: number
  /** Whether the planet is drawn, and so whether the camera can hold a body. */
  drawn: boolean
  still: boolean
}

/** The width of the flat picture in millimetres, always the same, as the camera does not move. */
const PICTURE_MM = 150

export function fakeHost(o: FakeOptions, sheets: Sheets): { host: Host; frame: SheetFrame; cuts: { tick: number; at: number }[] } {
  const listeners: ((key: string, down: boolean) => boolean)[] = []
  const cuts: { tick: number; at: number }[] = []
  const picture = find('#picture')
  const caption = find('#picture figcaption')
  const canvas = find('#picture canvas')
  let hung: Portrait | null = null
  const hang = (frame: StoredBody | null): void => {
    cuts.push({ tick: frame?.tick ?? -1, at: performance.now() })
    picture.classList.toggle('stored', frame !== null)
    caption.textContent = frame ? frame.label : 'Live (test picture: nothing is drawn here)'
    hung?.drop()
    hung = null
    if (!frame?.body) return
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize)
    hung = portrait(`${frame.tick}/${frame.id}/picture`, frame.body, frame.pigment_nm, 0.675 * innerWidth / rem / 3, innerHeight / rem / 3, 'Stored body')
    // Drawn at a third and stretched: this picture only stands for the real one.
    hung.root.style.cssText = 'position:absolute;inset:0;width:67.5%;height:100%'
    hung.scale(PICTURE_MM)
    canvas.before(hung.root)
  }
  const nothing = (): void => {}
  const host: Host = {
    world: reading(o.world),
    scale: reading(null),
    tick: reading(o.tick),
    speed: reading<number | null>(13),
    link: reading({ live: true, text: 'Live, 13 ticks/s', behind_ticks: 0, paused: false }),
    selected: reading(null),
    near: reading(null),
    places: reading(null),
    reducedMotion: reading(o.still),
    mayStore: false,
    picture: {
      tick: reading(o.tick),
      drawn: o.drawn,
      follow: () => nothing,
      lock: () => {
        if (!o.drawn) return null
        picture.hidden = false
        hang(null)
        return { cut: hang, live: () => hang(null), release: () => { picture.hidden = true } }
      },
      showGlobe: () => nothing,
      compare: () => null,
      held: reading(null),
      play: () => null,
      hideReadings: () => nothing,
    },
    go: async () => 'arrived',
    select: nothing,
    open: (name, argument) => frame.open(name, argument),
    close: () => frame.close(),
    say: (text) => { find('#said').textContent = text },
    signals: () => nothing,
    keys(run) {
      const own = (key: string, down: boolean): boolean => run(key, down)
      listeners.push(own)
      return () => { listeners.splice(listeners.indexOf(own), 1) }
    },
  }
  const frame = new SheetFrame(host, sheets, find('#sheets'), find('#openers button'))
  const key = (e: KeyboardEvent): void => {
    if (e.target instanceof HTMLElement && e.target.matches('input, textarea')) return
    for (const run of [...listeners].reverse()) if (run(e.key, e.type === 'keydown')) { e.preventDefault(); return }
  }
  addEventListener('keydown', key)
  addEventListener('keyup', key)
  addEventListener('click', (e) => {
    const number = e.target instanceof Element ? e.target.closest<HTMLElement>('[data-figure]') : null
    const argument = number && figureOf(number.dataset)
    if (argument) host.open('method', argument)
  })
  return { host, frame, cuts }
}
