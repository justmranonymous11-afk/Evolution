/** A small host for the test page: the picture is a flat canvas that shows stored bodies. */
import { type Portrait, portrait } from '../../../src/draw/portrait'
import { SheetFrame } from '../../../src/hud/sheet'
import {
  type Arrival, figureOf, type Host, type Link, type Nearby, type PlaceNow, reading, type Selected, type Sheets, type StoredBody, type WorldRef,
} from '../../../src/sheets/host'

const find = (selector: string): HTMLElement => document.querySelector<HTMLElement>(selector) as HTMLElement

export interface FakeOptions {
  world: WorldRef | null
  tick: number
  /** Whether the planet is drawn, and so whether the camera can hold a body. */
  drawn: boolean
  still: boolean
  /** Ticks a second; 0: paused. */
  speed: number
  arrives: Arrival[]
  places?: PlaceNow[]
}

/** The width of the flat picture in millimetres, always the same, as the camera does not move. */
const PICTURE_MM = 150

export interface Fake {
  host: Host
  frame: SheetFrame
  cuts: { tick: number; at: number }[]
  /** Everything the sheets asked of the picture. */
  did: string[]
  world: ReturnType<typeof reading<WorldRef | null>>
  near: ReturnType<typeof reading<Nearby | null>>
  selected: ReturnType<typeof reading<Selected | null>>
}

export function fakeHost(o: FakeOptions, sheets: Sheets): Fake {
  const did: string[] = []
  const world = reading(o.world)
  const near = reading<Nearby | null>(null)
  const selected = reading<Selected | null>(null)
  const tick = reading(o.tick)
  const paused = o.speed === 0
  const link = reading<Link>({ live: !paused, late: false, text: paused ? `The world is paused at tick ${o.tick.toLocaleString('en')}` : `Live, ${o.speed} ticks/s`, behind_ticks: 0, paused })
  // The world goes on by itself, eight times a second as the picture shows it.
  let exact = o.tick
  if (!paused) setInterval(() => { tick.set(Math.floor(exact += o.speed / 8)) }, 125)
  const ways = [...o.arrives]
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
    world,
    scale: reading(null),
    tick,
    speed: reading<number | null>(o.speed),
    link,
    selected,
    near,
    places: reading(o.places ?? null),
    reducedMotion: reading(o.still),
    mayStore: true,
    picture: {
      tick,
      drawn: o.drawn,
      follow: (id) => {
        did.push(`follow ${id}`)
        return () => { did.push('let go') }
      },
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
      hideReadings: () => {
        did.push('hide')
        document.body.classList.add('quiet-picture')
        return () => {
          did.push('show')
          document.body.classList.remove('quiet-picture')
        }
      },
    },
    go: async (target) => {
      did.push(`go ${JSON.stringify(target)}`)
      await new Promise((resolve) => setTimeout(resolve, 400))
      return ways.length > 1 ? ways.shift() as Arrival : ways[0]
    },
    select: nothing,
    open(name, argument) {
      const sheet = sheets[name]
      if (!sheet) return
      frame.show({
        name, title: sheet.title, size: sheet.size, place: sheet.place, over: name === 'method',
        mount: (root, own) => sheet.mount(root, host, argument, own),
      })
    },
    close: () => frame.close(),
    say: (text) => { find('#said').textContent = text },
    signals: () => nothing,
    keys(run) {
      const own = (key: string, down: boolean): boolean => run(key, down)
      listeners.push(own)
      return () => { listeners.splice(listeners.indexOf(own), 1) }
    },
  }
  const frame = new SheetFrame(find('#openers button'), () => {})
  const key = (e: KeyboardEvent): void => {
    if (e.target instanceof HTMLElement && e.target.matches('input, textarea') && e.key !== 'Escape') return
    for (const run of [...listeners].reverse()) if (run(e.key, e.type === 'keydown')) { e.preventDefault(); return }
    if (e.key === 'Escape' && e.type === 'keydown') frame.close()
  }
  addEventListener('keydown', key)
  addEventListener('keyup', key)
  addEventListener('click', (e) => {
    const number = e.target instanceof Element ? e.target.closest<HTMLElement>('[data-figure]') : null
    const argument = number && figureOf(number.dataset)
    if (argument) host.open('method', argument)
  })
  return { host, frame, cuts, did, world, near, selected }
}
