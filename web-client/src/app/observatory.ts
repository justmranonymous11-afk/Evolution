/** The running picture: streams feed the model, the navigator picks the view, the renderer draws it. */
import { type Descent, descend } from '../camera/descent'
import { focusHeight, type Landing, naturalTilt, Navigator, type Terrain } from '../camera/navigator'
import { type Frame, inFrame, onScreen, pickBall, pickGround } from '../camera/pick'
import { formatLength } from '../camera/scale'
import { Flight, metresPerPixel, poseOf, type View, type Way } from '../camera/view'
import { CELLS, cellGrid, nearestCell } from '../geo/icosphere'
import { dot, length, lerp, sub, type V3 } from '../geo/vec'
import { bodyLength } from '../hud/diagram'
import { type CardHost, WOKE_TICKS } from '../hud/card'
import { Hud } from '../hud/hud'
import { describeLink } from '../hud/link'
import { adaptV2 } from '../model/adapter_v2'
import type { Creature, LifeState, WorldScale } from '../model/types'
import { nodesAt, placeBody, WorldModel } from '../model/world'
import { NotFound, organism, type Status } from '../net/api'
import { type Census, type CellCensus, heightAboveBed, lowestPoint, rankScenes, takeCensus } from '../net/census'
import { WorldClock } from '../net/clock'
import { PacketStream, type StreamRequest } from '../net/stream'
import type { Placed } from '../render/creatures'
import { Renderer, SECONDS_PER_TICK, type Settings } from '../render/renderer'
import { type Link, type Nearby, type PlaceNow, reading, type Selected, type Stop } from '../sheets/host'
import { Channel, type Packet } from '../wire/gns3'
import { attachControls } from './controls'
import { afloat, daySide, differentPlans, fitted, frameBody, frameScene, hasNeighbour, place, PORTRAIT, type Sky, subsolarBetween, terminator } from './framing'
import { LifeWindow, nearestLife } from './life_window'
import { Stay, Steps } from './near'
import { NewestTick } from './newest'
import { Recorder } from './recorder'
import { Vitals } from './vitals'
import { NO_WEBGL } from './words'

export interface Options {
  world: number
  /** Fixed device pixels per CSS pixel; adaptive when absent. */
  pixelRatio: number | null
  texture: boolean
  /** Begin at the edge of night and hide the first picture until the land is finished. */
  opening: boolean
}

/** Something drawn in place of the living world. */
export interface Stage {
  world: WorldModel
  /** What it is, in the words of the frame around it. */
  label: string
  /** Another name, another light: what is stored tells its own place of the star, or none. */
  subsolar?: V3
}

/** The tick a stage is of: that of its bodies, or of its planet when it has none. */
const tickOf = ({ world: { life, planet } }: Stage): number => Math.floor(life.newest ? life.tick : planet.newest?.tick ?? 0)

/** What the server said about a body that is not in the window. */
interface Lookup {
  at: number
  busy: boolean
  cell: number | null
  /** It was not awake at `tick`: `state` says what it was then, when the server knows. */
  gone: boolean
  state?: string | null
  tick?: number
}

export interface Move {
  atOnce?: boolean
  durationMs?: number
  target?: () => V3 | null
}

const CENSUS_EVERY_MS = 240_000
/** Below this distance the readings speak about the cell in the middle of the picture. */
export const CELL_VIEW_M = 45
/** Below this distance single bodies fill a good part of the picture. */
export const BODY_VIEW_M = 3
/** A scene counts as open water when its bodies are typically this far off the bed. */
const AFLOAT_M = 0.1
/** How long the first picture may wait for the fine land. */
const FIRST_WAIT_MS = 5000
const STILL_MS = 1600
/** Farther in than this many times, and a move is a descent rather than a short flight. */
const LONG_WAY = 20
/** The height of the selected body is compared over this many ticks. */
const RISE_TICKS = 32

export class Observatory {
  readonly world: WorldModel
  readonly hud: Hud
  /** Null in a browser that cannot draw the planet; every reading still works. */
  renderer: Renderer | null = null
  readonly clock: WorldClock
  readonly vitals: Vitals
  readonly recorder = new Recorder()
  readonly settings: Settings
  readonly now = {
    /** Tick of the frame on screen, and newest tick of the world. */
    drawn: reading(0),
    tick: reading(0),
    speed: reading<number | null>(null),
    link: reading<Link>({ live: false, late: false, text: 'Connecting', behind_ticks: null, paused: false },
      (a, b) => a.live === b.live && a.late === b.late && a.text === b.text && a.behind_ticks === b.behind_ticks && a.paused === b.paused),
    scale: reading<WorldScale | null>(null),
    selected: reading<Selected | null>(null, (a, b) => a?.id === b?.id && a?.awake === b?.awake),
    near: reading<Nearby | null>(null),
    places: reading<PlaceNow[] | null>(null),
  }
  census: Census | null = null
  /** The most rewarding cells for a visit, best first. */
  scenes: CellCensus[] = []
  nav: Navigator | null = null
  selected: bigint | null = null
  /** The body that the words on the picture speak of. It has the ring while the camera follows it. */
  meant: bigint | null = null
  /** Pictures drawn since the page opened. */
  frames = 0
  /** Milliseconds of `performance.now()` at which the first picture was shown. */
  shownAt: number | null = null
  /** Drawn instead of the living world while set. */
  stage: Stage | null = null
  /** Called with every step of the page's clock, whether or not a picture is drawn. */
  onStep: (now: number) => void = () => {}
  /** Called right after a picture has been drawn. */
  onDrawn: (view: View) => void = () => {}
  /** While a move is guided, the first key, click or turn of the wheel goes here and does nothing else. */
  guided: (() => void) | null = null
  private readonly canvas: HTMLCanvasElement
  private readonly options: Options
  private readonly streams = new Map<Channel, PacketStream>()
  readonly terrain: Terrain
  readonly window: LifeWindow
  /** A visit framed from the last count, until live bodies confirm it. */
  private arriving: { cell: number; atOnce: boolean; touches: number } | null = null
  /** The view turns with the star, so that the planet turns under it. */
  private outside: { touches: number; subsolar: V3 } | null = null
  /** Counts moves, so that a sequence of stills knows when it is no longer wanted. */
  moves = 0
  private skipStill: () => void = () => {}
  /** Where the selected or followed bodies were last seen. */
  private readonly seen = new Map<bigint, V3>()
  /** A body kept in view without a card. */
  followed: bigint | null = null
  /** What the server said about bodies that left the window: their cell, or that they are not awake. */
  private readonly lookups = new Map<bigint, Lookup>()
  private heights: { tick: number; z: number }[] = []
  private company: { tick: number; id: bigint; near: boolean } | null = null
  /** Horizontal shift the view was framed with, before panels ask for room. */
  private framedShift: [number, number] = [0, 0]
  private readonly stay = new Stay()
  private readonly steps = new Steps()
  private readonly newest = new NewestTick()
  /** The status that was last read off. */
  private readStatus: Status | null = null
  /** Milliseconds, as the page counts them, since the server last sent anything at all. */
  private silentMs = 0
  /** A person has used the pointer or the keys on this page. */
  private acted = false
  /** The last move was started by a person. */
  private asked = false
  /** Called when the server speaks of another world than before. */
  onAnother: () => void = () => {}
  private lastCensusAt = 0
  private counting = false
  private countFault: string | null = null
  private awake = true
  /** The last place asked for has been drawn at least once. */
  private shown = false
  private lastPlayhead = -1
  /** The browser has taken the graphics device away. */
  private lost = false
  private lastHudAt = 0
  /** What the readings were last written for: they follow a cut to a stored picture and back at once. */
  private read: Stage | null = null
  private frameMs = 16
  private sharpness = 1
  private drawnRatio = 0
  private lastDrawAt = 0
  private firstAt = 0
  private hoverAt: { x: number; y: number } | null = null
  /** What the light of living bodies is taken from; a new object makes the renderer take it anew. */
  private counted: { of: unknown; cells: Census['cells'] } | null = null

  constructor(canvas: HTMLCanvasElement, options: Options, card: CardHost) {
    this.canvas = canvas
    this.options = options
    this.world = new WorldModel(options.world)
    this.clock = new WorldClock(options.world, () => this.heard())
    this.vitals = new Vitals(options.world, () => this.answered())
    this.window = new LifeWindow(options.world, (request) => this.open(request))
    this.settings = { texture: options.texture, lamp: 'auto', depthOfField: true, pixelRatio: options.pixelRatio ?? 1 }
    try {
      this.renderer = new Renderer(canvas)
    } catch (e) {
      console.warn(e instanceof Error ? e.message : String(e))
    }
    canvas.addEventListener('webglcontextlost', (e) => {
      // Without this the browser never gives the device back.
      e.preventDefault()
      this.lost = true
    })
    canvas.addEventListener('webglcontextrestored', () => {
      this.renderer?.close()
      this.renderer = new Renderer(canvas)
      this.lost = false
      this.wake()
    })
    const { world } = this
    this.terrain = {
      get radiusM() { return world.radiusM },
      get seaLevelM() { return world.planet.newest?.seaLevelM ?? 0 },
      ground: (dir) => world.surface?.bed(dir).height ?? 0,
    }
    this.hud = new Hud({
      zoomTo: (d) => {
        const v = this.nav?.view
        if (v) this.nav?.zoom(d / v.distance, null)
        this.wake()
      },
      choose: (id) => this.select(BigInt(id)),
      card,
    })
    attachControls(canvas, {
      navigator: () => this.nav,
      groundAt: (x, y) => this.groundAt(x, y),
      click: (x, y) => this.click(x, y),
      hover: (x, y) => { this.hoverAt = { x, y } },
      leave: () => {
        this.hoverAt = null
        this.hud.setHover(null, 0, 0)
      },
      taken: () => {
        const run = this.guided
        run?.()
        return run !== null
      },
      wake: () => this.wake(),
    })
    addEventListener('resize', () => this.wake())
    const act = (e: Event): void => { if (e.isTrusted) this.acted = true }
    for (const kind of ['pointerdown', 'keydown', 'wheel']) addEventListener(kind, act, { capture: true, passive: true })
  }

  start(): void {
    this.watchGlobe()
    void this.count()
    this.clock.start()
    requestAnimationFrame(this.step)
  }

  private watchGlobe(): void {
    for (const channel of [Channel.Orbital, Channel.Geology, Channel.Weather]) {
      this.open({ world: this.world.id, channel, start: 0, count: CELLS })
    }
  }

  /** The server gave this tick. */
  private took(source: string, tick: number, key: string | null = null): void {
    this.silentMs = 0
    const another = this.newest.take(source, tick, key)
    // A tick of the new world must never stand beside the key of the old one, nor the other way round.
    if (another && key === null) {
      this.vitals.renew()
      this.onAnother()
    }
    this.now.tick.set(this.newest.value)
    if (another && key !== null) this.onAnother()
  }

  /** The numbers of the world, or a refusal, have come. */
  private answered(): void {
    const { status } = this.vitals
    if (status && status !== this.readStatus) this.took('status', status.tick, status.world_key)
    this.readStatus = status
    this.wakeReadings()
  }

  /** The server has said which worlds it has: do not knock at one that is not there. */
  private heard(): void {
    const { head, failures } = this.clock
    if (failures === 0 && head) this.took('health', head.tick)
    if (this.clock.missing) {
      for (const s of this.streams.values()) s.close()
      this.streams.clear()
      this.window.forget()
    } else if (this.streams.size === 0) {
      this.watchGlobe()
      void this.count()
    }
    this.wakeReadings()
  }

  wake(): void {
    this.awake = true
  }

  private wakeReadings(): void {
    this.lastHudAt = 0
  }

  // --- data ---------------------------------------------------------------------------------

  private open(request: StreamRequest): PacketStream {
    const stream = new PacketStream(request, (p) => this.accept(p), () => this.wakeReadings())
    this.streams.set(request.channel, stream)
    return stream
  }

  private accept(p: Packet): void {
    const update = adaptV2(p)
    if (!update) return
    if (update.kind === 'life') {
      const kind = this.window.take(update.state, this.census)
      if (kind === 'skip') return
      if (kind === 'cut') {
        // Two windows hold different bodies, so there is nothing to interpolate between them.
        this.world.life.clear()
        this.recorder.clear()
      }
    }
    this.took(update.kind, update.state.tick)
    this.world.accept(update, performance.now())
    if (update.kind === 'planet') this.now.scale.set(this.world.scale)
    if (update.kind === 'life') {
      this.arrive()
      this.record(update.state)
    }
    this.wake()
  }

  /** Keep the frames of the place in view for playback. */
  private record(state: LifeState): void {
    const { nav } = this
    if (!nav || nav.view.distance > CELL_VIEW_M) return
    const cell = this.selectedCell ?? nearestCell(nav.view.dir)
    this.recorder.push(state, [cell, ...cellGrid().neighbors[cell]])
  }

  /** One pass over all bodies: how many, and where those worth seeing are. */
  private async count(): Promise<void> {
    if (this.counting || this.clock.missing) return
    this.counting = true
    try {
      this.census = await takeCensus(this.world.id)
      this.countFault = null
      this.lastCensusAt = performance.now()
      this.rank()
      this.window.again()
      this.wake()
    } catch (e) {
      this.countFault = e instanceof Error ? e.message : String(e)
      this.lastCensusAt = performance.now() - CENSUS_EVERY_MS + 5000
    } finally {
      this.counting = false
    }
  }

  private rank(): void {
    const planet = this.world.planet.newest
    const { census } = this
    if (!planet || !census) return
    const { surface } = this.world
    const { body } = cellGrid()
    const { elevationM } = planet.fields
    const slope = (cell: number): number =>
      surface ? Math.tan(Math.acos(Math.min(1, dot(surface.smooth(body[cell].up, cell).normal, body[cell].up)))) : 0
    this.scenes = rankScenes(census, elevationM, planet.seaLevelM, this.subsolar(), slope)
    this.now.places.set([...census.cells.values()]
      .map((c) => ({ cell: c.cell, living: c.creatures.length, depth_m: planet.seaLevelM - elevationM[c.cell] }))
      .sort((a, b) => b.living - a.living || a.cell - b.cell))
  }

  /** Keep the window of bodies over the cell in view. */
  aim(cell: number): void {
    this.window.aim(this.window.held ?? cell, this.census, this.world.life.newest)
  }

  subsolar(): V3 {
    if (this.stage?.subsolar) return this.stage.subsolar
    const s = this.world.planet.sample()
    return s ? subsolarBetween(s.from.subsolar, s.to.subsolar, s.t) : [1, 0, 0]
  }

  private seaLevel(): number {
    const s = (this.stage?.world ?? this.world).planet.sample()
    return s ? lerp(s.from.seaLevelM, s.to.seaLevelM, s.t) : 0
  }

  get sky(): Sky {
    return { subsolar: this.subsolar(), seaLevelM: this.seaLevel() }
  }

  /** The body as last streamed, or as last counted when it is outside the window. */
  find(id: bigint): Creature | null {
    const live = this.world.life.newest?.creatures.get(id)
    if (live) return live
    for (const c of this.census?.cells.values() ?? []) {
      const hit = c.creatures.find((o) => o.id === id)
      if (hit) return hit
    }
    return null
  }

  /** Those who share a place with `c`, from the newest frame that has it. */
  neighbours(c: Creature): Iterable<Creature> {
    const { newest } = this.world.life
    return newest?.creatures.has(c.id) ? newest.creatures.values() : this.census?.cells.get(c.cell)?.creatures ?? []
  }

  // --- going places -------------------------------------------------------------------------

  /** Go to a view. A long way in reduced motion is a few stills; else reduced motion cuts. */
  private async move(to: View, m: Move = {}): Promise<Landing> {
    const { nav } = this
    if (!nav || nav.locked) return 'interrupted'
    this.arriving = null
    this.outside = null
    this.followed = null
    this.shown = false
    this.asked = this.acted
    const mine = ++this.moves
    this.skipStill()
    this.framedShift = [...to.shift]
    const end: View = { ...to, shift: this.roomFor(to.shift) }
    const far = nav.view.distance / to.distance
    const target = m.target ?? null
    this.wake()
    if (m.atOnce || (this.reducedMotion && far < LONG_WAY)) {
      nav.jumpTo(end, target)
      this.renderer?.cut()
      return 'arrived'
    }
    const long = (from: View, last: View): Descent => descend(from, last, m.durationMs ?? 0, this.world.radiusM, this.terrain.seaLevelM, this.terrain.ground)
    if (this.reducedMotion) {
      for (const still of long(nav.view, end).stills(this.world.radiusM, this.terrain.seaLevelM)) {
        nav.jumpTo(still)
        this.renderer?.cut()
        this.wake()
        const { touches } = nav
        const skipped = await new Promise<boolean>((next) => {
          const timer = setTimeout(() => next(false), STILL_MS)
          this.skipStill = () => {
            clearTimeout(timer)
            next(true)
          }
        })
        if (mine !== this.moves || nav.touches !== touches) return 'interrupted'
        if (skipped) break
      }
      // The body may have moved while the stills were shown.
      nav.jumpTo({ ...end, ...(target && this.placeOf(target)) }, target)
      this.renderer?.cut()
      this.wake()
      return 'arrived'
    }
    const { durationMs } = m
    const way = durationMs === undefined ? undefined
      : far >= LONG_WAY ? long : (from: View, last: View): Way => new Flight(from, last, this.world.radiusM, durationMs)
    return nav.flyTo(end, performance.now(), target, way)
  }

  private placeOf(target: () => V3 | null): Pick<View, 'dir' | 'height'> | null {
    const p = target()
    if (!p) return null
    const r = length(p)
    return { dir: [p[0] / r, p[1] / r, p[2] / r], height: r - this.world.radiusM }
  }

  /** End a flight or a row of stills at its end point, now. */
  finish(): void {
    this.skipStill()
    this.nav?.finish()
    this.wake()
  }

  reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches

  private get aspect(): number {
    return this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1)
  }

  /** The planet from far away; it then turns by itself under a camera that stands still. */
  async go(where: 'planet' | 'terminator', atOnce = false, durationMs?: number): Promise<Landing> {
    const planet = this.world.planet.newest
    const { geology, radiusM } = this.world
    if (!planet || !geology || !this.nav) return 'interrupted'
    this.deselect()
    const moved = this.move(where === 'planet' ? daySide(planet, this.subsolar(), radiusM)
      : terminator(planet, geology.lavaFlux, this.subsolar(), radiusM, this.aspect), { atOnce, durationMs })
    this.standOutside()
    return moved
  }

  private standOutside(): void {
    if (this.nav) this.outside = { touches: this.nav.touches, subsolar: this.subsolar() }
  }

  /** The liveliest patch of the bed in `cell`. */
  async visit(cell: number, atOnce = false, durationMs?: number): Promise<Landing> {
    const counted = this.census?.cells.get(cell)
    const { surface } = this.world
    if (!counted || !surface || !this.nav) return 'interrupted'
    this.deselect()
    this.aim(cell)
    const live = this.window.waiting ? null : this.liveCell(cell)
    const swims = live && afloat(surface, live, this.sky.seaLevelM)
    const moved = this.move(frameScene(surface, live ?? counted, this.sky), { atOnce, durationMs, target: swims ? () => this.centreOf(swims.id) : undefined })
    this.followed = swims?.id ?? null
    if (!live) this.arriving = { cell, atOnce, touches: this.nav.touches }
    return moved
  }

  /** A place whether or not anybody is there. */
  async look(cell: number, atOnce = false, durationMs?: number): Promise<Landing> {
    if (this.census?.cells.get(cell)) return this.visit(cell, atOnce, durationMs)
    const { nav } = this
    if (!nav) return 'interrupted'
    this.deselect()
    this.aim(cell)
    const dir = this.where(cell)
    const wet = this.terrain.ground(dir) < this.terrain.seaLevelM
    const to = place(dir, wet ? 1.5 : 9, nav.view.heading)
    to.tilt = wet ? 1.2 : 1.05
    to.height = focusHeight(this.terrain, dir, to.distance, 0.05)
    return this.move(to, { atOnce, durationMs })
  }

  /** Bodies awake in the place at `dir` at the last count; null before it. */
  cellBodies(dir: V3): number | null {
    return this.census && (this.census.cells.get(nearestCell(dir))?.creatures.length ?? 0)
  }

  /** The bodies of `cell` in the newest frame. */
  liveCell(cell: number): CellCensus | null {
    const creatures = [...(this.world.life.newest?.creatures.values() ?? [])].filter((c) => c.cell === cell)
    return creatures.length > 0 ? { cell, offset: 0, creatures } : null
  }

  /** Aim again once live bodies arrive: those of the count may have moved on. */
  private arrive(): void {
    const { arriving, nav } = this
    const { surface } = this.world
    if (!arriving || !nav || !surface) return
    this.arriving = null
    const live = this.liveCell(arriving.cell)
    if (!live || nav.touches !== arriving.touches) return
    const to = frameScene(surface, live, this.sky)
    this.framedShift = [...to.shift]
    to.shift = this.roomFor(to.shift)
    const swims = afloat(surface, live, this.sky.seaLevelM)
    const target = swims ? () => this.centreOf(swims.id) : null
    if (nav.flying) nav.redirect(to, performance.now(), target)
    else void this.move(to, { atOnce: arriving.atOnce || this.reducedMotion, target: target ?? undefined })
    this.followed = swims?.id ?? null
  }

  /** Fly to a body and keep it in view, without opening its card. Null when nobody knows where it is. */
  toBody(id: bigint, m: Move & { share?: number; shift?: [number, number]; near?: boolean } = {}): Promise<Landing> | null {
    const c = this.find(id)
    const { surface } = this.world
    if (!c || !surface || !this.nav) return null
    this.aim(c.cell)
    // Beside a guided move the body stands in a scene, not in a portrait.
    const aspect = m.shift ? this.aspect : undefined
    const { share, shift } = fitted(m.share ?? PORTRAIT, m.shift ?? [0, 0], this.aspect)
    const view = frameBody(surface, c, this.neighbours(c), this.sky, { share, shift, aspect })
    view.shift = shift
    const moved = this.move(view, { ...m, target: () => this.centreOf(id) })
    this.followed = id
    return moved
  }

  /** Send a flight under way to another body, without a jump. */
  redirect(id: bigint, wide: number, beside: [number, number], durationMs: number): boolean {
    const c = this.find(id)
    const { nav } = this
    const { surface } = this.world
    if (!c || !surface || !nav?.flying) return false
    const { share, shift } = fitted(wide, beside, this.aspect)
    const view = frameBody(surface, c, this.neighbours(c), this.sky, { share, shift, aspect: this.aspect })
    view.shift = this.roomFor(shift)
    nav.redirect(view, performance.now(), () => this.centreOf(id), (from, last) =>
      descend(from, last, durationMs, this.world.radiusM, this.terrain.seaLevelM, this.terrain.ground))
    this.followed = id
    return true
  }

  /** Keep a body that is in the picture in view from here on, without moving to it. */
  follow(id: bigint): Stop {
    this.nav?.follow(() => this.centreOf(id))
    this.followed = id
    this.meant = id
    this.wake()
    return () => {
      if (this.followed !== id) return
      this.followed = null
      this.nav?.release()
    }
  }

  select(id: bigint, atOnce = false): boolean {
    const c = this.find(id)
    if (!c) return false
    // From here on the card says which body is meant.
    this.meant = null
    if (this.selected !== id) {
      this.heights = []
      this.selected = id
    }
    this.hud.card.show(this.world.id, c, this.world.planet.newest?.starK ?? 5778, this.world.life.newest?.tick ?? null)
    this.now.selected.set({ id: Number(id), awake: true })
    void this.toBody(id, { atOnce })
    this.wakeReadings()
    return true
  }

  /** Whether the server has said that the body is not awake any more. */
  gone(id: bigint): boolean {
    const known = this.lookups.get(id)
    const { newest } = this.world.life
    // A dormant body wakes up again: a frame that is clearly newer than the answer shows it.
    if (known?.gone && newest?.creatures.has(id) && newest.tick > (known.tick ?? Infinity) + WOKE_TICKS) known.gone = false
    return known?.gone === true || (id === this.selected && this.hud.card.gone)
  }

  /** What the server said when it was not awake any more; null when it did not say. */
  fallen(id: bigint): string | null {
    return this.lookups.get(id)?.state ?? null
  }

  /** Ask the server where a body is that the window does not show. Null: it is not awake any more. */
  async locate(id: bigint): Promise<number | null> {
    const entry: Lookup = this.lookups.get(id) ?? { at: 0, busy: false, cell: null, gone: false }
    this.lookups.set(id, entry)
    entry.busy = true
    entry.at = performance.now()
    try {
      entry.cell = (await organism(this.world.id, id)).cell
      entry.gone = false
      return entry.cell
    } catch (e) {
      if (!(e instanceof NotFound)) throw e
      entry.gone = true
      entry.state = e.state
      entry.tick = this.newest.value
      return null
    } finally {
      entry.busy = false
    }
  }

  /** Keep the window over the followed body, and notice when it is gone. */
  private trackFollowed(id: bigint): void {
    if (this.alive(id) !== false || this.gone(id)) return
    const known = this.lookups.get(id)
    if (known?.busy || (known && performance.now() - known.at < 1000)) return
    this.locate(id).then((cell) => { if (cell !== null) this.aim(cell) }, () => {})
  }

  deselect(): void {
    if (this.selected !== null) {
      this.nav?.release()
      this.seen.delete(this.selected)
    }
    this.selected = null
    this.followed = null
    this.now.selected.set(null)
    this.hud.card.hide()
    this.hud.setMark(null, 1)
    this.framedShift = [0, 0]
    this.makeRoom()
    this.wake()
  }

  /** The place of the body the camera follows, or of the selected one: from the newest frame, or from its last record. */
  private get selectedCell(): number | null {
    const id = this.followed ?? this.selected
    if (id === null) return null
    return this.world.life.newest?.creatures.get(id)?.cell
      ?? (id === this.selected ? this.hud.card.lastCell : this.lookups.get(id)?.cell ?? this.find(id)?.cell ?? null)
  }

  private roomFor(shift: [number, number]): [number, number] {
    const covered = this.hud.covered() / Math.max(this.canvas.clientWidth, 1)
    const above = this.hud.coveredAbove() / Math.max(this.canvas.clientHeight, 1)
    if (above > 0) return [shift[0], Math.min(shift[1], -above)]
    // A panel over the whole picture leaves no room to move into.
    return covered <= 0 || covered > 0.7 ? [...shift] : [Math.min(shift[0], -covered), shift[1]]
  }

  /** A panel was opened or closed: bring the middle of the picture to the middle of what is left of it. */
  makeRoom(): void {
    this.nav?.setShift(...this.roomFor(this.framedShift))
    this.wake()
  }

  /** Bodies of clearly different build, on the day side when there are any, for a tour. */
  differentBodies(count: number): Creature[] {
    const { body } = cellGrid()
    const cells = [...(this.census?.cells.values() ?? [])]
    const lit = cells.filter((c) => dot(body[c.cell].up, this.subsolar()) > 0.35)
    return differentPlans((lit.length > 0 ? lit : cells).flatMap((c) => c.creatures), count)
  }

  /**
   * Where a body is at the playhead, planet-centred. Out of sight, for example while the window of
   * bodies moves after it, it is where it was last seen; the picture must not run to an old count.
   */
  centreOf(id: bigint): V3 | null {
    const { surface, life } = this.stage?.world ?? this.world
    if (!surface) return null
    if (this.gone(id)) return null
    const span = life.sample()
    const from = span?.from.creatures.get(id)
    const to = span?.to.creatures.get(id)
    const c = to ?? from
    if (!c && this.seen.has(id)) return this.seen.get(id) as V3
    const at = c ?? this.find(id)
    if (!at) return null
    const { centre } = placeBody(surface, at.cell, (span && nodesAt(from, to, span.t)) ?? at.nodes, this.seaLevel())
    if (c && !this.stage) this.seen.set(id, centre)
    return centre
  }

  // --- picking ------------------------------------------------------------------------------

  /** The picture on screen, for everything that relates points of it to the world. */
  private get frame(): Frame | null {
    const { nav, canvas } = this
    return nav && { view: nav.view, radiusM: this.world.radiusM, width: canvas.clientWidth, height: canvas.clientHeight }
  }

  /** Direction of a cell from the planet's centre. */
  where(cell: number): V3 {
    return cellGrid().body[cell].up
  }

  /** Where a planet-centred point stands in the picture, CSS pixels; null behind the eye. */
  screenOf(point: V3): { x: number; y: number } | null {
    const s = this.frame && onScreen(this.frame, point)
    return s && s.depth > 0 ? { x: s.x, y: s.y } : null
  }

  /** Direction from the planet's centre of the ground at a point of the picture. */
  groundAt(x: number, y: number): V3 | null {
    const { frame } = this
    return frame && pickGround(frame, this.terrain.ground, x, y)
  }

  get placed(): readonly Placed[] {
    return this.renderer?.creatures.placed ?? []
  }

  private creatureAt(x: number, y: number): Placed | null {
    const { frame } = this
    return frame && pickBall(frame, this.placed, x, y)
  }

  private click(x: number, y: number): void {
    const { nav, census } = this
    const { surface } = this.world
    if (!nav || !surface || nav.locked || this.stage) return
    const hit = this.creatureAt(x, y)
    if (hit) {
      this.select(hit.creature.id)
      return
    }
    const dir = this.groundAt(x, y)
    if (!dir) return
    const { distance, heading } = nav.view
    if (this.selected !== null) this.deselect()
    if (distance < BODY_VIEW_M) {
      // Close to the bed a click only brings the spot to the middle.
      const height = focusHeight(this.terrain, dir, distance, 0.01)
      void this.move({ ...nav.view, dir, height, tilt: Math.max(nav.view.tilt, naturalTilt(distance)), shift: [0, 0] })
      return
    }
    const life = census && nearestLife(census, nearestCell(dir), 12)
    if (life && dot(this.where(life.cell), dir) > Math.cos(5 / surface.radiusM)) void this.visit(life.cell)
    else {
      const to = place(dir, distance > 60 ? 34 : Math.max(distance / 3, 4), heading)
      to.height = focusHeight(this.terrain, dir, to.distance, 0.01)
      void this.move(to)
    }
  }

  // --- frame --------------------------------------------------------------------------------

  /**
   * The camera has arrived and everything in the picture is loaded, built, drawn and well exposed.
   * The world itself may keep moving.
   */
  get settled(): boolean {
    const { nav, renderer, world } = this
    if (!renderer || this.lost || !world.ready || !nav || !nav.arrived || !this.shown || this.arriving || this.shownAt === null) return false
    if (this.settings.texture && renderer.land !== 'drawn') return false
    if (nav.view.distance <= CELL_VIEW_M && (world.life.newest === null || this.window.waiting)) return false
    return (nav.view.distance > CELL_VIEW_M || renderer.creatures.complete) && renderer.exposed
  }

  private get fullRatio(): number {
    return this.options.pixelRatio ?? Math.min(devicePixelRatio || 1, 2)
  }

  private readonly step = (now: number): void => {
    requestAnimationFrame(this.step)
    const { world, clock } = this
    world.planet.advance(now)
    world.life.advance(now)
    if (this.stage) this.stage.world.life.advance(now)
    if (this.census && this.scenes.length === 0) this.rank()
    if (now - this.lastCensusAt > CENSUS_EVERY_MS && (this.census || this.countFault)) void this.count()
    if (!clock.missing) this.vitals.poll(now)
    this.track(now)
    if (this.lost) this.hud.setNotice('The graphics device was reset. Waiting for the browser to give it back; reload the page if this stays.')
    else if (!world.ready || clock.missing) this.showWaiting()
    else if (this.renderer) this.draw(this.renderer, now)
    else {
      this.hud.setNotice(NO_WEBGL)
      this.uncover()
    }
    this.onStep(now)
  }

  private draw(renderer: Renderer, now: number): void {
    const { world, options } = this
    const planet = world.planet.newest
    const { geology } = world
    if (!planet || !geology) return
    if (!this.nav) {
      this.nav = new Navigator(this.terrain, options.opening
        ? terminator(planet, geology.lavaFlux, this.subsolar(), world.radiusM, this.aspect) : daySide(planet, this.subsolar(), world.radiusM))
      this.framedShift = [...this.nav.view.shift]
      this.standOutside()
      this.firstAt = now
    }
    if (this.shownAt !== null) this.hud.setNotice(null)
    const { nav, hud } = this
    const shown = this.stage?.world ?? world
    const playhead = shown.life.tick
    this.turn(nav)
    const { pending, arrived } = renderer.creatures
    // Between frames only the bodies change, and they are too small to see from afar.
    const moving = nav.moving || (playhead !== this.lastPlayhead && nav.view.distance < CELL_VIEW_M)
    // While more bodies are being meshed, show the finished ones at a relaxed pace.
    const arrivals = arrived && (pending === 0 || now - this.lastDrawAt > 500)
    const fresh = moving || this.awake || arrivals || renderer.adapting || renderer.land === 'arrived'
    if (!fresh && this.drawnRatio === this.fullRatio) {
      this.reveal(renderer, now)
      return
    }
    this.awake = false
    this.lastPlayhead = playhead
    const view = nav.update(now)
    if (view.distance < CELL_VIEW_M || this.window.held !== null) this.aim(this.selectedCell ?? nearestCell(view.dir))
    this.chooseRatio(now, moving)
    const close = view.distance < CELL_VIEW_M && shown.life.newest !== null
    const tick = close ? playhead : shown.planet.tick
    renderer.render(shown, view, {
      seaLevelM: this.seaLevel(), subsolar: this.subsolar(), seconds: tick * SECONDS_PER_TICK, counted: this.lifeFor(shown),
    }, this.settings, now)
    this.now.drawn.set(Math.floor(tick))
    this.frames++
    this.shown = true
    this.drawnRatio = this.settings.pixelRatio
    hud.setScale(view.distance, this.canvas.clientHeight)
    hud.setNear(view.distance < BODY_VIEW_M)
    this.mark(view)
    this.onDrawn(view)
    this.reveal(renderer, now)
  }

  /** The first picture is shown when its land is finished, or after a few seconds without. */
  private reveal(renderer: Renderer, now: number): void {
    if (this.shownAt !== null || this.frames === 0) return
    if (this.settings.texture && renderer.land !== 'drawn' && now - this.firstAt < FIRST_WAIT_MS) return
    this.hud.setNotice(null)
    this.uncover()
  }

  private uncover(): void {
    this.shownAt ??= performance.now()
    document.body.classList.remove('before')
  }

  /** From outside the camera stands still against the star, and the planet turns. */
  private turn(nav: Navigator): void {
    const { outside } = this
    if (!outside || this.stage) return
    if (outside.touches !== nav.touches || nav.flying) {
      if (outside.touches !== nav.touches) this.outside = null
      else outside.subsolar = this.subsolar()
      return
    }
    const now = this.subsolar()
    const before = outside.subsolar
    const angle = Math.atan2(before[0] * now[1] - before[1] * now[0], before[0] * now[0] + before[1] * now[1])
    // Less than half a pixel is not worth a picture.
    const seen = (Math.abs(angle) * this.world.radiusM) / metresPerPixel(nav.view.distance, this.canvas.clientHeight)
    if (seen < 0.5) return
    nav.turnWest(angle)
    outside.subsolar = now
    this.wake()
  }

  /** The renderer takes the colour of life anew when it is given another object. */
  private lifeFor(shown: WorldModel): { cells: Census['cells'] } | null {
    const of = shown === this.world ? this.census : shown
    if (this.counted?.of !== of) this.counted = of === null ? null : { of, cells: shown === this.world || !this.census ? this.census?.cells ?? new Map() : this.stageCells(shown) }
    return this.counted
  }

  /** On the present planet the present life keeps its colour; a stored planet has none on record. */
  private stageCells(shown: WorldModel): Census['cells'] {
    return shown.surface === this.world.surface ? this.census?.cells ?? new Map() : new Map()
  }

  /** Lower the resolution while things move on a slow machine; draw still pictures in full. */
  private chooseRatio(now: number, moving: boolean): void {
    this.frameMs = lerp(this.frameMs, Math.min(now - this.lastDrawAt, 250), 0.15)
    this.lastDrawAt = now
    if (this.options.pixelRatio !== null) return
    if (!moving) this.sharpness = 1
    else if (this.frameMs > 30) this.sharpness = Math.max(0.4, this.sharpness * 0.94)
    else if (this.frameMs < 18) this.sharpness = Math.min(1, this.sharpness * 1.02)
    // Few distinct sizes, so render targets are not rebuilt every frame.
    this.settings.pixelRatio = this.fullRatio * Math.ceil(this.sharpness * 5) / 5
  }

  private showWaiting(): void {
    const { clock } = this
    if (clock.missing) {
      const known = clock.heads?.map((h) => `World ${h.id}: ${h.name}`) ?? []
      this.hud.setNotice('This server has no such world', known)
      return
    }
    const streams = [...this.streams.values()]
    if (clock.failures > 1 && streams.every((s) => s.state === 'lost')) {
      this.hud.setNotice('Cannot reach the world server. Trying again.')
      return
    }
    const refused = streams.find((s) => s.state === 'refused')
    this.hud.setNotice(refused ? `The stream could not be read: ${refused.fault}` : 'Connecting to the world server')
  }

  // --- readings -----------------------------------------------------------------------------

  private trackLink(now: number): void {
    const { clock } = this
    const states = [...this.streams.values()]
    const worst = states.find((s) => s.state === 'refused') ?? states.find((s) => s.state === 'lost')
      ?? states.find((s) => s.state === 'connecting')
    const { planet, life } = this.world
    const received = Math.max(planet.newest?.tick ?? 0, life.newest?.tick ?? 0)
    const newest = Math.max(received, clock.tickAt(now) ?? 0)
    const drawn = this.stage ? received : this.renderer && this.frames > 0 ? this.now.drawn.value : received
    const behind = received > 0 ? Math.max(0, newest - drawn) : null
    const speed = clock.ticksPerSecond
    const { lamp, text } = describeLink({
      state: worst?.state ?? (states.length === 0 ? 'connecting' : 'live'), fault: worst?.fault ?? null, missing: clock.missing,
      met: received > 0, stopped: clock.head?.stopped ?? null, ticksPerSecond: speed, tick: drawn, behind: behind ?? 0,
      silentS: this.silentMs / 1000,
    })
    // Something stored or recorded is not live, whatever the connection does.
    if (this.stage && lamp !== 'fault') this.hud.setLink('quiet', this.stage.label.replace(/^Tick [\d,]+\. /, '').replace(/\. .*$/, '.'))
    else this.hud.setLink(lamp, text)
    this.now.link.set({ live: lamp === 'live', late: lamp === 'late', text, behind_ticks: behind === null ? null : Math.round(behind), paused: clock.head?.paused ?? false })
    this.now.speed.set(speed)
  }

  /** Readings and labels, a few times a second. */
  private track(now: number): void {
    const moving = this.nav?.moving ?? false
    if (now - this.lastHudAt < (moving ? 100 : 250) && this.read === this.stage) return
    const passed = this.steps.passed(now)
    this.silentMs += passed
    this.lastHudAt = now
    this.read = this.stage
    const { nav, hud, vitals, world } = this
    this.trackLink(now)
    const held = vitals.held ?? (this.census && { tick: this.census.tick, living: this.census.population, dormant: null })
    if (world.planet.newest) {
      hud.setWorld({
        name: this.clock.name,
        tick: this.stage ? tickOf(this.stage) : this.renderer ? this.now.drawn.value : this.now.tick.value,
        // The count is of today, so it does not stand beside another tick.
        living: this.stage ? null : held?.living ?? null,
        dormant: this.stage ? null : held?.dormant ?? null,
        countedAt: held?.tick ?? 0,
        caps: vitals.status?.caps ?? null,
      })
    }
    if (this.selected !== null) this.trackSelected()
    if (nav && !nav.following && !nav.flying && this.guided === null) this.followed = null
    if (this.followed !== null && this.followed !== this.selected) this.trackFollowed(this.followed)
    if (!nav || !world.surface) return
    this.trackNear(nav, passed)
    this.trackBodies(nav)
    if (this.hoverAt) {
      const { x, y } = this.hoverAt
      const hit = this.creatureAt(x, y)
      this.canvas.style.cursor = hit ? 'pointer' : ''
      hud.setHover(hit && `Organism ${Number(hit.creature.id).toLocaleString('en')}, ${formatLength(bodyLength(hit.creature.nodes))}`, x, y)
    }
  }

  private trackNear(nav: Navigator, passedMs: number): void {
    const { eye } = poseOf(nav.view, this.world.radiusM)
    let away = Infinity
    if (nav.view.distance < CELL_VIEW_M && !this.stage) {
      for (const p of this.placed) away = Math.min(away, length(sub(p.centre, eye)) - p.radius)
    }
    const distance = Math.max(away, 0)
    const cell = nearestCell(nav.view.dir)
    const byPerson = nav.byHand || this.asked
    const ms = this.stay.step(distance > BODY_VIEW_M ? null : cell, byPerson, passedMs)
    this.now.near.set(away === Infinity ? null : { cell, distance_m: distance, near_ms: ms, by_person: byPerson })
  }

  private trackBodies(nav: Navigator): void {
    const { frame } = this
    if (!frame || nav.view.distance > 2 * BODY_VIEW_M || this.stage) {
      this.hud.bodies.update([])
      return
    }
    const { eye } = poseOf(nav.view, this.world.radiusM)
    this.hud.bodies.update(this.placed.flatMap((p) => {
      const s = onScreen(frame, p.centre)
      const radius = p.radius / metresPerPixel(s.depth, frame.height)
      if (s.depth <= 0 || radius < 1.5 || s.x < 0 || s.x > frame.width || s.y < 0 || s.y > frame.height) return []
      return [{ id: Number(p.creature.id), parts: p.creature.parents.length, away: length(sub(p.centre, eye)), x: s.x, y: s.y, radius }]
    }))
  }

  /** Whether `id` is in the newest frame; null while the frame for its place is on the way. */
  alive(id: bigint): boolean | null {
    const { newest } = this.world.life
    return newest === null || this.window.waiting ? null : newest.creatures.has(id)
  }

  /** Whether the body of `id` was drawn in the last picture, with its middle inside the frame. */
  shows(id: bigint): boolean {
    const p = this.placed.find((q) => q.creature.id === id)
    if (!p?.mesh || !this.frame) return false
    return inFrame(this.frame, p.centre)
  }

  /** Scenes whose bodies live on the bed, best first. */
  get bedScenes(): CellCensus[] {
    const elevation = this.world.planet.newest?.fields.elevationM
    return elevation ? this.scenes.filter((s) => heightAboveBed(s, elevation[s.cell]) <= AFLOAT_M) : []
  }

  /** Keep the card and the window with the selected body, and find out what became of a lost one. */
  private trackSelected(): void {
    const { life, surface, planet } = this.world
    const { card } = this.hud
    const id = this.selected
    if (id === null || !surface || !planet.newest) return
    const c = life.newest?.creatures.get(id)
    if (!c) {
      if (life.newest && !this.window.waiting) {
        card.missing()
        if (card.lastCell !== null) this.aim(card.lastCell)
      }
      this.say(id, card.gone)
      return
    }
    card.show(this.world.id, c, planet.newest.starK, life.newest?.tick ?? null)
    const bed = surface.cellElevation(c.cell)
    const tick = life.newest?.tick ?? 0
    card.update(c, { depthM: this.seaLevel() - c.nodes[2], aboveBedM: lowestPoint(c.nodes) - bed, risesMmS: this.rise(tick, c.nodes[2]), tick })
    this.say(id, card.gone)
  }

  /** Tell the page whether the selected body is awake. The camera lets go of one that is not. */
  private say(id: bigint, gone: boolean): void {
    if (gone && this.now.selected.value?.awake) {
      this.nav?.release()
      this.wake()
    }
    this.now.selected.set({ id: Number(id), awake: !gone })
  }

  /** Change of height over the last second of its own time, mm/s; null while too few frames are here. */
  private rise(tick: number, z: number): number | null {
    const { heights } = this
    if (heights.at(-1)?.tick !== tick) heights.push({ tick, z })
    while (heights.length > 2 && tick - heights[1].tick >= RISE_TICKS) heights.shift()
    const first = heights[0]
    return tick - first.tick < RISE_TICKS ? null : ((z - first.z) * 1000) / ((tick - first.tick) * SECONDS_PER_TICK)
  }

  /** Whether another body lies beside this one. Looked up once for each frame of the server. */
  private amongOthers(c: Creature): boolean {
    const { surface, life } = this.world
    const newest = life.newest
    if (!surface || !newest) return false
    if (this.company?.tick !== newest.tick || this.company.id !== c.id) {
      this.company = { tick: newest.tick, id: c.id, near: hasNeighbour(surface, c, newest.creatures.values(), this.seaLevel()) }
    }
    return this.company.near
  }

  private mark(view: View): void {
    const h = this.canvas.clientHeight
    const { selected, meant, frame } = this
    const id = meant !== null && meant === this.followed ? meant : this.hud.card.gone ? null : selected
    const point = id === null ? null : this.centreOf(id)
    const c = id === null ? null : this.find(id)
    if (!point || !c || !frame || this.stage) {
      this.hud.setMark(null, h)
      return
    }
    const s = onScreen(frame, point)
    if (s.depth <= 0 || length(sub(point, poseOf(view, this.world.radiusM).eye)) > 60) {
      this.hud.setMark(null, h)
      return
    }
    this.hud.setMark({ x: s.x, y: s.y, radius: bodyLength(c.nodes) / 2 / metresPerPixel(s.depth, h) }, h, id === meant || this.amongOthers(c))
  }
}
