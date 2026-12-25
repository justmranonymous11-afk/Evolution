/** The running page: streams feed the model, the navigator picks the view, the renderer draws it. */
import { type Frame, inFrame, onScreen, pickBall, pickGround } from '../camera/pick'
import { metresPerPixel, poseOf, type View } from '../camera/view'
import { focusHeight, naturalTilt, Navigator, type Terrain } from '../camera/navigator'
import { formatLength } from '../camera/scale'
import { CELLS, cellGrid, nearestCell } from '../geo/icosphere'
import { dot, length, lerp, sub, type V3 } from '../geo/vec'
import { bodyLength } from '../hud/diagram'
import { Hud, type Place } from '../hud/hud'
import { adaptV2 } from '../model/adapter_v2'
import type { Creature } from '../model/types'
import { nodesAt, placeBody, WorldModel } from '../model/world'
import { WorldClock } from '../net/clock'
import { type Census, type CellCensus, cellRange, heightAboveBed, PAGE, planKey, rankScenes, servedAround, takeCensus } from '../net/census'
import { PacketStream } from '../net/stream'
import type { Placed } from '../render/creatures'
import { Renderer, SECONDS_PER_TICK, type Settings } from '../render/renderer'
import { Channel, type Packet } from '../wire/gns3'
import { attachControls } from './controls'
import { daySide, differentPlans, frameBody, frameScene, place, subsolarBetween, terminator } from './framing'

export interface Options {
  world: number
  /** Fixed device pixels per CSS pixel; adaptive when absent. */
  pixelRatio: number | null
  texture: boolean
}

const CENSUS_EVERY_MS = 240_000
/** Below this distance the readings speak about the cell in the middle of the picture. */
const CELL_VIEW_M = 45
/** Below this distance single organisms fill a good part of the picture. */
const CREATURE_VIEW_M = 3
/** Room for the card, as a shift of the focus in half-viewports. */
const CARD_SHIFT = -0.15
/** A scene counts as open water when its bodies are typically this far off the bed. */
const AFLOAT_M = 0.1

export class Observatory {
  readonly world: WorldModel
  readonly hud: Hud
  renderer: Renderer
  readonly clock: WorldClock
  census: Census | null = null
  /** The most rewarding cells for a visit, best first. */
  scenes: CellCensus[] = []
  nav: Navigator | null = null
  selected: bigint | null = null
  /** Pictures drawn since the page opened. */
  frames = 0
  private readonly canvas: HTMLCanvasElement
  private readonly options: Options
  private readonly settings: Settings
  private readonly streams = new Map<Channel, PacketStream>()
  private readonly terrain: Terrain
  /** Whether the server can put the organism window around a cell; null until a frame shows it. */
  private seeksCells: boolean | null = null
  /** The populated cell the window was last asked for. */
  private sought: CellCensus | null = null
  private newWindow = false
  /** A visit framed from the last count, until live organisms confirm it. */
  private arriving: { cell: number; atOnce: boolean; touches: number } | null = null
  private aimedCell = -1
  private lastFrameAt = 0
  private lastCensusAt = 0
  private counting = false
  private countFault: string | null = null
  private awake = true
  /** The last place asked for has been drawn at least once. */
  private shown = false
  private lastPlayhead = -1
  /** Tick of the picture on screen. */
  private drawnTick = 0
  /** The browser has taken the graphics device away. */
  private lost = false
  private lastHudAt = 0
  private frameMs = 16
  private sharpness = 1
  private drawnRatio = 0
  private lastDrawAt = 0
  private hoverAt: { x: number; y: number } | null = null

  constructor(canvas: HTMLCanvasElement, options: Options) {
    this.canvas = canvas
    this.options = options
    this.world = new WorldModel(options.world)
    this.renderer = new Renderer(canvas)
    this.clock = new WorldClock(options.world, () => this.follow())
    canvas.addEventListener('webglcontextlost', (e) => {
      // Without this the browser never gives the device back.
      e.preventDefault()
      this.lost = true
    })
    canvas.addEventListener('webglcontextrestored', () => {
      this.renderer.close()
      this.renderer = new Renderer(canvas)
      this.lost = false
      this.wake()
    })
    this.settings = { texture: options.texture, lamp: 'auto', depthOfField: true, pixelRatio: options.pixelRatio ?? 1 }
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
      toggleTexture: () => {
        this.settings.texture = !this.settings.texture
        this.wake()
        return this.settings.texture
      },
      toggleLamp: () => {
        this.settings.lamp = this.renderer.lampOn ? 'off' : 'on'
        this.wake()
        return this.settings.lamp === 'on'
      },
      deselect: () => this.deselect(),
    })
    this.hud.setTexture(options.texture)
    attachControls(canvas, {
      navigator: () => this.nav,
      groundAt: (x, y) => this.groundAt(x, y),
      click: (x, y) => this.click(x, y),
      hover: (x, y) => { this.hoverAt = { x, y } },
      leave: () => {
        this.hoverAt = null
        this.hud.setHover(null, 0, 0)
      },
      escape: () => this.deselect(),
      wake: () => this.wake(),
    })
    addEventListener('resize', () => this.wake())
  }

  start(): void {
    this.watchGlobe()
    void this.count()
    this.clock.start()
    requestAnimationFrame(this.step)
  }

  private watchGlobe(): void {
    for (const channel of [Channel.Orbital, Channel.Geology, Channel.Weather]) this.open(channel, CELLS)
  }

  /** The server has said which worlds it has: do not knock at one that is not there. */
  private follow(): void {
    if (this.clock.missing) {
      for (const s of this.streams.values()) s.close()
      this.streams.clear()
      this.aimedCell = -1
    } else if (this.streams.size === 0) {
      this.watchGlobe()
      void this.count()
    }
    this.wake()
  }

  wake(): void {
    this.awake = true
  }

  // --- data ---------------------------------------------------------------------------------

  private open(channel: Channel, size: number): void {
    const request = { world: this.world.id, channel, start: 0, count: size }
    this.streams.set(channel, new PacketStream(request, (p) => this.accept(p), () => this.wake()))
  }

  private accept(p: Packet): void {
    const update = adaptV2(p)
    if (!update) return
    const now = performance.now()
    if (update.kind === 'life' && this.sought && this.seeksCells === null) {
      this.seeksCells = servedAround(this.sought, update.state.creatures.values())
      if (this.seeksCells === false) {
        // This server ignored the cell and sent the start of its list: ask again by position.
        const { cell } = this.sought
        this.aimedCell = -1
        this.newWindow = true
        this.aim(cell)
        return
      }
    }
    if (update.kind === 'life' && this.newWindow) {
      // Two windows hold different organisms, so there is nothing to interpolate between them.
      this.world.life.clear()
      this.newWindow = false
    }
    this.world.accept(update, now)
    if (update.kind === 'life') this.arrive()
    this.lastFrameAt = now
    this.wake()
  }

  /** One pass over all organisms: the population, and where the bodies worth seeing are. */
  private async count(): Promise<void> {
    if (this.counting || this.clock.missing) return
    this.counting = true
    try {
      this.census = await takeCensus(this.world.id)
      this.countFault = null
      this.lastCensusAt = performance.now()
      this.rank()
      this.aimedCell = -1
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
    if (!planet || !this.census) return
    const { surface } = this.world
    const { body } = cellGrid()
    const slope = (cell: number): number =>
      surface ? Math.tan(Math.acos(Math.min(1, dot(surface.smooth(body[cell].up, cell).normal, body[cell].up)))) : 0
    this.scenes = rankScenes(this.census, planet.fields.elevationM, planet.seaLevelM, this.subsolar(), slope)
    // Neighbouring cells share their life, so the list keeps places apart.
    const apart: CellCensus[] = []
    for (const s of this.scenes) {
      if (apart.length === 5) break
      if (apart.every((a) => dot(body[a.cell].up, body[s.cell].up) < Math.cos(0.12))) apart.push(s)
    }
    const places: Place[] = [
      { title: 'Day side', detail: 'whole planet', go: () => this.go('planet') },
      { title: 'Terminator', detail: 'edge of night', go: () => this.go('terminator') },
      ...apart.map((s) => {
        const bed = planet.fields.elevationM[s.cell]
        const above = heightAboveBed(s, bed)
        const afloat = above > AFLOAT_M
        return {
          title: `${afloat ? 'Open water' : 'Sea bed'} ${formatLength(planet.seaLevelM - bed - (afloat ? above : 0), 2)} down`,
          detail: `${s.creatures.length} organisms, ${new Set(s.creatures.map(planKey)).size} body plans`,
          go: () => this.visit(s.cell),
        }
      }),
    ]
    this.hud.setPlaces(places)
  }

  /** Keep the organism window over the cell in view. */
  private aim(cell: number): void {
    if (!this.census || cell === this.aimedCell) return
    this.aimedCell = cell
    const entry = this.nearestLife(cell)
    const target = entry?.cell ?? cell
    const stream = this.streams.get(Channel.Macro)
    if (stream && stream.state !== 'refused' && !this.newWindow) {
      const [lo, hi] = cellRange(this.world.life.newest?.creatures.values() ?? [])
      if (lo < target && target < hi) return
    }
    const base = { world: this.world.id, channel: Channel.Macro, count: PAGE }
    const middle = entry ? entry.offset + entry.creatures.length / 2 : 0
    const start = Math.round(Math.max(0, Math.min(middle - PAGE / 2, this.census.population - PAGE)))
    const request = this.seeksCells === false ? { ...base, start } : { ...base, start: 0, aoiCell: target }
    this.sought = entry
    if (stream) {
      this.newWindow = true
      stream.retarget(request)
    } else this.streams.set(Channel.Macro, new PacketStream(request, (p) => this.accept(p), () => this.wake()))
  }

  private nearestLife(cell: number): CellCensus | null {
    const cells = this.census?.cells
    if (!cells) return null
    const here = cells.get(cell)
    if (here) return here
    const { body } = cellGrid()
    let best: CellCensus | null = null
    let near = Math.cos(12 / this.world.radiusM)
    for (const c of cells.values()) {
      const d = dot(body[c.cell].up, body[cell].up)
      if (d > near) {
        near = d
        best = c
      }
    }
    return best
  }

  private subsolar(): V3 {
    const s = this.world.planet.sample()
    return s ? subsolarBetween(s.from.subsolar, s.to.subsolar, s.t) : [1, 0, 0]
  }

  private seaLevel(): number {
    const s = this.world.planet.sample()
    return s ? lerp(s.from.seaLevelM, s.to.seaLevelM, s.t) : 0
  }

  /** The creature as last streamed, or as last counted when it is outside the window. */
  find(id: bigint): Creature | null {
    const live = this.world.life.newest?.creatures.get(id)
    if (live) return live
    for (const c of this.census?.cells.values() ?? []) {
      const hit = c.creatures.find((o) => o.id === id)
      if (hit) return hit
    }
    return null
  }

  // --- going places -------------------------------------------------------------------------

  /** `at once` skips the flight. */
  private move(to: View, atOnce: boolean, target: (() => V3 | null) | null = null): void {
    this.arriving = null
    this.shown = false
    if (atOnce) {
      this.nav?.jumpTo(to, target)
      this.renderer.cut()
    }
    else this.nav?.flyTo(to, performance.now(), target)
    this.wake()
  }

  go(where: 'planet' | 'terminator', atOnce = false): void {
    const planet = this.world.planet.newest
    const { geology, radiusM } = this.world
    if (!planet || !geology) return
    this.deselect()
    const { clientWidth, clientHeight } = this.canvas
    this.move(where === 'planet' ? daySide(planet, this.subsolar(), radiusM)
      : terminator(planet, geology.lavaFlux, this.subsolar(), radiusM, clientWidth / Math.max(clientHeight, 1)), atOnce)
  }

  /** The liveliest patch of the bed in `cell`. */
  visit(cell: number, atOnce = false): void {
    const counted = this.census?.cells.get(cell)
    if (!counted || !this.world.surface || !this.nav) return
    this.deselect()
    this.aim(cell)
    const live = this.newWindow ? null : this.liveCell(cell)
    this.move(frameScene(this.world.surface, live ?? counted, { subsolar: this.subsolar(), seaLevelM: this.seaLevel() }), atOnce)
    if (!live) this.arriving = { cell, atOnce, touches: this.nav.touches }
  }

  /** The organisms of `cell` in the newest frame. */
  private liveCell(cell: number): CellCensus | null {
    const creatures = [...(this.world.life.newest?.creatures.values() ?? [])].filter((c) => c.cell === cell)
    return creatures.length > 0 ? { cell, offset: 0, creatures } : null
  }

  /** Aim again once live organisms arrive: those of the count may have moved on. */
  private arrive(): void {
    const { arriving, nav } = this
    const { surface } = this.world
    if (!arriving || !nav || !surface) return
    this.arriving = null
    const live = this.liveCell(arriving.cell)
    if (!live || nav.touches !== arriving.touches) return
    this.move(frameScene(surface, live, { subsolar: this.subsolar(), seaLevelM: this.seaLevel() }), arriving.atOnce)
  }

  select(id: bigint, atOnce = false): boolean {
    const c = this.find(id)
    const surface = this.world.surface
    if (!c || !surface) return false
    this.selected = id
    this.aim(c.cell)
    const others = this.world.life.newest?.creatures.has(id)
      ? this.world.life.newest.creatures.values()
      : this.census?.cells.get(c.cell)?.creatures ?? []
    const view = frameBody(surface, c, others, { subsolar: this.subsolar(), seaLevelM: this.seaLevel() })
    view.shift = [CARD_SHIFT, 0]
    this.move(view, atOnce, () => this.centreOf(id))
    this.hud.card.show(this.world.id, c, this.world.planet.newest?.starK ?? 5778)
    return true
  }

  deselect(): void {
    this.selected = null
    this.hud.card.hide()
    this.hud.setMark(null, 1)
    this.nav?.release()
    this.nav?.setShift(0, 0)
    this.wake()
  }

  /** Bodies of clearly different build, on the day side when there are any, for a tour. */
  differentBodies(count: number): Creature[] {
    const { body } = cellGrid()
    const cells = [...(this.census?.cells.values() ?? [])]
    const lit = cells.filter((c) => dot(body[c.cell].up, this.subsolar()) > 0.35)
    return differentPlans((lit.length > 0 ? lit : cells).flatMap((c) => c.creatures), count)
  }

  /** Where a creature is at the playhead, planet-centred. */
  private centreOf(id: bigint): V3 | null {
    const { surface, life } = this.world
    const span = life.sample()
    if (!surface) return null
    const from = span?.from.creatures.get(id)
    const to = span?.to.creatures.get(id)
    const nodes = span ? nodesAt(from, to, span.t) : null
    const c = to ?? from ?? this.find(id)
    if (!c) return null
    return placeBody(surface, c.cell, nodes ?? c.nodes, this.seaLevel()).centre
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

  private creatureAt(x: number, y: number): Placed | null {
    const { frame } = this
    return frame && pickBall(frame, this.renderer.creatures.placed, x, y)
  }

  private click(x: number, y: number): void {
    const nav = this.nav
    const surface = this.world.surface
    if (!nav || !surface) return
    const hit = this.creatureAt(x, y)
    if (hit) {
      this.select(hit.creature.id)
      return
    }
    const dir = this.groundAt(x, y)
    if (!dir) return
    const { distance, heading } = nav.view
    if (this.selected !== null) this.deselect()
    if (distance < CREATURE_VIEW_M) {
      // Close to the bed a click only brings the spot to the middle.
      const height = focusHeight(this.terrain, dir, distance, 0.01)
      this.move({ ...nav.view, dir, height, tilt: Math.max(nav.view.tilt, naturalTilt(distance)), shift: [0, 0] }, false)
      return
    }
    const life = this.nearestLife(nearestCell(dir))
    const { body } = cellGrid()
    if (life && dot(body[life.cell].up, dir) > Math.cos(5 / surface.radiusM)) this.visit(life.cell)
    else {
      const to = place(dir, distance > 60 ? 34 : Math.max(distance / 3, 4), heading)
      to.height = focusHeight(this.terrain, dir, to.distance, 0.01)
      this.move(to, false)
    }
  }

  // --- frame --------------------------------------------------------------------------------

  /**
   * The camera has arrived and everything in the picture is loaded, built, drawn and well exposed.
   * The world itself may keep moving.
   */
  get settled(): boolean {
    const { nav, renderer, world } = this
    if (this.lost || !world.ready || !nav || !nav.arrived || !this.shown || this.arriving) return false
    if (this.settings.texture && renderer.land !== 'drawn') return false
    if (nav.view.distance <= CELL_VIEW_M && (world.life.newest === null || this.newWindow)) return false
    return (nav.view.distance > CELL_VIEW_M || renderer.creatures.complete) && renderer.exposed
  }

  private get fullRatio(): number {
    return this.options.pixelRatio ?? Math.min(devicePixelRatio || 1, 2)
  }

  private readonly step = (now: number): void => {
    requestAnimationFrame(this.step)
    const { world } = this
    world.planet.advance(now)
    const playhead = world.life.advance(now)
    if (this.lost) {
      this.hud.setNotice('The graphics device was reset. Waiting for the browser to give it back; reload the page if this stays.')
      return
    }
    if (!world.ready || this.clock.missing) {
      this.showWaiting(now)
      return
    }
    if (!this.nav) {
      const planet = world.planet.newest
      if (!planet) return
      this.nav = new Navigator(this.terrain, daySide(planet, this.subsolar(), this.world.radiusM))
    }
    this.hud.setNotice(null)
    if (this.census && this.scenes.length === 0) this.rank()
    if (now - this.lastCensusAt > CENSUS_EVERY_MS && this.census) void this.count()
    if (!this.census && this.countFault && now - this.lastCensusAt > CENSUS_EVERY_MS) void this.count()

    const { nav, renderer, hud } = this
    const { pending, arrived } = renderer.creatures
    // Between frames only the organisms change, and they are too small to see from afar.
    const moving = nav.moving || (playhead !== this.lastPlayhead && nav.view.distance < CELL_VIEW_M)
    // While more bodies are being meshed, show the finished ones at a relaxed pace.
    const arrivals = arrived && (pending === 0 || now - this.lastDrawAt > 500)
    const fresh = moving || this.awake || arrivals || renderer.adapting || renderer.land === 'arrived'
    if (!fresh && this.drawnRatio === this.fullRatio) {
      this.track(now, moving)
      return
    }
    this.awake = false
    this.lastPlayhead = playhead
    const view = nav.update(now)
    if (view.distance < CELL_VIEW_M) this.aim(nearestCell(view.dir))
    this.chooseRatio(now, moving)
    const close = view.distance < CELL_VIEW_M && world.life.newest !== null
    this.drawnTick = close ? playhead : world.planet.tick
    renderer.render(world, view, {
      seaLevelM: this.seaLevel(), subsolar: this.subsolar(), seconds: this.drawnTick * SECONDS_PER_TICK, counted: this.census,
    }, this.settings, now)
    this.frames++
    this.shown = true
    this.drawnRatio = this.settings.pixelRatio
    hud.setScale(view.distance, this.canvas.clientHeight)
    hud.setNear(view.distance < CREATURE_VIEW_M)
    hud.setLamp(renderer.lampOn)
    this.mark(view)
    this.track(now, moving)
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

  private showWaiting(now: number): void {
    const { world, clock } = this
    this.trackLink(now)
    if (clock.missing) {
      const known = clock.heads?.map((h) => `World ${h.id}: ${h.name}`) ?? []
      this.hud.setNotice(`World ${world.id} does not exist on this server.`, known)
      return
    }
    const streams = [...this.streams.values()]
    if (clock.failures > 1 && streams.every((s) => s.state === 'lost')) {
      this.hud.setNotice('Cannot reach the world server. Trying again.')
      return
    }
    const refused = streams.find((s) => s.state === 'refused')
    if (refused) {
      this.hud.setNotice(`The stream could not be read: ${refused.fault}`)
      return
    }
    const part = (name: string, here: boolean): string => `${name}: ${here ? 'received' : 'waiting'}`
    this.hud.setNotice('Waiting for the world server. It answers between simulation steps.', [
      part('Planet', world.planet.newest !== null),
      part('Geology', world.geology !== null),
      part('Weather', world.weather !== null),
    ])
  }

  private trackLink(now: number): void {
    const states = [...this.streams.values()]
    const worst = states.find((s) => s.state === 'refused') ?? states.find((s) => s.state === 'lost')
      ?? states.find((s) => s.state === 'connecting')
    const { planet, life } = this.world
    const received = Math.max(planet.newest?.tick ?? 0, life.newest?.tick ?? 0)
    this.hud.setLink({
      state: worst?.state ?? 'live',
      fault: worst?.fault ?? null,
      missing: this.clock.missing,
      met: received > 0,
      age: (now - this.lastFrameAt) / 1000,
      ticksPerSecond: this.clock.ticksPerSecond,
      behind: Math.max(received, this.clock.tickAt(now) ?? 0) - this.drawnTick,
    })
  }

  /** Anchored flora in `cell`, or everywhere, from the newest frame that lists it. */
  private floraIn(cell: number | null): number | null {
    const live = this.world.life.newest?.flora
    if (live) return cell === null ? live.length : live.filter((f) => f.cell === cell).length
    const counted = this.census?.flora
    if (!counted) return null
    return cell === null ? [...counted.values()].reduce((a, b) => a + b, 0) : counted.get(cell) ?? 0
  }

  /** Readings and labels, a few times a second. */
  private track(now: number, moving: boolean): void {
    if (now - this.lastHudAt < (moving ? 100 : 250)) return
    this.lastHudAt = now
    const { world, nav, hud } = this
    const planet = world.planet.newest
    if (!planet || !nav) return
    this.trackLink(now)
    hud.setWorld({
      name: this.clock.name,
      tick: Math.floor(this.drawnTick),
      population: this.census?.population ?? null,
      censusTick: this.census?.tick ?? 0,
      seaLevelM: planet.seaLevelM,
    })
    const f = planet.fields
    const cell = nearestCell(nav.view.dir)
    const close = nav.view.distance < CELL_VIEW_M
    const pair = (v: Float32Array): number => Math.hypot(v[2 * cell], v[2 * cell + 1])
    hud.setHere({
      meanTemperatureK: f.temperatureK.reduce((a, b) => a + b, 0) / CELLS,
      cell: close ? {
        index: cell,
        temperatureK: f.temperatureK[cell],
        elevationM: f.elevationM[cell] - planet.seaLevelM,
        windMs: pair(f.windMs),
        currentMs: pair(f.currentMs),
        creatures: this.census ? this.census.cells.get(cell)?.creatures.length ?? 0 : null,
      } : null,
      flora: this.floraIn(close ? cell : null),
    })
    if (this.selected !== null) this.trackSelected()
    if (this.hoverAt) {
      const { x, y } = this.hoverAt
      const hit = this.creatureAt(x, y)
      this.canvas.style.cursor = hit ? 'pointer' : ''
      hud.setHover(hit && `Organism ${hit.creature.id}, ${formatLength(bodyLength(hit.creature.nodes))}`, x, y)
    }
  }

  /** Whether `id` is in the newest frame; null while the frame for its place is on the way. */
  alive(id: bigint): boolean | null {
    const newest = this.world.life.newest
    return newest === null || this.newWindow ? null : newest.creatures.has(id)
  }

  /** Whether the body of `id` was drawn in the last picture, with its middle inside the frame. */
  shows(id: bigint): boolean {
    const p = this.renderer.creatures.placed.find((q) => q.creature.id === id)
    if (!p?.mesh || !this.frame) return false
    return inFrame(this.frame, p.centre)
  }

  /** Scenes whose organisms live on the bed, best first. */
  get bedScenes(): CellCensus[] {
    const elevation = this.world.planet.newest?.fields.elevationM
    return elevation ? this.scenes.filter((s) => heightAboveBed(s, elevation[s.cell]) <= AFLOAT_M) : []
  }

  private trackSelected(): void {
    const { life, surface, planet } = this.world
    if (this.selected === null || !surface || !planet.newest) return
    const c = life.newest?.creatures.get(this.selected) ?? null
    if (!c) {
      if (life.newest && !this.newWindow) this.hud.card.update(null, null)
      return
    }
    this.hud.card.show(this.world.id, c, planet.newest.starK)
    const bed = surface.cellElevation(c.cell)
    let lowest = Infinity
    for (let i = 0; i < c.nodes.length; i += 4) lowest = Math.min(lowest, c.nodes[i + 2] - c.nodes[i + 3])
    this.hud.card.update(c, { depthM: this.seaLevel() - c.nodes[2], aboveBedM: lowest - bed })
  }

  private mark(view: View): void {
    const h = this.canvas.clientHeight
    const point = this.selected === null ? null : this.centreOf(this.selected)
    const c = this.selected === null ? null : this.find(this.selected)
    if (!point || !c || !this.frame) {
      this.hud.setMark(null, h)
      return
    }
    const s = onScreen(this.frame, point)
    if (s.depth <= 0 || length(sub(point, poseOf(view, this.world.radiusM).eye)) > 60) {
      this.hud.setMark(null, h)
      return
    }
    this.hud.setMark({ x: s.x, y: s.y, radius: bodyLength(c.nodes) / 2 / metresPerPixel(s.depth, h) }, h)
  }
}
