/** The frame around the picture: one `Host` for all sheets, the places, the acts, the keys. */
import { Acts } from '../hud/acts'
import { count, find, make, setText } from '../hud/dom'
import { Fade } from '../hud/fade'
import { Keys } from '../hud/keys'
import type { PlaceGroup, PlaceRow } from '../hud/places'
import { type Pane, SheetFrame } from '../hud/sheet'
import { formatLength } from '../camera/scale'
import type { Landing } from '../camera/navigator'
import { ask, NotFound, organism } from '../net/api'
import { type Answer, PREPARED_WORLD } from '../net/contract'
import { PacketStream } from '../net/stream'
import {
  actsOffBecause, type Arrival, figureOf, type GoOptions, type Host, naturalSpeedOffer, reading, type Reading, type SheetArguments,
  type SheetName, type Sheets, type Signals, type Stop, type Target, type WorldRef,
} from '../sheets/host'
import { Channel, type Packet } from '../wire/gns3'
import { describe } from './description'
import { helpSheet } from './help'
import { BODY_VIEW_M, CELL_VIEW_M, type Observatory } from './observatory'
import { LivePicture } from './picture'
import { awakeInTheDark, findSite, type Site, type SiteKind } from './sites'
import { type Choice, medianParts, whySheet } from './why'
import { AT_A_VENT, LIVING_WORLD, preparedLine, preparedRows } from './words'

type Prepared = Answer<'GET /api/prepared'>
type Looks = Answer<'GET /api/looks/{world}'>

/** How long to wait for the frame that shows a body before the move begins without it. */
const FRAME_WAIT_MS = 20_000
/** Asked again this rarely: the list of places looked at, and the prepared worlds. */
const LISTS_EVERY_MS = 60_000
/** Why the acts are off while a watch runs: any other sheet would end it. */
const WATCHING = 'A watch is running. Close it first.'

export class Shell implements Host {
  readonly world = reading<WorldRef | null>(null, (a, b) => a?.id === b?.id && a?.key === b?.key && a?.name === b?.name && a?.kind === b?.kind)
  readonly scale
  readonly tick
  readonly speed
  readonly link
  readonly selected
  readonly near
  readonly places
  readonly reducedMotion: Reading<boolean>
  readonly mayStore: boolean
  readonly picture: LivePicture
  readonly shortcuts: Keys
  readonly sheetFrame: SheetFrame
  /** The body the opening went down to, for "Why this body?". */
  choice: Choice | null = null
  /** The interface is up; before that only the opening speaks. */
  ready = false
  private readonly app: Observatory
  private readonly sheets: Sheets
  private readonly acts: Acts
  private readonly fade: Fade
  private readonly natural = find('natural')
  private looks: Looks | null = null
  private prepared: Prepared | null = null
  private listsAt = -Infinity
  private lastAt = 0
  private greeted = false
  /** Whether the server answered at the last look; null until it did once. */
  private linked: boolean | null = null
  private covered = 0

  constructor(app: Observatory, sheets: Sheets) {
    this.app = app
    this.sheets = sheets
    const { now } = app
    this.scale = now.scale
    this.tick = now.tick
    this.speed = now.speed
    this.link = now.link
    this.selected = now.selected
    this.near = now.near
    this.places = now.places
    const wish = matchMedia('(prefers-reduced-motion: reduce)')
    const still = reading(wish.matches)
    wish.addEventListener('change', () => {
      still.set(wish.matches)
      app.reducedMotion = wish.matches
    })
    this.reducedMotion = still
    this.mayStore = !navigator.webdriver && app.world.id !== PREPARED_WORLD
    this.picture = new LivePicture(app)
    const canvas = find('scene')
    this.sheetFrame = new SheetFrame(canvas, (front) => {
      find('hud').classList.toggle('sheeted', front !== null && front.size !== 'band')
      find('hud').classList.toggle('banded', front?.size === 'band')
      this.acts.mark(front?.place ?? 'world')
      app.makeRoom()
    })
    this.acts = new Acts(sheets, { open: (name) => this.act(name), world: () => this.sheetFrame.closeAll(), help: () => this.help() })
    this.shortcuts = new Keys(() => this.escape())
    this.fade = new Fade(document.body, () => this.mayFade())
    this.letters()
    this.natural.addEventListener('click', () => {
      const span = this.picture.held.value
      if (span) this.picture.play(span)
    })
    // One listener for every number on the page that says how it was measured.
    document.addEventListener('click', (e) => {
      const number = e.target instanceof Element ? e.target.closest<HTMLElement>('[data-figure]') : null
      const argument = number && figureOf(number.dataset)
      if (argument) this.open('method', argument)
    })
    find('to-living').addEventListener('click', () => this.toLiving())
    now.selected.follow(() => app.makeRoom())
    app.onAnother = () => this.trackWorld()
    this.acts.off(actsOffBecause(this.link.value, null))
  }

  // --- the host -----------------------------------------------------------------------------

  async go(target: Target, options: GoOptions = {}): Promise<Arrival> {
    const { app } = this
    this.picture.playing?.stop()
    // The card and the bodies that are streamed belong to what the picture goes to.
    if (this.selected.value && !(target.to === 'body' && target.id === this.selected.value.id)) app.deselect()
    const cut = options.cut ?? false
    const ms = options.duration_ms
    switch (target.to) {
      case 'planet': return app.go('planet', cut, ms)
      case 'night_edge': return app.go('terminator', cut, ms)
      case 'place': return app.look(target.cell, cut, ms)
      case 'body': return this.toBody(target.id, target.cell, cut, ms)
      default: {
        const site = this.site(target.to)
        return site === null ? 'nobody' : app.look(site.cell, cut, ms)
      }
    }
  }

  /** Bring the window of bodies over it first, so that the move ends at the body and not at an old count. */
  private async toBody(id: number, cell: number, cut: boolean, ms: number | undefined): Promise<Arrival> {
    const { app } = this
    const who = BigInt(id)
    app.aim(cell)
    if (!(await this.until(() => app.alive(who) === true, app.find(who) ? 2000 : FRAME_WAIT_MS / 4))) {
      try {
        const now = await app.locate(who)
        if (now === null) return 'gone'
        app.window.again()
        app.aim(now)
        await this.until(() => app.alive(who) === true, FRAME_WAIT_MS)
      } catch {
        // The server does not answer: go to where the body was counted.
      }
    }
    const landing = app.toBody(who, { atOnce: cut, durationMs: ms })
    if (landing === null) return 'gone'
    return Promise.race([
      landing.then((how: Landing): Arrival => app.gone(who) ? 'gone' : how),
      this.until(() => app.gone(who), Infinity, landing).then((gone): Arrival | Promise<Arrival> => gone ? 'gone' : landing),
    ])
  }

  /** Wait until `is` holds; false when the time is up or `other` came first. */
  private until(is: () => boolean, ms: number, other: Promise<unknown> | null = null): Promise<boolean> {
    return new Promise((resolve) => {
      const end = performance.now() + ms
      let over = false
      void other?.finally(() => { over = true })
      const look = (): void => {
        if (is()) resolve(true)
        else if (over || performance.now() > end) resolve(false)
        else setTimeout(look, 60)
      }
      look()
    })
  }

  select(id: number | null): void {
    const { app } = this
    if (id === null) {
      app.deselect()
      return
    }
    const who = BigInt(id)
    if (app.select(who)) return
    // Outside of what was counted: the server knows its place.
    void app.locate(who).then(async (cell) => {
      if (cell === null) return
      app.aim(cell)
      if (await this.until(() => app.alive(who) === true, FRAME_WAIT_MS)) app.select(who)
    }, () => {})
  }

  open<N extends SheetName>(name: N, argument: SheetArguments[N]): void {
    const sheet = this.sheets[name]
    if (sheet) {
      this.show({
        name, title: sheet.title, size: sheet.size, place: sheet.place, over: name === 'method',
        mount: (root, frame) => sheet.mount(root, this, argument, frame),
      })
    } else if (name === 'why') {
      this.show({
        name, title: 'Why this body?', size: 32, place: null,
        mount: (root) => {
          root.classList.add('words')
          whySheet(root, this.choice, this.app.census && medianParts(this.app.census))
          return () => {}
        },
      })
    }
  }

  private show(pane: Pane): void {
    this.fade.touch()
    this.sheetFrame.show(pane)
  }

  close(): void {
    this.sheetFrame.close()
  }

  say(sentence: string): void {
    this.app.hud.narration.say(sentence)
  }

  signals(id: number, run: (frame: Signals | null) => void): Stop {
    const { world } = this.app
    let awake = false
    let over = false
    const last: { sound: Packet | null; mind: Packet | null } = { sound: null, mind: null }
    let sent = -1
    const send = (): void => {
      const mind = last.mind?.body
      const sound = last.sound?.body
      // The server answers zeros for a body that is not awake, so nothing is passed on before it says it is.
      if (!awake || over || mind?.channel !== Channel.Predictive || sound?.channel !== Channel.Acoustic) return
      if (Number(mind.organism_id) !== id || Number(sound.organism_id) !== id) return
      const tick = Number(last.mind?.tick ?? 0n)
      if (tick === sent) return
      sent = tick
      run({ tick, id, eye_hexels: mind.eye_hexels, sound: sound.sound_lr, sensed: mind.s_t, predicted: mind.s_hat_t, error: mind.e_t })
    }
    const stream = (channel: Channel, key: 'sound' | 'mind'): PacketStream =>
      new PacketStream({ world: world.id, channel, start: 0, count: 1, organism: id }, (p) => {
        last[key] = p
        send()
      }, () => {})
    const streams = [stream(Channel.Acoustic, 'sound'), stream(Channel.Predictive, 'mind')]
    let timer = 0
    const stop = (): void => {
      over = true
      clearTimeout(timer)
      for (const s of streams) s.close()
    }
    const check = async (): Promise<void> => {
      try {
        await organism(world.id, BigInt(id))
        awake = true
        send()
      } catch (e) {
        if (over) return
        if (e instanceof NotFound) {
          stop()
          run(null)
          return
        }
      }
      if (!over) timer = window.setTimeout(check, 5000)
    }
    void check()
    return stop
  }

  keys(run: (key: string, down: boolean) => boolean): Stop {
    return this.shortcuts.add(run)
  }

  // --- places, acts and keys ----------------------------------------------------------------

  /** What an act or a place opens, with the argument that fits what is selected. */
  private act(name: SheetName): void {
    const id = this.toKeep()
    if (name === 'keep' && id !== null) this.open('keep', { id })
    else this.open(name === 'keep' ? 'collection' : name, null)
  }

  /** What stands under Keep. While something stored is shown, the body to keep is still the living one. */
  private keepSays(): string {
    const id = this.toKeep()
    if (id === null) return this.sheets.collection?.title ?? ''
    return this.app.stage ? `The living one, ${count(id)}` : `Organism ${count(id)}`
  }

  /** The body that Keep is about: the selected one, else the one the picture follows. Null when it is not awake. */
  private toKeep(): number | null {
    if (!this.sheets.keep) return null
    const { app, selected } = this
    if (selected.value) return selected.value.awake ? selected.value.id : null
    return app.followed !== null && !app.gone(app.followed) ? Number(app.followed) : null
  }

  private letters(): void {
    const { shortcuts: keys, app } = this
    const act = (key: string, id: string): void => keys.letter(key, () => { if (this.ready) document.getElementById(id)?.click() })
    act('w', 'act-look')
    act('k', 'act-keep')
    act('a', 'act-ask')
    const room = (key: string, name: SheetName): void => keys.letter(key, () => {
      if (!this.ready || !this.sheets[name]) return
      // One key pressed by accident must not end a watch.
      if (this.picture.readingsHidden) app.hud.narration.speak(WATCHING)
      else this.open(name, null as SheetArguments[typeof name])
    })
    room('t', 'time')
    room('q', 'question')
    room('n', 'log')
    keys.letter('l', () => {
      const id = this.selected.value?.id ?? this.choice?.id
      if (id !== undefined && this.sheets.line && !this.picture.readingsHidden) this.open('line', { id })
    })
    keys.letter('g', () => { if (this.ready) app.hud.places.enter() })
    keys.letter('d', () => { if (this.ready) this.describe() })
    keys.letter('h', () => { if (this.ready) document.body.classList.toggle('hidden') })
    keys.letter('?', () => { if (this.ready) this.help() })
  }

  private help(): void {
    this.show({
      name: 'help', title: 'Keys and picture', size: 32, place: 'help',
      mount: (root) => {
        root.classList.add('words')
        helpSheet(root, this.sheets, this.app, this.shortcuts)
        return () => {}
      },
    })
  }

  private describe(): void {
    const { app } = this
    const planet = app.world.planet.newest
    const view = app.nav?.view
    if (!planet || !view) return
    const close = view.distance < CELL_VIEW_M
    const inView = app.hud.bodies.inView
    const words = describe({
      planet, subsolar: app.subsolar(), radiusM: app.world.radiusM, dir: view.dir, distanceM: view.distance, close,
      tick: app.now.drawn.value,
      bodies: close ? app.cellBodies(view.dir) : app.vitals.held?.living ?? app.census?.population ?? null,
      inView, lamp: app.renderer?.lampOn === true && close, longer: app.renderer?.longer ?? 1,
      moved: app.recorder.moved(inView.map((b) => BigInt(b.id)), 32),
    })
    this.show({
      name: 'description', title: 'What is in the picture', size: 32, place: null,
      mount: (root) => {
        root.classList.add('words')
        root.append(...words.map((w) => make('p', {}, w)))
        app.hud.narration.speak(words.join(' '))
        return () => {}
      },
    })
  }

  private escape(): void {
    const { app } = this
    if (app.guided) app.guided()
    else if (document.body.classList.contains('hidden')) document.body.classList.remove('hidden')
    else if (this.sheetFrame.front) this.sheetFrame.close()
    else if (this.picture.playing) this.picture.playing.stop()
    else if (this.selected.value !== null) {
      app.deselect()
      find('scene').focus({ preventScroll: true })
    }
  }

  private mayFade(): boolean {
    const { app } = this
    return this.ready && this.sheetFrame.front === null && this.selected.value === null && !this.picture.playing
      && (app.nav?.view.distance ?? Infinity) < BODY_VIEW_M
  }

  /** Bring the interface up: the acts first, then the corners. */
  reveal(what: 'acts' | 'all'): void {
    document.body.classList.remove('opening')
    document.body.classList.toggle('acts-only', what === 'acts')
    if (what === 'all') {
      this.ready = true
      this.fade.touch()
      this.app.makeRoom()
    }
  }

  // --- a few times a second -------------------------------------------------------------------

  step(now: number): void {
    if (now - this.lastAt < 250) return
    this.lastAt = now
    this.fade.update(performance.now())
    this.trackWorld()
    this.acts.off(actsOffBecause(this.link.value, this.world.value) ?? (this.picture.readingsHidden ? WATCHING : null))
    this.acts.says('act-keep', this.keepSays())
    this.trackNatural()
    this.trackLink()
    const covered = Math.round(this.app.hud.covered() + this.app.hud.coveredAbove())
    if (covered !== this.covered) this.app.makeRoom()
    this.covered = covered
    // What the opening offered is about its body, and goes with it. When that body is gone the opening offers another.
    const offers = find('offers')
    if (this.ready && offers.firstChild && this.app.followed !== BigInt(this.choice?.id ?? -1)
      && !offers.querySelector('#go-to-another')) offers.replaceChildren()
    if (now - this.listsAt > LISTS_EVERY_MS && !this.app.clock.missing) {
      this.listsAt = now
      void this.lists()
    }
    this.setPlaces()
  }

  /** The link line is only seen. Its loss and its return are also read out, once each. */
  private trackLink(): void {
    const { live, late, paused, text } = this.link.value
    const linked = live || late || paused
    if (this.linked !== null && linked !== this.linked) this.app.hud.narration.speak(linked ? 'The server answers again.' : text)
    if (linked || this.linked !== null) this.linked = linked
  }

  private trackWorld(): void {
    const { clock, vitals, world } = this.app
    const { status } = vitals
    const { head } = clock
    if (!head) return
    const kind = status?.kind ?? (head.prepared ? 'prepared' : world.id === 0 ? 'main' : 'copy')
    this.world.set({ id: world.id, key: status?.world_key ?? null, name: head.name, kind })
    find('prepared').hidden = kind !== 'prepared'
    find('prepared-line').hidden = kind !== 'prepared'
    this.greet()
  }

  /** The first sentence of a visit to a prepared world. */
  private greet(): void {
    const w = this.world.value
    if (this.greeted || !this.ready || w?.kind !== 'prepared') return
    const line = preparedLine(this.prepared?.items ?? [], w.name)
    if (line === null) return
    this.greeted = true
    this.say(line)
  }

  private trackNatural(): void {
    const near = (this.app.nav?.view.distance ?? Infinity) < CELL_VIEW_M && !this.app.stage
    const offer = near ? naturalSpeedOffer(this.picture.held.value, this.speed.value) : null
    this.natural.hidden = offer === null
    if (offer) setText(this.natural, `Play the last ${offer.seconds} s at natural speed`)
  }

  private async lists(): Promise<void> {
    const world = this.app.world.id
    const [looks, prepared] = await Promise.all([ask('GET /api/looks/{world}', { world }), ask('GET /api/prepared')])
    this.looks = looks.ok ? looks.value : null
    this.prepared = prepared.ok ? prepared.value : null
  }

  /** The place of a row of the list now; null when this world has none. */
  site(kind: SiteKind): Site | null {
    const { census, scenes, world } = this.app
    const planet = world.planet.newest
    const { geology } = world
    if (!census || !planet || !geology) return null
    return findSite(kind, { planet, geology, census, scenes, subsolar: this.app.subsolar(), visits: this.looks?.visits ?? null })
  }

  private setPlaces(): void {
    const { census, world } = this.app
    // First, and also while nothing has come from the prepared world.
    const back: PlaceRow[] = world.id === PREPARED_WORLD || this.world.value?.kind === 'prepared'
      ? [{ title: LIVING_WORLD, detail: 'The main world of this server', go: () => this.toLiving() }] : []
    if (!census || !world.planet.newest || !world.surface) {
      if (back.length > 0) this.app.hud.places.set([{ heading: null, rows: back }])
      return
    }
    const awake = (n: number): string => n === 0 ? 'nobody awake here' : `${n.toLocaleString('en')} ${n === 1 ? 'body' : 'bodies'} awake`
    const row = (title: string, to: SiteKind, missing: string, words = ''): PlaceRow => {
      const s = this.site(to)
      if (!s) return { title, detail: missing, go: null }
      const height = `${formatLength(Math.abs(s.depthM))} ${s.depthM >= 0 ? 'down' : 'above the sea'}`
      return { title, detail: `${height}, ${awake(s.bodies)}`, go: () => this.goFrom({ to: 'place', cell: s.cell }, words) }
    }
    const rows: PlaceRow[] = [
      ...back,
      { title: 'Whole planet', detail: awake(this.app.vitals.held?.living ?? census.population), go: () => this.goFrom({ to: 'planet' }) },
      { title: 'The edge of night', detail: `${awake(awakeInTheDark(census, this.app.subsolar()))} on the night side`, go: () => this.goFrom({ to: 'night_edge' }) },
      row('Sunlit water', 'sunlit_water', 'no shallow water in daylight now'),
      row('The vents', 'vents', 'no vent under water now', AT_A_VENT),
      row('The shore', 'shore', 'no shore at this sea level'),
      ...(this.looks ? [row('A place nobody has looked at', 'unseen', 'every populated place has been looked at')] : []),
    ]
    const groups: PlaceGroup[] = [{ heading: null, rows }]
    if (this.prepared) {
      groups.push({
        heading: 'Prepared worlds',
        rows: preparedRows(this.prepared.items).map(({ title, detail, world: w }) => ({ title, detail, go: w && (() => void this.enter(w.name, w.state === 'open')) })),
      })
    }
    this.app.hud.places.set(groups)
  }

  private goFrom(target: Target, words = ''): void {
    this.sheetFrame.closeAll()
    // The list folds away among bodies; the keys of the picture are what is needed next.
    find('scene').focus({ preventScroll: true })
    void this.go(target).then((landing) => { if (landing === 'arrived' && words !== '') this.app.hud.narration.say(words) })
  }

  private toLiving(): void {
    const url = new URL(location.href)
    url.searchParams.delete('world')
    location.assign(url)
  }

  /** Open a prepared world for everybody, then look at it. */
  private async enter(name: string, open: boolean): Promise<void> {
    if (!open) {
      const r = await ask('POST /api/qa/activate/{name}', { name }, {}, { body: { paused: true }, timeoutMs: 120_000 })
      if (!r.ok) {
        this.say(r.text === '' ? 'The server did not open this world.' : r.text)
        return
      }
    }
    const url = new URL(location.href)
    url.searchParams.set('world', String(PREPARED_WORLD))
    location.assign(url)
  }
}
