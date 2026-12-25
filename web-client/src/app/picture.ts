/** What the sheets may do with the picture: follow, lock, show something stored, compare, play again. */
import { find, setText } from '../hud/dom'
import type { V3 } from '../geo/vec'
import { Renderer } from '../render/renderer'
import {
  type CameraLock, CUTS_PER_S, type Picture, type Playback, type Reading, recordingLabel, type Span, type Stop,
  type StoredBody, type StoredGlobe, type TwinView,
} from '../sheets/host'
import type { Observatory, Stage } from './observatory'
import { storedCreature, withBody, withGlobe, withLife } from './stand_in'

const WIPE_MS = 600

export class LivePicture implements Picture {
  readonly tick: Reading<number>
  readonly held: Reading<Span | null>
  /** The recording that is being played. */
  playing: Playback | null = null
  private readonly app: Observatory
  private readonly border = find('border')
  private readonly label = find('border-label')
  private hiding = 0

  constructor(app: Observatory) {
    this.app = app
    this.tick = app.now.drawn
    this.held = app.recorder.held
  }

  get drawn(): boolean {
    return this.app.renderer !== null
  }

  /** Draw `stage` in place of the living world, in a double frame with its label. */
  private show(stage: Stage | null): void {
    this.app.stage = stage
    this.border.hidden = stage === null
    setText(this.label, stage?.label ?? '')
    this.app.wake()
  }

  follow(id: number): Stop {
    const who = BigInt(id)
    if (!this.app.shows(who)) void this.app.toBody(who)
    return this.app.follow(who)
  }

  lock(id: number): CameraLock | null {
    const { app } = this
    const { nav, world } = app
    const c = app.find(BigInt(id))
    if (!nav || !c || !world.surface || nav.locked || !app.shows(BigInt(id))) return null
    const at: V3 = [c.nodes[0], c.nodes[1], c.nodes[2]]
    const bed = world.surface.cellElevation(c.cell)
    nav.locked = true
    let next: StoredBody | null = null
    let timer = 0
    const draw = (): void => {
      timer = 0
      if (!next) return
      const b = next
      next = null
      const body = storedCreature(b, c.cell, at)
      if (body) {
        // An ancestor may reach farther down than the body whose place it takes.
        let low = Infinity
        for (let i = 0; i < body.nodes.length; i += 4) low = Math.min(low, body.nodes[i + 2] - body.nodes[i + 3])
        for (let i = 2; i < body.nodes.length; i += 4) body.nodes[i] += Math.max(0, bed - low)
      }
      this.show({ world: withBody(world, b.tick, body), label: b.label })
      timer = window.setTimeout(draw, 1000 / CUTS_PER_S)
    }
    const stop = (): void => {
      clearTimeout(timer)
      timer = 0
      next = null
      this.show(null)
    }
    return {
      cut: (frame) => {
        next = frame
        if (timer === 0) draw()
      },
      live: stop,
      release: () => {
        stop()
        nav.locked = false
      },
    }
  }

  showGlobe(globe: StoredGlobe): Stop {
    const world = withGlobe(this.app.world, globe.frame)
    if (!world || !this.drawn) return () => {}
    const stage: Stage = { world, label: globe.label }
    this.show(stage)
    return () => { if (this.app.stage === stage) this.show(null) }
  }

  compare(left: StoredGlobe, right: StoredGlobe): TwinView | null {
    const { app } = this
    if (left.frame.tick !== right.frame.tick || !this.drawn) return null
    const worlds = [withGlobe(app.world, left.frame), withGlobe(app.world, right.frame)]
    const [a, b] = worlds
    if (!a || !b) return null
    const canvas = find<HTMLCanvasElement>('beside')
    canvas.hidden = false
    canvas.style.transition = ''
    canvas.style.clipPath = 'inset(0)'
    // A planet of its own for each side: the renderer keeps the fields of one tick.
    const beside = new Renderer(canvas)
    const stage: Stage = { world: b, label: left.label }
    this.show(stage)
    const before = app.onDrawn
    app.onDrawn = (view) => {
      before(view)
      beside.render(a, view, { seaLevelM: left.frame.sea_level_m, subsolar: app.subsolar(), seconds: 0, counted: null }, app.settings, performance.now())
    }
    let open = true
    return {
      wipe: (to) => {
        canvas.style.transition = app.reducedMotion ? '' : `clip-path ${WIPE_MS}ms ease-in-out`
        canvas.style.clipPath = to === 'left' ? 'inset(0)' : 'inset(0 0 0 100%)'
        stage.label = to === 'left' ? left.label : right.label
        setText(this.label, stage.label)
      },
      release: () => {
        if (!open) return
        open = false
        app.onDrawn = before
        beside.close()
        canvas.hidden = true
        canvas.replaceWith(canvas.cloneNode())
        if (app.stage === stage) this.show(null)
      },
    }
  }

  play(span: Span): Playback | null {
    const { app } = this
    const recording = this.drawn ? app.recorder.cut(span) : null
    if (!recording) return null
    this.playing?.stop()
    const stage: Stage = { world: withLife(app.world, recording), label: recordingLabel(span) }
    this.show(stage)
    this.playing = recording
    recording.ended = () => {
      if (app.stage === stage) this.show(null)
      if (this.playing === recording) this.playing = null
    }
    return recording
  }

  /** A person is watching and must not be told what the instruments say. */
  get readingsHidden(): boolean {
    return this.hiding > 0
  }

  hideReadings(): Stop {
    this.hiding++
    document.body.classList.add('numbers-off')
    let open = true
    return () => {
      if (!open) return
      open = false
      if (--this.hiding === 0) document.body.classList.remove('numbers-off')
    }
  }
}
