/** The instrument panel around the picture. Holds no world state of its own. */
import { formatLength, scaleBar } from '../camera/scale'
import { MAX_DISTANCE, metresPerPixel, MIN_DISTANCE, TAN_HALF_FOV } from '../camera/view'
import type { LinkState } from '../net/stream'
import { clamp } from '../geo/vec'
import { OrganismCard } from './card'
import { count, find, make, Readings } from './dom'

export interface LinkReading {
  state: LinkState
  /** Seconds since the newest frame. */
  age: number
  ticksPerSecond: number
  fault: string | null
}

export interface WorldReading {
  name: string
  tick: number
  population: number | null
  censusTick: number
  link: LinkReading
  seaLevelM: number
}

export interface HereReading {
  meanTemperatureK: number
  /** Set when the view is close enough to speak about one cell. */
  cell: { index: number; temperatureK: number; elevationM: number; windMs: number; currentMs: number; creatures: number | null } | null
}

export interface Place {
  title: string
  detail: string
  go: () => void
}

export interface Actions {
  zoomTo: (distance: number) => void
  toggleTexture: () => boolean
  toggleLamp: () => boolean
  deselect: () => void
}

const celsius = (k: number): string => `${(k - 273.15).toFixed(1)} \u00b0C`
const toSlider = (d: number): number => Math.log(MAX_DISTANCE / d) / Math.log(MAX_DISTANCE / MIN_DISTANCE)
const toDistance = (s: number): number => MAX_DISTANCE * (MIN_DISTANCE / MAX_DISTANCE) ** s

/** Longest scale bar, CSS pixels. */
const BAR_PX = 200

export class Hud {
  readonly card: OrganismCard
  private readonly world = new Readings(find('world-readings'))
  private readonly here = new Readings(find('here-readings'))
  private readonly link = document.querySelector<HTMLElement>('.link') as HTMLElement
  private readonly linkText = find('link-text')
  private readonly bar = find('scale-bar')
  private readonly barLabel = find('scale-label')
  private readonly slider = find<HTMLInputElement>('zoom')
  private readonly places = find('places')
  private readonly placeList = find('place-list')
  private readonly hoverLabel = find('hover')
  private readonly marks = find<SVGSVGElement>('marks')
  private readonly notice = find('notice')
  private readonly noticeText = find('notice-text')
  private readonly noticeList = find('notice-list')
  private readonly lamp = find('toggle-lamp')
  private barMetres = 0

  constructor(actions: Actions) {
    this.card = new OrganismCard(find('card'), actions.deselect)
    this.slider.addEventListener('input', () => actions.zoomTo(toDistance(Number(this.slider.value))))
    for (const [id, toggle] of [['toggle-texture', actions.toggleTexture], ['toggle-lamp', actions.toggleLamp]] as const) {
      const b = find(id)
      b.addEventListener('click', () => b.setAttribute('aria-pressed', String(toggle())))
    }
    // Ladder marks give the height of the picture, which is what the slider changes.
    const marks = find('zoom-marks')
    for (const tall of [100, 10, 1, 0.1, 0.02]) {
      const at = toSlider(tall / (2 * TAN_HALF_FOV))
      const m = make('span', {}, formatLength(tall, 1))
      m.style.left = `${100 * at}%`
      marks.append(m)
    }
  }

  setWorld(r: WorldReading): void {
    this.world.set('World', r.name || null)
    this.world.set('Tick', count(r.tick))
    this.world.set('Population', r.population === null ? 'counting' : count(r.population))
    this.world.set('Sea level', `${r.seaLevelM >= 0 ? '+' : '\u2212'}${Math.abs(r.seaLevelM).toFixed(2)} m`)
    const { state, age, ticksPerSecond: speed, fault } = r.link
    const waiting = state === 'live' && age > 3
    this.link.dataset.link = waiting ? 'waiting' : state
    const text = {
      connecting: 'Connecting',
      lost: 'Connection lost, retrying',
      refused: `Stream refused: ${fault}`,
      live: waiting ? `Connected, last frame ${Math.round(age)} s ago` : `Live${speed > 0 ? `, ${speed < 10 ? speed.toFixed(1) : count(speed)} ticks/s` : ''}`,
    }[state]
    if (this.linkText.textContent !== text) this.linkText.textContent = text
  }

  setHere(h: HereReading): void {
    const c = h.cell
    this.here.set('Mean temperature', c ? null : celsius(h.meanTemperatureK))
    this.here.set('Temperature', c ? celsius(c.temperatureK) : null)
    this.here.set(!c || c.elevationM < 0 ? 'Water depth' : 'Height', c ? formatLength(Math.abs(c.elevationM), 2) : null)
    this.here.set(!c || c.elevationM < 0 ? 'Height' : 'Water depth', null)
    this.here.set('Current', c && c.elevationM < 0 ? `${(100 * c.currentMs).toFixed(0)} cm/s` : null)
    this.here.set('Wind', c && c.elevationM >= 0 ? `${c.windMs.toFixed(1)} m/s` : null)
    this.here.set('Organisms in cell', c && c.creatures !== null ? count(c.creatures) : null)
  }

  /** Called every frame: the bar must match the picture at every zoom. */
  setScale(distance: number, heightPx: number): void {
    const bar = scaleBar(metresPerPixel(distance, heightPx), BAR_PX)
    this.bar.style.width = `${bar.pixels.toFixed(2)}px`
    if (bar.metres !== this.barMetres) {
      this.barMetres = bar.metres
      this.barLabel.textContent = bar.label
    }
    if (document.activeElement !== this.slider || !this.slider.matches(':active')) {
      this.slider.value = String(clamp(toSlider(distance), 0, 1))
    }
    this.slider.setAttribute('aria-valuetext', `picture height ${formatLength(2 * TAN_HALF_FOV * distance)}`)
  }

  setPlaces(places: Place[]): void {
    this.places.hidden = places.length === 0
    this.placeList.replaceChildren(...places.map((p) => {
      const b = make('button', { type: 'button' }, make('b', {}, p.title), make('span', {}, p.detail))
      b.addEventListener('click', p.go)
      return make('li', {}, b)
    }))
  }

  setLamp(on: boolean): void {
    this.lamp.setAttribute('aria-pressed', String(on))
  }

  setHover(text: string | null, x: number, y: number): void {
    this.hoverLabel.hidden = text === null
    if (text === null) return
    if (this.hoverLabel.textContent !== text) this.hoverLabel.textContent = text
    this.hoverLabel.style.transform = `translate(${Math.round(x + 16)}px, ${Math.round(y + 14)}px)`
  }

  /** Ring around the selected body, sized to it; hidden once the body fills the picture. */
  setMark(mark: { x: number; y: number; radius: number } | null, heightPx: number): void {
    if (!mark || mark.radius > 0.2 * heightPx) {
      this.marks.replaceChildren()
      return
    }
    const r = Math.max(mark.radius * 1.15, 9)
    this.marks.innerHTML = `<circle cx="${mark.x.toFixed(1)}" cy="${mark.y.toFixed(1)}" r="${r.toFixed(1)}"/>`
  }

  /** Message over the picture while something is missing; `null` clears it. */
  setNotice(text: string | null, lines: string[] = []): void {
    this.notice.hidden = text === null
    if (text === null) return
    if (this.noticeText.textContent !== text) this.noticeText.textContent = text
    const joined = lines.join('\n')
    if (this.noticeList.dataset.lines === joined) return
    this.noticeList.dataset.lines = joined
    this.noticeList.replaceChildren(...lines.map((l) => make('li', {}, l)))
  }
}
