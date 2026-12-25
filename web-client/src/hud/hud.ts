/** The instrument panel around the picture. Holds no world state of its own. */
import { formatLength, type ScaleBar, scaleBar } from '../camera/scale'
import { MAX_DISTANCE, metresPerPixel, MIN_DISTANCE, TAN_HALF_FOV } from '../camera/view'
import { clamp } from '../geo/vec'
import { atCap } from '../net/contract'
import { BodyButtons } from './bodies'
import { type CardHost, OrganismCard } from './card'
import { count, find, make, Readings, setText } from './dom'
import type { Lamp } from './link'
import { Narration } from './narration'
import { PlaceList } from './places'

export interface WorldReading {
  name: string
  /** Tick of the picture on screen. */
  tick: number
  /** Null until a source has answered. */
  living: number | null
  dormant: number | null
  /** Tick at which they were counted. */
  countedAt: number
  caps: { living: number; dormant: number } | null
}

export interface Actions {
  zoomTo: (distance: number) => void
  choose: (id: number) => void
  card: CardHost
}

export const AT_CAP = 'This is the most the computer can hold at once.'
/** What stands under a count at the limit of the computer, or just below it. */
export const capWords = (n: number, cap: number): string | null =>
  n >= cap ? AT_CAP : atCap(n, cap) ? `The computer can hold ${count(cap)} at once.` : null

const toSlider = (d: number): number => Math.log(MAX_DISTANCE / d) / Math.log(MAX_DISTANCE / MIN_DISTANCE)
const toDistance = (s: number): number => MAX_DISTANCE * (MIN_DISTANCE / MAX_DISTANCE) ** s

/** Longest scale bar as a share of the picture's height: at the night edge 50 m, beside a body 5 cm. */
const BAR_SHARE = 0.46

export class Hud {
  readonly card: OrganismCard
  readonly narration = new Narration()
  readonly places = new PlaceList()
  readonly bodies: BodyButtons
  /** The bar on screen, for the text of what is in view. */
  bar: ScaleBar | null = null
  private readonly narrow = matchMedia('(max-width: 56em)')
  private readonly world = new Readings(find('world-readings'))
  private readonly link = document.querySelector<HTMLElement>('.link') as HTMLElement
  private readonly linkText = find('link-text')
  private readonly scale = find('scale')
  private readonly barLine = find('scale-bar')
  private readonly barLabel = find('scale-label')
  private readonly slider = find<HTMLInputElement>('zoom')
  private readonly hoverLabel = find('hover')
  private readonly marks = find<SVGSVGElement>('marks')
  private readonly notice = find('notice')
  private readonly noticeText = find('notice-text')
  private readonly noticeList = find('notice-list')
  private near: boolean | null = null

  constructor(actions: Actions) {
    this.card = new OrganismCard(find('card'), actions.card)
    this.bodies = new BodyButtons(actions.choose)
    this.slider.addEventListener('input', () => actions.zoomTo(toDistance(Number(this.slider.value))))
    // Ladder marks give the height of the picture, which is what the slider changes.
    const marks = find('zoom-marks')
    for (const tall of [100, 10, 1, 0.1, 0.02]) {
      const m = make('span', {}, formatLength(tall, 1))
      m.style.left = `${100 * toSlider(tall / (2 * TAN_HALF_FOV))}%`
      marks.append(m)
    }
  }

  setWorld(r: WorldReading): void {
    const at = r.countedAt
    const full = (n: number, cap: number | undefined): string | null => cap === undefined ? null : capWords(n, cap)
    this.world.set('Tick', count(r.tick), { key: 'tick', tick: r.tick })
    this.world.set('Living', r.living === null ? null : count(r.living), { key: 'living', tick: at },
      r.living === null ? null : full(r.living, r.caps?.living))
    this.world.set('Dormant', r.dormant === null ? null : count(r.dormant), { key: 'dormant', tick: at },
      r.dormant === null ? null : full(r.dormant, r.caps?.dormant))
  }

  setLink(lamp: Lamp, text: string): void {
    this.link.dataset.link = lamp
    setText(this.linkText, text)
  }

  /** CSS pixels at the right edge of the picture that a sheet or the card covers. */
  covered(): number {
    const panel = document.querySelector('.sheet:not(.sheet-band):not([hidden])') ?? document.querySelector('#card:not([hidden])')
    const box = panel?.getBoundingClientRect()
    return box && box.width > 0 ? Math.max(0, innerWidth - box.left) : 0
  }

  /** CSS pixels at the top of the picture that a sheet over its whole width covers, when it leaves room below. */
  coveredAbove(): number {
    const box = document.querySelector('.sheet:not(.sheet-band):not([hidden])')?.getBoundingClientRect()
    return box && box.width > 0.7 * innerWidth && box.top < 0.1 * innerHeight && box.bottom < 0.7 * innerHeight ? box.bottom : 0
  }

  /** Called every frame: the bar must match the picture at every zoom. */
  setScale(distance: number, heightPx: number): void {
    const bar = scaleBar(metresPerPixel(distance, heightPx), Math.min(BAR_SHARE * heightPx, 0.3 * innerWidth))
    this.barLine.style.width = `${bar.pixels.toFixed(2)}px`
    if (bar.metres !== this.bar?.metres) {
      setText(this.barLabel, bar.label)
      this.scale.setAttribute('aria-label', `Scale bar: ${bar.label}`)
    }
    this.bar = bar
    if (document.activeElement !== this.slider || !this.slider.matches(':active')) {
      this.slider.value = String(clamp(toSlider(distance), 0, 1))
    }
    this.slider.setAttribute('aria-valuetext', `picture height ${formatLength(2 * TAN_HALF_FOV * distance)}`)
  }

  /** Close to bodies the list folds away so it covers none of them; a click opens it again. */
  setNear(near: boolean): void {
    // In a narrow window the list has no room beside the sentence.
    const folded = near || this.narrow.matches
    if (folded === this.near) return
    this.near = folded
    this.places.folded = folded
  }

  /** A place was chosen. Where the list covers the picture it goes, also when it was opened by hand. */
  leavePlaces(): void {
    if (this.near) this.places.folded = true
  }

  setHover(text: string | null, x: number, y: number): void {
    this.hoverLabel.hidden = text === null
    if (text === null) return
    setText(this.hoverLabel, text)
    this.hoverLabel.style.transform = `translate(${Math.round(x + 16)}px, ${Math.round(y + 14)}px)`
  }

  /**
   * Ring around the body that the card or the words are about, sized to it. Hidden once the body fills the
   * picture; `needed`: without it nobody can tell which one is meant, so it goes only when it would not fit.
   */
  setMark(mark: { x: number; y: number; radius: number } | null, heightPx: number, needed = false): void {
    if (!mark || mark.radius > (needed ? 0.4 : 0.2) * heightPx) {
      if (this.marks.firstChild) this.marks.replaceChildren()
      return
    }
    const r = Math.max(mark.radius * 1.15, 9)
    this.marks.innerHTML = `<circle cx="${mark.x.toFixed(1)}" cy="${mark.y.toFixed(1)}" r="${r.toFixed(1)}"/>`
  }

  /** Message over the picture while something is missing; `null` clears it. */
  setNotice(text: string | null, lines: string[] = []): void {
    if (this.notice.hidden !== (text === null)) this.notice.hidden = text === null
    if (text === null) return
    setText(this.noticeText, text)
    const joined = lines.join('\n')
    if (this.noticeList.dataset.lines === joined) return
    this.noticeList.dataset.lines = joined
    this.noticeList.replaceChildren(...lines.map((l) => make('li', {}, l)))
  }
}
