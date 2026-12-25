/** Body drawings on the page: computed beside it, in the order they are wanted, and kept. */
import { formatLength, scaleBar } from '../camera/scale'
import { make } from '../hud/dom'
import type { Body } from '../net/contract'
import type { BodyJob, BodyPixels } from './body'

interface Order {
  key: string
  job: BodyJob
  /** Asked again when its turn comes: a drawing that has left the page is not made. */
  wanted: () => boolean
  done: (pixels: BodyPixels) => void
}

const MOST_KEPT = 240

/** One worker, started with the first drawing. */
class Studio {
  private worker: Worker | null = null
  private readonly kept = new Map<string, BodyPixels>()
  private queue: Order[] = []
  private busy: Order | null = null

  draw(order: Order): void {
    const ready = this.kept.get(order.key)
    if (ready) {
      order.done(ready)
      return
    }
    this.queue.push(order)
    this.next()
  }

  private next(): void {
    if (this.busy) return
    let order = this.queue.shift()
    while (order && !order.wanted()) order = this.queue.shift()
    if (!order) return
    const ready = this.kept.get(order.key)
    if (ready) {
      order.done(ready)
      this.next()
      return
    }
    if (!this.worker) {
      this.worker = new Worker(new URL('./body_worker.ts', import.meta.url), { type: 'module' })
      this.worker.onmessage = (e: MessageEvent<{ pixels: BodyPixels }>) => {
        const done = this.busy
        this.busy = null
        if (done) {
          this.keep(done.key, e.data.pixels)
          done.done(e.data.pixels)
        }
        this.next()
      }
      this.worker.onerror = (e) => { throw new Error(`body drawing: ${e.message}`) }
    }
    this.busy = order
    this.worker.postMessage({ job: 0, order: order.job })
  }

  private keep(key: string, pixels: BodyPixels): void {
    this.kept.set(key, pixels)
    for (const old of this.kept.keys()) {
      if (this.kept.size <= MOST_KEPT) break
      this.kept.delete(old)
    }
  }
}
const studio = new Studio()

export interface Portrait {
  root: HTMLCanvasElement
  /** Shows a smaller drawing of the same body and scale, `times` as large, until its own is there. */
  begin(small: HTMLCanvasElement, times: number): void
  /** Draws it at this scale; the old drawing stays until the new one is there. */
  scale(widthMm: number): void
  /** Takes it from the page and gives up a drawing that has not begun. */
  drop(): void
}

/**
 * A drawing `wide` by `high` rem. `key` names the body for good, for example its tick and number.
 * `name` is the accessible name.
 */
export function portrait(key: string, body: Body, pigmentNm: number, wide: number, high: number, name: string): Portrait {
  const root = make('canvas', { class: 'portrait', role: 'img', 'aria-label': name })
  root.style.width = `${wide}rem`
  root.style.height = `${high}rem`
  let wanted = ''
  const size = (): [number, number] => {
    const px = parseFloat(getComputedStyle(document.documentElement).fontSize) * Math.min(3, Math.max(1, devicePixelRatio))
    return [Math.round(wide * px), Math.round(high * px)]
  }
  return {
    root,
    begin(small, times) {
      if (small.dataset.drawn === undefined) return
      ;[root.width, root.height] = size()
      const w = small.width * times
      const h = small.height * times
      root.getContext('2d')?.drawImage(small, (root.width - w) / 2, (root.height - h) / 2, w, h)
    },
    scale(widthMm) {
      const [width, height] = size()
      const job: BodyJob = { body, pigment_nm: pigmentNm, width, height, mm_per_px: widthMm / width }
      const order = `${key}/${width}x${height}/${widthMm}`
      if (order === wanted) return
      wanted = order
      studio.draw({
        key: order, job,
        wanted: () => order === wanted,
        done: (p) => {
          if (order !== wanted) return
          root.width = p.width
          root.height = p.height
          root.getContext('2d')?.putImageData(new ImageData(p.data, p.width, p.height), 0, 0)
          root.dataset.drawn = ''
        },
      })
    },
    drop() {
      wanted = ''
      root.remove()
    },
  }
}

/** The scale bar of drawings that are `widthMm` across `wide` rem; it takes at most the share `most` of that. */
export function scaleBarOf(widthMm: number, wide: number, most = 0.62): HTMLElement {
  const bar = scaleBar(widthMm / 1000 / wide, most * wide)
  const line = make('span', { class: 'bar-line' })
  line.style.width = `${bar.pixels.toFixed(3)}rem`
  return make('p', { class: 'scale-bar', 'aria-label': `Scale of the body pictures: the bar is ${formatLength(bar.metres, 1)} long` }, bar.label, line)
}
