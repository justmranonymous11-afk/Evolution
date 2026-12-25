/** Mouse, touch, wheel and keyboard on the picture. */
import type { Grip, Navigator } from '../camera/navigator'
import type { V3 } from '../geo/vec'

export interface ControlHost {
  navigator: () => Navigator | null
  /** Ground direction under a screen point. */
  groundAt: (x: number, y: number) => V3 | null
  click: (x: number, y: number) => void
  hover: (x: number, y: number) => void
  leave: () => void
  /** A guided move takes the first sign of a hand for itself; then nothing else happens. */
  taken: () => boolean
  /** Something moved: draw again. */
  wake: () => void
}

const CLICK_SLOP_PX = 4
/** A hand on the wheel is never quite still: up to here it means the same place. */
const GRIP_SLOP_PX = 6

export function attachControls(canvas: HTMLCanvasElement, host: ControlHost): void {
  const pointers = new Map<number, { x: number; y: number }>()
  let travelled = 0
  let swing = false
  let pinch = 0
  /** Ground between two fingers when they came down: it stays between them. */
  let pinched: V3 | null = null
  const between = (): { x: number; y: number; apart: number } => {
    const [a, b] = [...pointers.values()]
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, apart: Math.hypot(a.x - b.x, a.y - b.y) }
  }
  const takeHold = (): void => {
    pinch = 0
    if (pointers.size !== 2) return
    const { x, y, apart } = between()
    pinch = apart
    pinched = host.groundAt(x, y)
  }

  const at = (e: MouseEvent): { x: number; y: number } => {
    const r = canvas.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top }
  }

  const gripOf = (ground: V3 | null, x: number, y: number): Grip | null =>
    ground && { at: ground, x, y, width: canvas.clientWidth, height: canvas.clientHeight }
  /** The place under the wheel: the one it already holds, so that it is not picked anew at every turn. */
  const gripAt = (nav: Navigator, x: number, y: number): Grip | null => {
    const g = nav.grip
    const same = g && Math.hypot(g.x - x, g.y - y) <= GRIP_SLOP_PX && g.width === canvas.clientWidth && g.height === canvas.clientHeight
    return same ? g : gripOf(host.groundAt(x, y), x, y)
  }

  canvas.addEventListener('contextmenu', (e) => e.preventDefault())
  canvas.addEventListener('pointerdown', (e) => {
    if (host.taken()) return
    canvas.setPointerCapture(e.pointerId)
    pointers.set(e.pointerId, at(e))
    if (pointers.size === 1) {
      travelled = 0
      swing = e.button === 2 || e.button === 1 || e.shiftKey || e.ctrlKey
    }
    takeHold()
    host.leave()
  })
  canvas.addEventListener('pointermove', (e) => {
    const p = at(e)
    const old = pointers.get(e.pointerId)
    if (!old) {
      host.hover(p.x, p.y)
      return
    }
    const dx = p.x - old.x
    const dy = p.y - old.y
    pointers.set(e.pointerId, p)
    travelled += Math.hypot(dx, dy)
    const nav = host.navigator()
    if (!nav || travelled < CLICK_SLOP_PX) return
    if (pointers.size === 2) {
      const { x, y, apart } = between()
      if (pinch > 0 && apart > 0) nav.zoom(pinch / apart, gripOf(pinched, x, y))
      pinch = apart
    } else if (swing) nav.orbit(dx * 0.006, dy * 0.005)
    else nav.pan(dx, dy, canvas.clientHeight)
    host.wake()
  })
  const lift = (e: PointerEvent): void => {
    const known = pointers.delete(e.pointerId)
    takeHold()
    if (!known || e.type === 'pointercancel' || pointers.size > 0 || travelled >= CLICK_SLOP_PX || e.button !== 0) return
    const p = at(e)
    host.click(p.x, p.y)
  }
  canvas.addEventListener('pointerup', lift)
  canvas.addEventListener('pointercancel', lift)
  canvas.addEventListener('pointerleave', () => host.leave())

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault()
    if (host.taken()) return
    const nav = host.navigator()
    if (!nav) return
    const lines = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? 24 : e.deltaMode === WheelEvent.DOM_DELTA_PAGE ? 400 : 1
    const step = Math.max(-240, Math.min(240, e.deltaY * lines))
    const p = at(e)
    if (e.shiftKey) nav.orbit(0, step * 0.0015)
    else nav.zoom(Math.exp(step * (e.ctrlKey ? 0.008 : 0.0016)), gripAt(nav, p.x, p.y))
    host.wake()
  }, { passive: false })

  canvas.addEventListener('keydown', (e) => {
    const nav = host.navigator()
    if (!nav) return
    const h = canvas.clientHeight
    const step = 0.08 * h
    switch (e.key) {
      case 'ArrowLeft': e.shiftKey ? nav.orbit(0.12, 0) : nav.pan(step, 0, h); break
      case 'ArrowRight': e.shiftKey ? nav.orbit(-0.12, 0) : nav.pan(-step, 0, h); break
      case 'ArrowUp': e.shiftKey ? nav.orbit(0, 0.08) : nav.pan(0, step, h); break
      case 'ArrowDown': e.shiftKey ? nav.orbit(0, -0.08) : nav.pan(0, -step, h); break
      case '+': case '=': nav.zoom(0.8, null); break
      case '-': case '_': nav.zoom(1.25, null); break
      default: return
    }
    e.preventDefault()
    host.wake()
  })
}
