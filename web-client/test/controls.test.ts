import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { attachControls } from '../src/app/controls'
import { Navigator, type Terrain } from '../src/camera/navigator'
import { pickGround } from '../src/camera/pick'
import { poseOf, toScreen, type View } from '../src/camera/view'
import { scale, unit, type V3 } from '../src/geo/vec'

const [width, height] = [1000, 600]
const BED = -6
const terrain: Terrain = { radiusM: 80, seaLevelM: 0, ground: () => BED }

/** A page without a browser: a canvas that takes events, and a navigator that settles between them. */
function stage() {
  const canvas = Object.assign(new EventTarget(), {
    clientWidth: width, clientHeight: height,
    setPointerCapture: () => {},
    getBoundingClientRect: () => ({ left: 0, top: 0 }),
  })
  const nav = new Navigator(terrain, { dir: unit([0.3, -0.6, 0.4]), height: 0, distance: 340, heading: 0.4, tilt: 0, shift: [0, 0.05] })
  let now = 0
  const settle = (): View => {
    for (let i = 0; i < 300 && nav.moving; i++) nav.update((now += 16))
    return nav.update((now += 16))
  }
  settle()
  const groundAt = (x: number, y: number): V3 | null => pickGround({ view: nav.view, radiusM: 80, width, height }, terrain.ground, x, y)
  const clicks: [number, number][] = []
  attachControls(canvas as unknown as HTMLCanvasElement, {
    navigator: () => nav, groundAt, click: (x, y) => clicks.push([x, y]), hover: () => {}, leave: () => {}, taken: () => false, wake: () => {},
  })
  const send = (type: string, more: object): void => { canvas.dispatchEvent(Object.assign(new Event(type, { cancelable: true }), { button: 0, ...more })) }
  const seen = (at: V3): [number, number] => {
    const s = toScreen(poseOf(nav.view, 80), nav.view.shift, scale(at, 80 + BED), width, height)
    return s.depth > 0 ? [s.x, s.y] : [Infinity, Infinity]
  }
  return { nav, settle, groundAt, clicks, send, seen }
}

describe('hands on the picture', () => {
  beforeAll(() => { vi.stubGlobal('WheelEvent', { DOM_DELTA_LINE: 1, DOM_DELTA_PAGE: 2 }) })
  afterAll(() => { vi.unstubAllGlobals() })

  it('keep a place between two fingers, though one moves before the other, from the planet to the bed', () => {
    const { nav, settle, groundAt, clicks, send, seen } = stage()
    const place = groundAt(560, 330) as V3
    for (let k = 0; k < 12; k++) {
      const finger = (type: string, side: number, apart: number): void =>
        send(type, { pointerId: side, clientX: 560 + (side * apart) / 2, clientY: 330 })
      for (const side of [-1, 1]) finger('pointerdown', side, 120)
      for (const apart of [140, 170, 205, 245]) {
        for (const side of [-1, 1]) finger('pointermove', side, apart)
        settle()
      }
      for (const side of [-1, 1]) finger('pointerup', side, 245)
      settle()
      const [x, y] = seen(place)
      expect(Math.hypot(x - 560, y - 330)).toBeLessThan(2)
    }
    expect(nav.view.distance).toBeLessThan(0.8)
    expect(nav.view.height).toBeCloseTo(BED, 2)
    expect(clicks).toEqual([])
  })

  it('keep the place under a wheel that is held by an unsteady hand', () => {
    const { nav, settle, groundAt, send, seen } = stage()
    const place = groundAt(430, 260) as V3
    // The hand wanders by up to four pixels; what counts is where it first took hold.
    for (let k = 0; nav.view.distance > 0.8; k++) {
      send('wheel', { deltaY: -100, deltaMode: 0, clientX: 430 + (k % 3), clientY: 260 - (k % 4) })
      settle()
      const [x, y] = seen(place)
      expect(Math.hypot(x - 430, y - 260)).toBeLessThan(0.5)
    }
  })

  it('take hold of another place once the pointer has moved on', () => {
    const { nav, settle, groundAt, send, seen } = stage()
    send('wheel', { deltaY: -100, deltaMode: 0, clientX: 430, clientY: 260 })
    settle()
    const place = groundAt(600, 340) as V3
    send('wheel', { deltaY: -100, deltaMode: 0, clientX: 600, clientY: 340 })
    settle()
    expect(nav.grip?.x).toBe(600)
    const [x, y] = seen(place)
    expect(Math.hypot(x - 600, y - 340)).toBeLessThan(0.5)
  })
})
