/** The sheet behind "?": keys, and how the picture is drawn. */
import type { Keys } from '../hud/keys'
import { button, make } from '../hud/dom'
import { type SheetName, type Sheets, TICKS_PER_SECOND } from '../sheets/host'
import type { Observatory } from './observatory'

const needs = (sheets: Sheets, ...names: SheetName[]): boolean => names.some((n) => sheets[n] !== undefined)

/** Every key that does something now; keys of sheets that do not exist are left out. */
export function keyRows(sheets: Sheets): [string, string][] {
  const rows: [string, string, boolean][] = [
    ['Tab, Shift + Tab', 'step through the bodies in view, nearest first', true],
    ['Enter', 'act on what has the focus', true],
    ['Escape', 'close one level', true],
    ['Arrows', 'move over the ground', true],
    ['Shift + arrows', 'turn and tilt', true],
    ['+ and \u2212', 'change the scale', true],
    ['W', 'look: take a watch', needs(sheets, 'watch')],
    ['K', 'keep the selected body', needs(sheets, 'keep', 'collection')],
    ['A', 'ask', needs(sheets, 'expect', 'what_if')],
    ['L', 'follow the line of the selected body back', needs(sheets, 'line')],
    ['G', 'go to a place', true],
    ['T', 'time', needs(sheets, 'time')],
    ['Q', 'the open question', needs(sheets, 'question')],
    ['N', 'the log', needs(sheets, 'log')],
    ['D', 'describe the picture in words', true],
    ['H', 'hide or show the interface', true],
    ['?', 'this list', true],
  ]
  return rows.filter(([, , there]) => there).map(([key, does]) => [key, does])
}

/** A real button that is on or off, and says which in words. */
function toggle(name: string, id: string, on: boolean, set: (on: boolean) => void): HTMLElement {
  const b = button('', () => {
    on = !on
    set(on)
    show()
  }, { id, class: 'switch' })
  const show = (): void => {
    b.setAttribute('aria-pressed', String(on))
    b.replaceChildren(name, make('span', {}, on ? 'on' : 'off'))
  }
  show()
  return b
}

export function helpSheet(root: HTMLElement, sheets: Sheets, app: Observatory, keys: Keys): void {
  const list = make('dl', { class: 'keys' })
  for (const [key, does] of keyRows(sheets)) list.append(make('div', {}, make('dt', {}, make('kbd', {}, key)), make('dd', {}, does)))
  root.append(
    list,
    toggle('Single letters', 'toggle-letters', keys.lettersOn, (on) => { keys.lettersOn = on }),
    make('p', { class: 'note' }, `One tick is 1/${TICKS_PER_SECOND} of a second in this world.`),
  )
  if (!app.renderer) return
  const { renderer } = app
  root.append(
    make('h3', {}, 'Picture'),
    toggle('Fine texture', 'toggle-texture', app.settings.texture, (on) => {
      app.settings.texture = on
      app.wake()
    }),
    make('p', { class: 'note' }, 'Grain, ripples and small relief are drawn by us. The computed land has one height for each place.'),
    toggle('Lamp', 'toggle-lamp', renderer.lampOn, (on) => {
      app.settings.lamp = on ? 'on' : 'off'
      app.wake()
    }),
    make('p', { class: 'note' }, 'The lamp belongs to the camera and does not touch the world. It comes on by itself in the dark.'),
  )
}
