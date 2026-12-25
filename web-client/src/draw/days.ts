/** Watches for each day: how many a person could answer, and in how many they saw a body move by itself. */
import { make } from '../hud/dom'

export interface DayCount {
  day: string
  /** `24 Dec`. */
  name: string
  all: number
  moved: number
}

/** Bars from zero; the filled part is what moved, an outline is the rest. Every bar carries both numbers. */
export function dayBars(days: DayCount[], label: string): HTMLElement {
  const most = Math.max(1, ...days.map((d) => d.all))
  return make('div', { class: 'days', role: 'img', 'aria-label': label }, ...days.map((d) => {
    const bar = make('span', { class: 'day-bar' }, make('span', { class: 'day-moved' }))
    bar.style.height = `${(100 * d.all / most).toFixed(2)}%`
    ;(bar.firstElementChild as HTMLElement).style.height = d.all === 0 ? '0' : `${(100 * d.moved / d.all).toFixed(2)}%`
    return make('div', { class: 'day' }, make('span', { class: 'day-value' }, `${d.moved} of ${d.all}`), make('div', { class: 'day-room' }, bar), make('span', { class: 'day-name' }, d.name))
  }))
}
