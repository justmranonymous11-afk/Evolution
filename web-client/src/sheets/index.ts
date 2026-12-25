/** The sheets lane's side of the seam in host.ts: the frame reads `sheets` and calls `start` once. */
import '../sheets.css'
import { people, visits } from '../net/people'
import { records } from '../net/records'
import { collectionSheet } from './collection'
import type { SheetName, Sheets, Start } from './host'
import { keepSheet } from './keep'
import { lineSheet } from './line'
import { logSheet } from './log'
import { countLooks } from './looks'
import { methodSheet } from './method'
import { questionSheet } from './question'
import { watchSheet } from './watch'

const has = (sheet: SheetName): boolean => sheets[sheet] !== undefined

export const sheets: Sheets = {
  method: methodSheet(),
  line: lineSheet(has),
  watch: watchSheet(has),
  keep: keepSheet(has),
  collection: collectionSheet(),
  log: logSheet(has),
  question: questionSheet(has),
}

/** The last tick seen is written down this often, and when the page is left. */
const REMEMBER_EVERY_MS = 10_000

export const start: Start = (host) => {
  let key: string | null = null
  // World numbers are used again after a restart, so nothing that was read about the old one may stay.
  const stopWorld = host.world.follow((world) => {
    if (key !== null && world?.key && world.key !== key) {
      records.forget()
      people.records.forget()
    }
    key = world?.key ?? key
    remember()
  })
  function remember(): void {
    const world = host.world.value
    if (world?.key && world.kind !== 'prepared' && host.tick.value > 0) visits.seen(world.key, host.tick.value)
  }
  // The first tick decides where the visit began, so it is not waited for.
  let begun = false
  const stopTick = host.tick.follow((tick) => {
    if (begun || tick === 0 || !host.world.value?.key) return
    begun = true
    remember()
  })
  const timer = setInterval(remember, REMEMBER_EVERY_MS)
  addEventListener('pagehide', remember)
  const stopLooks = countLooks(host)
  return () => {
    stopWorld()
    stopTick()
    stopLooks()
    clearInterval(timer)
    removeEventListener('pagehide', remember)
  }
}
