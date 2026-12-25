/** The sheets lane's side of the seam in host.ts: the frame reads `sheets` and calls `start` once. */
import '../sheets.css'
import { records } from '../net/records'
import type { SheetName, Sheets, Start } from './host'
import { lineSheet } from './line'
import { methodSheet } from './method'

const has = (sheet: SheetName): boolean => sheets[sheet] !== undefined

export const sheets: Sheets = {
  method: methodSheet(),
  line: lineSheet(has),
}

export const start: Start = (host) => {
  let key: string | null = null
  // World numbers are used again after a restart, so nothing that was read about the old one may stay.
  return host.world.follow((world) => {
    if (key !== null && world?.key && world.key !== key) records.forget()
    key = world?.key ?? key
  })
}
