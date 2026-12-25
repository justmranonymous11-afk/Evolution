/** The sheets lane's side of the seam in host.ts: the frame reads `sheets` and calls `start` once. */
import type { Sheets, Start } from './host'

export const sheets: Sheets = {}

export const start: Start = () => () => {}
