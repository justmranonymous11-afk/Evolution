import { Shell } from './app/host'
import { Observatory } from './app/observatory'
import { Opening } from './app/opening'
import { find } from './hud/dom'
import { ask } from './net/api'
import { PREPARED_WORLD } from './net/contract'
import { visits } from './net/people'
import type { SheetArguments, SheetName } from './sheets/host'
import { sheets, start } from './sheets/index'

const query = new URLSearchParams(location.search)
const number = (name: string): number | null => {
  const v = query.get(name)
  return v !== null && Number.isFinite(Number(v)) ? Number(v) : null
}

declare global {
  interface Window {
    /** Handles for scripts such as `scripts/capture.mjs`. */
    observatory?: Observatory
    shell?: Shell
    opening?: Opening
  }
}

/** A later visit begins with what happened meanwhile, when the log answers and the person has not begun with something else. */
async function meanwhile(app: Observatory, shell: Shell): Promise<void> {
  const touches = app.nav?.touches
  if (!(await ask('GET /api/log', {}, { limit: 1 })).ok) return
  const stop = shell.world.follow((world) => {
    // Which visit this is follows from the key of the world.
    if (!world?.key) return
    queueMicrotask(() => stop())
    if (visits.before && app.nav?.touches === touches && !shell.selected.value && !shell.sheetFrame.front) shell.open('log', null)
  })
}

try {
  const world = number('world') ?? 0
  const asked = query.get('opening')
  // Once per browser, for people, and only for a world that lives. `opening` = 1 or 0 decides for a script.
  const first = asked === null ? !Opening.seen && !navigator.webdriver && world !== PREPARED_WORLD : asked !== '0'
  let shell: Shell | null = null
  const app = new Observatory(find<HTMLCanvasElement>('scene'), {
    world,
    pixelRatio: number('pixels'),
    texture: query.get('texture') !== '0',
    opening: first,
  }, {
    close: () => shell?.select(null),
    open: (sheet: SheetName, id: number) => shell?.open(sheet, { id } as SheetArguments[SheetName]),
  })
  shell = new Shell(app, sheets)
  const opening = first && app.renderer ? new Opening(app, shell, sheets) : null
  const frame = shell
  document.body.classList.toggle('opening', opening !== null)
  document.body.classList.toggle('bare', query.get('hud') === '0')
  app.onStep = (now) => {
    frame.step(now)
    if (opening) opening.step(now)
    else if (!frame.ready && app.shownAt !== null) {
      frame.reveal('all')
      if (sheets.log && !navigator.webdriver && world !== PREPARED_WORLD) void meanwhile(app, frame)
    }
  }
  window.observatory = app
  window.shell = shell
  if (opening) window.opening = opening
  start(shell)
  app.start()
} catch (e) {
  find('notice-text').textContent = e instanceof Error ? e.message : String(e)
  throw e
}
