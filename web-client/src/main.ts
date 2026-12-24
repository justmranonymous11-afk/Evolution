import { Observatory } from './app/observatory'
import { find } from './hud/dom'

const query = new URLSearchParams(location.search)
const number = (name: string): number | null => {
  const v = query.get(name)
  return v !== null && Number.isFinite(Number(v)) ? Number(v) : null
}

declare global {
  interface Window {
    /** Handle for scripts such as `scripts/capture.mjs`. */
    observatory?: Observatory
  }
}

try {
  const app = new Observatory(find<HTMLCanvasElement>('scene'), {
    world: number('world') ?? 0,
    pixelRatio: number('pixels'),
    texture: query.get('texture') !== '0',
  })
  window.observatory = app
  if (query.get('hud') === '0') document.body.classList.add('bare')
  app.start()
} catch (e) {
  find('notice-text').textContent = e instanceof Error ? e.message : String(e)
  throw e
}
