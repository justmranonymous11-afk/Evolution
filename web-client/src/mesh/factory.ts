/** Worker pool that builds body meshes, most wanted first. */
import type { BodyMesh } from './body'
import type { BodyGraph } from './hull'
import type { MeshJob } from './worker'

export interface MeshOrder {
  key: string
  graph: BodyGraph
  res: number
  priority: number
}

export class MeshFactory {
  private readonly idle: Worker[] = []
  private readonly waiting = new Map<string, MeshOrder>()
  private readonly running = new Map<number, MeshOrder>()
  private readonly onMesh: (order: MeshOrder, mesh: BodyMesh) => void
  private jobs = 0

  constructor(onMesh: (order: MeshOrder, mesh: BodyMesh) => void) {
    this.onMesh = onMesh
    const size = Math.min(3, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)))
    for (let i = 0; i < size; i++) {
      const w = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
      w.onmessage = (e: MessageEvent<{ job: number; mesh: BodyMesh }>) => {
        const order = this.running.get(e.data.job)
        this.running.delete(e.data.job)
        this.idle.push(w)
        if (order) this.onMesh(order, e.data.mesh)
        this.dispatch()
      }
      w.onerror = (e) => { throw new Error(`mesh worker: ${e.message}`) }
      this.idle.push(w)
    }
  }

  get pending(): number {
    return this.waiting.size + this.running.size
  }

  /** Replace the wish list. Work already running is kept. */
  want(orders: MeshOrder[]): void {
    const busy = new Set([...this.running.values()].map((o) => o.key))
    this.waiting.clear()
    for (const o of orders) if (!busy.has(o.key)) this.waiting.set(o.key, o)
    this.dispatch()
  }

  private dispatch(): void {
    while (this.idle.length > 0 && this.waiting.size > 0) {
      let next: MeshOrder | null = null
      for (const o of this.waiting.values()) if (!next || o.priority > next.priority) next = o
      if (!next) return
      this.waiting.delete(next.key)
      const job: MeshJob = { job: this.jobs++, graph: next.graph, res: next.res }
      this.running.set(job.job, next)
      this.idle.pop()?.postMessage(job)
    }
  }
}
