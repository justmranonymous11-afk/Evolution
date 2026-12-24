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

/** Jobs handed to a worker ahead of time, so it keeps going while the page draws. */
const AHEAD = 6

export class MeshFactory {
  private readonly workers: { worker: Worker; load: number }[] = []
  private readonly waiting = new Map<string, MeshOrder>()
  private readonly running = new Map<number, MeshOrder>()
  private readonly onMesh: (order: MeshOrder, mesh: BodyMesh) => void
  private jobs = 0

  constructor(onMesh: (order: MeshOrder, mesh: BodyMesh) => void) {
    this.onMesh = onMesh
    const size = Math.min(3, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2)))
    for (let i = 0; i < size; i++) {
      const slot = { worker: new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }), load: 0 }
      slot.worker.onmessage = (e: MessageEvent<{ job: number; mesh: BodyMesh }>) => {
        const order = this.running.get(e.data.job)
        this.running.delete(e.data.job)
        slot.load--
        if (order) this.onMesh(order, e.data.mesh)
        this.dispatch()
      }
      slot.worker.onerror = (e) => { throw new Error(`mesh worker: ${e.message}`) }
      this.workers.push(slot)
    }
  }

  close(): void {
    for (const { worker } of this.workers) worker.terminate()
  }

  get pending(): number {
    return this.waiting.size + this.running.size
  }

  /** Replace the wish list. Work already handed out is kept. */
  want(orders: MeshOrder[]): void {
    const busy = new Set([...this.running.values()].map((o) => o.key))
    this.waiting.clear()
    for (const o of orders) if (!busy.has(o.key)) this.waiting.set(o.key, o)
    this.dispatch()
  }

  private dispatch(): void {
    const queue = [...this.waiting.values()].sort((a, b) => a.priority - b.priority)
    for (;;) {
      const slot = this.workers.reduce((a, b) => (b.load < a.load ? b : a))
      const next = slot.load < AHEAD ? queue.pop() : undefined
      if (!next) return
      this.waiting.delete(next.key)
      const job: MeshJob = { job: this.jobs++, graph: next.graph, res: next.res }
      this.running.set(job.job, next)
      slot.load++
      slot.worker.postMessage(job)
    }
  }
}
