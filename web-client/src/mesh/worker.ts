/// <reference lib="webworker" />
import { buildBody } from './body'
import type { BodyGraph } from './hull'

export interface MeshJob {
  job: number
  graph: BodyGraph
  res: number
}

self.onmessage = (e: MessageEvent<MeshJob>): void => {
  const { job, graph, res } = e.data
  const mesh = buildBody(graph, res)
  self.postMessage({ job, mesh }, {
    transfer: [mesh.positions.buffer, mesh.normals.buffer, mesh.bones.buffer, mesh.weights.buffer, mesh.limbs.buffer, mesh.indices.buffer],
  })
}
