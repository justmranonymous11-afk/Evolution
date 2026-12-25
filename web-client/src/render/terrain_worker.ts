/// <reference lib="webworker" />
import { Surface } from '../geo/surface'
import { shareNoise } from './noise'
import { growTerrain, type Terrain } from './terrain'

export interface TerrainJob {
  radiusM: number
  elevationM: Float64Array
  precipMmH: Float32Array
  seaLevelM: number
  noise: Uint8Array<ArrayBuffer>
}

self.onmessage = (e: MessageEvent<TerrainJob>): void => {
  const { radiusM, elevationM, precipMmH, seaLevelM, noise } = e.data
  shareNoise(noise)
  const surface = new Surface(radiusM)
  surface.update(elevationM)
  const terrain: Terrain = growTerrain(surface, precipMmH, seaLevelM)
  self.postMessage(terrain, { transfer: [terrain.buffer] })
}
