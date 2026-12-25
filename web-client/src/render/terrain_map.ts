/** The ground finer than a cell (`terrain.ts`) as a cube map, grown again when the land has changed. */
import type { PlanetState } from '../model/types'
import type { GL } from './gl'
import { noiseData } from './noise'
import { TERRAIN_SIZE, type Terrain } from './terrain'
import type { TerrainJob } from './terrain_worker'

const LEVELS = 10
/** Changes too small to grow the land again: elevation and sea level, metres, and rain, decades. */
const STEP_M = 0.05
const RAIN_STEP = 0.3

export class TerrainMap {
  readonly texture: WebGLTexture
  /** The land on the graphics device, or null before the first has arrived. */
  terrain: Terrain | null = null
  /** Increases with every new land. */
  revision = 0
  private readonly gl: GL
  private readonly worker = new Worker(new URL('./terrain_worker.ts', import.meta.url), { type: 'module' })
  private grown: { elevation: Float64Array; rain: Float32Array; sea: number } | null = null
  private busy = false
  private arrived: Terrain | null = null

  constructor(gl: GL) {
    this.gl = gl
    this.texture = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.texture)
    gl.texStorage2D(gl.TEXTURE_CUBE_MAP, LEVELS, gl.RGBA16F, TERRAIN_SIZE, TERRAIN_SIZE)
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    this.worker.onmessage = (e: MessageEvent<Terrain>) => {
      this.busy = false
      this.arrived = e.data
    }
    this.worker.onerror = (e) => { throw new Error(`terrain worker: ${e.message}`) }
  }

  /** New land has arrived and waits to be drawn. */
  get fresh(): boolean {
    return this.arrived !== null
  }

  /** The land belongs to what is streamed. */
  get complete(): boolean {
    return !this.busy && this.arrived === null && this.terrain !== null
  }

  update(planet: PlanetState, radiusM: number): void {
    this.upload()
    if (this.busy) return
    const { elevationM, precipMmH } = planet.fields
    const { grown } = this
    const rain = precipMmH.map((v) => Math.log10(1 + v))
    const near = (a: Float32Array | Float64Array, b: Float32Array | Float64Array, step: number): boolean => a.every((v, i) => Math.abs(v - b[i]) < step)
    if (grown && Math.abs(grown.sea - planet.seaLevelM) < STEP_M && near(grown.elevation, elevationM, STEP_M) && near(grown.rain, rain, RAIN_STEP)) return
    this.grown = { elevation: elevationM.slice(), rain, sea: planet.seaLevelM }
    this.busy = true
    const job: TerrainJob = { radiusM, elevationM, precipMmH, seaLevelM: planet.seaLevelM, noise: noiseData() }
    this.worker.postMessage(job)
  }

  private upload(): void {
    const { gl, arrived } = this
    if (!arrived) return
    this.arrived = null
    this.terrain = arrived
    this.revision++
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.texture)
    const face = arrived.length / 6
    for (let f = 0; f < 6; f++) {
      gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, 0, 0, TERRAIN_SIZE, TERRAIN_SIZE, gl.RGBA, gl.FLOAT, arrived.subarray(f * face, (f + 1) * face))
    }
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP)
  }

  close(): void {
    this.worker.terminate()
  }
}
