/** Streamed cell fields baked into cube maps, so any shader can read them by direction. */
import { cellGrid } from '../geo/icosphere'
import { kernelWeights } from '../geo/surface'
import { unit, type V3 } from '../geo/vec'
import type { LifeTint } from './tint'
import { balanceClouds, type CloudBalance, cloudLumps, type CloudSamples } from './clouds'
import type { GeologyState, PlanetState, WeatherState } from '../model/types'
import type { Program } from './gl'

const SIZE = 96
const MAPS = 7
/** Changes of optical depth and of wind, m/s, too small to balance the cloud pattern again. */
const CLOUD_STEP = 0.15
const WIND_STEP = 0.5
const FACES: ((s: number, t: number) => V3)[] = [
  (s, t) => [1, -t, -s],
  (s, t) => [-1, -t, s],
  (s, t) => [s, 1, t],
  (s, t) => [s, -1, -t],
  (s, t) => [s, -t, 1],
  (s, t) => [-s, -t, -1],
]

export class FieldMaps {
  private readonly gl: WebGL2RenderingContext
  private readonly textures: WebGLTexture[]
  private readonly start: Uint32Array
  private readonly cell: Uint16Array
  private readonly weight: Float32Array
  /** Unit direction of every texel. */
  private readonly dirs = new Float32Array(3 * 6 * SIZE * SIZE)
  private readonly samples: CloudSamples
  private clouds: { of: { tau: Float32Array; wind: Float32Array }; balance: CloudBalance } | null = null

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl
    const cells: number[] = []
    const weights: number[] = []
    const start = new Uint32Array(6 * SIZE * SIZE + 1)
    const home = new Uint16Array(6 * SIZE * SIZE)
    const area = new Float32Array(6 * SIZE * SIZE)
    let at = 0
    let hint = 0
    for (const face of FACES) {
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const s = ((x + 0.5) / SIZE) * 2 - 1
          const t = ((y + 0.5) / SIZE) * 2 - 1
          const dir = unit(face(s, t))
          hint = kernelWeights(dir, hint, cells, weights)
          this.dirs.set(dir, 3 * at)
          home[at] = hint
          area[at] = (1 + s * s + t * t) ** -1.5
          start[++at] = cells.length
        }
      }
    }
    this.start = start
    this.cell = Uint16Array.from(cells)
    this.weight = Float32Array.from(weights)
    this.samples = { home, area, start, cell: this.cell, weight: this.weight }
    this.textures = Array.from({ length: MAPS }, () => {
      const t = gl.createTexture()
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, t)
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA16F, SIZE, SIZE)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      return t
    })
  }

  /** `cloudRadiusM` places the cloud pattern; `tint` is null until the organisms are counted. */
  update(planet: PlanetState, geology: GeologyState, weather: WeatherState, tint: LifeTint | null, cloudRadiusM: number): void {
    const f = planet.fields
    const { centre, spread, gain } = this.cloudsFor(f.cloudTau, f.windMs, cloudRadiusM)
    const { geo } = cellGrid()
    const wind = (i: number, d: number): number =>
      geo[i].east[d] * f.windMs[2 * i] + geo[i].north[d] * f.windMs[2 * i + 1]
    // Bare surfaces stream an albedo of 0.27 and full sea ice 0.47 (`sim-geo/src/lib.rs::band_albedo`).
    const seaIce = (i: number): number => Math.min(1, Math.max(0, (f.albedo[i] - 0.275) / 0.195))
    const layers: ((i: number) => [number, number, number, number])[] = [
      (i) => [f.temperatureK[i] / 300, f.iceM[i], f.biomass[i] / 1000, f.cloudTau[i]],
      (i) => [geology.continental[i], geology.crustAgeMyr[i] / 100, geology.orogenyM[i] / 10, geology.vent[i]],
      (i) => [wind(i, 0), wind(i, 1), wind(i, 2), weather.waveHeightM[i]],
      (i) => [weather.snowFraction[i], seaIce(i), Math.min(1, Math.log10(1 + f.precipMmH[i]) / 3), geology.lavaFlux[i]],
      (i) => [geology.lavaK[i] / 1000, geology.river[i], geology.ashM[i], weather.humidity[i]],
      (i) => {
        // Carbon with no counted organism has no known colour, so it is left untinted.
        const b = tint?.known[i] ? f.biomass[i] / 1000 : 0
        return tint ? [tint.rgb[3 * i] * b, tint.rgb[3 * i + 1] * b, tint.rgb[3 * i + 2] * b, b] : [0, 0, 0, 0]
      },
      (i) => [centre[i], spread[i], gain[i], 0],
    ]
    layers.forEach((layer, m) => this.bake(m, layer))
  }

  private cloudsFor(tau: Float32Array, wind: Float32Array, radiusM: number): CloudBalance {
    const old = this.clouds
    if (old && old.of.tau.every((v, i) => Math.abs(v - tau[i]) < CLOUD_STEP)
      && old.of.wind.every((v, i) => Math.abs(v - wind[i]) < WIND_STEP)) return old.balance
    const { start, cell, weight, dirs } = this
    const { geo } = cellGrid()
    const lumps = new Float32Array(start.length - 1)
    const streamed = new Float32Array(start.length - 1)
    for (let t = 0; t < lumps.length; t++) {
      const w: V3 = [0, 0, 0]
      for (let k = start[t]; k < start[t + 1]; k++) {
        const c = cell[k]
        streamed[t] += weight[k] * tau[c]
        const u = weight[k] * wind[2 * c]
        const v = weight[k] * wind[2 * c + 1]
        const { east, north } = geo[c]
        for (let d = 0; d < 3; d++) w[d] += east[d] * u + north[d] * v
      }
      lumps[t] = cloudLumps([dirs[3 * t] * radiusM, dirs[3 * t + 1] * radiusM, dirs[3 * t + 2] * radiusM], w)
    }
    this.clouds = { of: { tau, wind }, balance: balanceClouds(this.samples, lumps, streamed, tau.length) }
    return this.clouds.balance
  }

  private bake(map: number, layer: (i: number) => [number, number, number, number]): void {
    const { gl, start, cell, weight } = this
    const n = cellGrid().body.length
    const values = new Float32Array(4 * n)
    for (let i = 0; i < n; i++) values.set(layer(i), 4 * i)
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.textures[map])
    const texels = new Float32Array(SIZE * SIZE * 4)
    for (let face = 0; face < 6; face++) {
      for (let i = 0; i < SIZE * SIZE; i++) {
        const t = face * SIZE * SIZE + i
        let r = 0, g = 0, b = 0, a = 0
        for (let k = start[t]; k < start[t + 1]; k++) {
          const c = 4 * cell[k]
          const w = weight[k]
          r += w * values[c]
          g += w * values[c + 1]
          b += w * values[c + 2]
          a += w * values[c + 3]
        }
        texels[4 * i] = r
        texels[4 * i + 1] = g
        texels[4 * i + 2] = b
        texels[4 * i + 3] = a
      }
      gl.texSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, 0, 0, SIZE, SIZE, gl.RGBA, gl.FLOAT, texels)
    }
  }

  bind(p: Program, firstUnit: number): void {
    this.textures.forEach((t, i) => p.texture(`uField${i}`, firstUnit + i, this.gl.TEXTURE_CUBE_MAP, t))
  }
}
