/** Streamed cell fields baked into cube maps, so any shader can read them by direction. */
import { cellGrid } from '../geo/icosphere'
import { kernelWeights } from '../geo/surface'
import { unit, type V3 } from '../geo/vec'
import type { GeologyState, PlanetState, WeatherState } from '../model/types'
import type { Program } from './gl'

const SIZE = 96
const MAPS = 5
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

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl
    const cells: number[] = []
    const weights: number[] = []
    const start = new Uint32Array(6 * SIZE * SIZE + 1)
    let at = 0
    let hint = 0
    for (const face of FACES) {
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const dir = unit(face(((x + 0.5) / SIZE) * 2 - 1, ((y + 0.5) / SIZE) * 2 - 1))
          hint = kernelWeights(dir, hint, cells, weights)
          start[++at] = cells.length
        }
      }
    }
    this.start = start
    this.cell = Uint16Array.from(cells)
    this.weight = Float32Array.from(weights)
    this.textures = Array.from({ length: MAPS }, () => {
      const t = gl.createTexture()
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, t)
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA16F, SIZE, SIZE)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      return t
    })
  }

  update(planet: PlanetState, geology: GeologyState, weather: WeatherState): void {
    const f = planet.fields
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
    ]
    layers.forEach((layer, m) => this.bake(m, layer))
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
