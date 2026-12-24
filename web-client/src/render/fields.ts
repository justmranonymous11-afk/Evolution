/** Streamed cell fields baked into cube maps, so any shader can read them by direction. */
import { cellGrid } from '../geo/icosphere'
import { kernelWeights } from '../geo/surface'
import { unit, type V3 } from '../geo/vec'
import type { LifeTint } from './tint'
import { balanceClouds, type CloudBalance, cloudFray, cloudLumps, type CloudSamples, frayedTau, spreadOut } from './clouds'
import type { GeologyState, PlanetState, WeatherState } from '../model/types'
import { checkFramebuffer, Program } from './gl'

const SIZE = 96
const MAPS = 7
/** Texels along a face of the painted clouds, 0.35 m each, and their mip levels. */
const CLOUD_SIZE = 384
const CLOUD_LEVELS = 9
/** Changes of optical depth and of wind, m/s, too small to paint the clouds again. */
const CLOUD_STEP = 0.05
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
  /** Kernel at the place where each texel reads its optical depth (`cloudFray`). */
  private frayed: CloudSamples | null = null
  private lumps: { wind: Float32Array; at: Float32Array } | null = null
  private clouds: { tau: Float32Array; wind: Float32Array; balance: CloudBalance } | null = null
  private readonly painter: Program
  private readonly cloudMap: WebGLTexture
  private readonly cloudFaces: WebGLFramebuffer[]
  /** The painted clouds are older than the streamed ones. */
  private stale = true

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl
    const area = new Float32Array(6 * SIZE * SIZE)
    let at = 0
    for (const face of FACES) {
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const s = ((x + 0.5) / SIZE) * 2 - 1
          const t = ((y + 0.5) / SIZE) * 2 - 1
          this.dirs.set(unit(face(s, t)), 3 * at)
          area[at++] = (1 + s * s + t * t) ** -1.5
        }
      }
    }
    this.samples = { ...this.kernels((i) => [this.dirs[3 * i], this.dirs[3 * i + 1], this.dirs[3 * i + 2]], at), area }
    ;({ start: this.start, cell: this.cell, weight: this.weight } = this.samples)
    this.textures = Array.from({ length: MAPS }, () => {
      const t = gl.createTexture()
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, t)
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA16F, SIZE, SIZE)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
      return t
    })
    this.painter = new Program(gl, 'quad.vert', 'clouds.frag')
    this.cloudMap = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.cloudMap)
    gl.texStorage2D(gl.TEXTURE_CUBE_MAP, CLOUD_LEVELS, gl.R16F, CLOUD_SIZE, CLOUD_SIZE)
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    this.cloudFaces = FACES.map((_, i) => {
      const frame = gl.createFramebuffer()
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + i, this.cloudMap, 0)
      checkFramebuffer(gl)
      return frame
    })
  }

  /** `cloudRadiusM` places the cloud pattern; `tint` is null until the organisms are counted. */
  update(planet: PlanetState, geology: GeologyState, weather: WeatherState, tint: LifeTint | null, cloudRadiusM: number): void {
    const f = planet.fields
    const { centre, spread, lift } = this.cloudsFor(f.cloudTau, f.windMs, cloudRadiusM)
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
      (i) => [geology.lavaK[i] / 1000, geology.river[i], geology.ashM[i], f.elevationM[i]],
      (i) => {
        // Carbon with no counted organism has no known colour, so it is left untinted.
        const b = tint?.known[i] ? f.biomass[i] / 1000 : 0
        return tint ? [tint.rgb[3 * i] * b, tint.rgb[3 * i + 1] * b, tint.rgb[3 * i + 2] * b, b] : [0, 0, 0, 0]
      },
      (i) => [centre[i], spread[i], lift[i], Math.log(Math.max(f.cloudTau[i], 1e-3))],
    ]
    layers.forEach((layer, m) => this.bake(m, layer))
  }

  private cloudsFor(tau: Float32Array, wind: Float32Array, radiusM: number): CloudBalance {
    const old = this.clouds
    const near = (a: Float32Array, b: Float32Array, step: number): boolean => a.every((v, i) => Math.abs(v - b[i]) < step)
    if (old && near(old.tau, tau, CLOUD_STEP) && near(old.wind, wind, WIND_STEP)) return old.balance
    const points = this.start.length - 1
    const at = (i: number): V3 => [this.dirs[3 * i] * radiusM, this.dirs[3 * i + 1] * radiusM, this.dirs[3 * i + 2] * radiusM]
    if (!this.lumps || !near(this.lumps.wind, wind, WIND_STEP)) {
      const { geo } = cellGrid()
      const flow = [0, 1, 2].map((d) => Float32Array.from(geo, (g, c) => g.east[d] * wind[2 * c] + g.north[d] * wind[2 * c + 1]))
      const lumps = new Float32Array(points)
      for (let i = 0; i < points; i++) lumps[i] = cloudLumps(at(i), flow.map((f) => spreadOut(this.samples, f, i)) as V3)
      this.lumps = { wind, at: lumps }
    }
    const frayed = (this.frayed ??= this.kernels((i) => unit(cloudFray(at(i))), points))
    const balance = balanceClouds(this.samples, this.lumps.at, frayedTau(frayed, tau), tau, old?.balance)
    this.clouds = { tau, wind, balance }
    this.stale = true
    return balance
  }

  /** The kernel of the cells around each of `count` directions. */
  private kernels(dirAt: (i: number) => V3, count: number): CloudSamples {
    const cells: number[] = []
    const weights: number[] = []
    const start = new Uint32Array(count + 1)
    const home = new Uint16Array(count)
    let hint = 0
    for (let i = 0; i < count; i++) {
      hint = kernelWeights(dirAt(i), hint, cells, weights)
      home[i] = hint
      start[i + 1] = cells.length
    }
    return { home, area: new Float32Array(count).fill(1), start, cell: Uint16Array.from(cells), weight: Float32Array.from(weights) }
  }

  /** Paint the clouds if the streamed depth or wind has changed. The frame block must be up to date. */
  paint(noise: WebGLTexture, fill: () => void): void {
    if (!this.stale) return
    this.stale = false
    const { gl } = this
    const p = this.painter.use()
    p.texture('uNoise', 1, gl.TEXTURE_3D, noise)
    // The map cannot be read while it is painted.
    this.textures.forEach((t, i) => p.texture(`uField${i}`, 3 + i, gl.TEXTURE_CUBE_MAP, t))
    p.texture('uClouds', 3 + MAPS, gl.TEXTURE_CUBE_MAP, null)
    gl.disable(gl.DEPTH_TEST)
    gl.disable(gl.CULL_FACE)
    gl.viewport(0, 0, CLOUD_SIZE, CLOUD_SIZE)
    FACES.forEach((face, i) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.cloudFaces[i])
      const o = face(0, 0)
      const along = (q: V3): V3 => [q[0] - o[0], q[1] - o[1], q[2] - o[2]]
      p.vec3s('uFace[0]', Float32Array.from([...o, ...along(face(1, 0)), ...along(face(0, 1))]))
      fill()
    })
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.cloudMap)
    gl.generateMipmap(gl.TEXTURE_CUBE_MAP)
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
    const { gl } = this
    this.textures.forEach((t, i) => p.texture(`uField${i}`, firstUnit + i, gl.TEXTURE_CUBE_MAP, t))
    p.texture('uClouds', firstUnit + MAPS, gl.TEXTURE_CUBE_MAP, this.cloudMap)
  }
}
