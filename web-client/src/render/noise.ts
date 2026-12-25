/**
 * Tiling 64³ noise for illustrative fine texture (`noise.glsl`). It is generated once from a fixed
 * seed and never represents data. Channels r and g have a uniform histogram, so a threshold at
 * `1 - f` covers the fraction `f`.
 */
const N = 64

function hash(x: number, y: number, z: number, seed: number): number {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(z, 0x1b873593) ^ seed
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b)
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
  return (h ^ (h >>> 16)) >>> 0
}

/** Periodic gradient noise sampled on the N³ lattice, `period` cells across. */
function gradientNoise(period: number, seed: number, amplitude: number, out: Float32Array): void {
  const grad = new Float32Array(period ** 3 * 3)
  for (let i = 0; i < period ** 3; i++) {
    const h = hash(i % period, Math.floor(i / period) % period, Math.floor(i / (period * period)), seed)
    const z = ((h & 0xffff) / 0xffff) * 2 - 1
    const a = ((h >>> 16) / 0xffff) * Math.PI * 2
    const s = Math.sqrt(1 - z * z)
    grad.set([Math.cos(a) * s, Math.sin(a) * s, z], 3 * i)
  }
  const step = period / N
  const fade = (t: number): number => t * t * t * (t * (t * 6 - 15) + 10)
  const corner = (x: number, y: number, z: number, fx: number, fy: number, fz: number): number => {
    const i = 3 * ((x % period) + period * ((y % period) + period * (z % period)))
    return grad[i] * fx + grad[i + 1] * fy + grad[i + 2] * fz
  }
  let k = 0
  for (let z = 0; z < N; z++) {
    const pz = (z + 0.5) * step
    const iz = Math.floor(pz)
    const fz = pz - iz
    const wz = fade(fz)
    for (let y = 0; y < N; y++) {
      const py = (y + 0.5) * step
      const iy = Math.floor(py)
      const fy = py - iy
      const wy = fade(fy)
      for (let x = 0; x < N; x++) {
        const px = (x + 0.5) * step
        const ix = Math.floor(px)
        const fx = px - ix
        const wx = fade(fx)
        const row = (dy: number, dz: number): number => {
          const a = corner(ix, iy + dy, iz + dz, fx, fy - dy, fz - dz)
          return a + wx * (corner(ix + 1, iy + dy, iz + dz, fx - 1, fy - dy, fz - dz) - a)
        }
        const near = row(0, 0) + wy * (row(1, 0) - row(0, 0))
        const far = row(0, 1) + wy * (row(1, 1) - row(0, 1))
        out[k++] += amplitude * (near + wz * (far - near))
      }
    }
  }
}

function fractal(octaves: [period: number, amplitude: number][], seed: number): Float32Array {
  const out = new Float32Array(N ** 3)
  octaves.forEach(([period, amplitude], i) => gradientNoise(period, seed + 977 * i, amplitude, out))
  return out
}

/** Replace each value by its rank, giving a uniform histogram on 0-1. */
function equalize(v: Float32Array): Float32Array {
  const order = Uint32Array.from(v.keys()).sort((a, b) => v[a] - v[b])
  const out = new Float32Array(v.length)
  order.forEach((at, rank) => { out[at] = rank / (v.length - 1) })
  return out
}

function normalize(v: Float32Array): Float32Array {
  let lo = Infinity
  let hi = -Infinity
  for (const x of v) {
    lo = Math.min(lo, x)
    hi = Math.max(hi, x)
  }
  return v.map((x) => (x - lo) / (hi - lo))
}

/** Distance to the nearest wall of a periodic cell pattern: 0 on a wall, near 1 inside a cell. */
function cellWalls(period: number, seed: number): Float32Array {
  const out = new Float32Array(N ** 3)
  const site = new Float32Array(period ** 3 * 3)
  for (let i = 0; i < period ** 3; i++) {
    const h = hash(i % period, Math.floor(i / period) % period, Math.floor(i / (period * period)), seed)
    site.set([(h & 0x3ff) / 1024, ((h >>> 10) & 0x3ff) / 1024, ((h >>> 20) & 0x3ff) / 1024], 3 * i)
  }
  const step = period / N
  for (let k = 0; k < out.length; k++) {
    const p = [k % N, Math.floor(k / N) % N, Math.floor(k / (N * N))].map((c) => (c + 0.5) * step)
    const c = p.map(Math.floor)
    let first = Infinity
    let second = Infinity
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const w = (v: number): number => (v + period) % period
          const s = 3 * (w(c[0] + dx) + period * (w(c[1] + dy) + period * w(c[2] + dz)))
          const x = c[0] + dx + site[s] - p[0]
          const y = c[1] + dy + site[s + 1] - p[1]
          const z = c[2] + dz + site[s + 2] - p[2]
          const d = Math.sqrt(x * x + y * y + z * z)
          if (d < first) {
            second = first
            first = d
          } else if (d < second) {
            second = d
          }
        }
      }
    }
    out[k] = Math.min(1, (second - first) * 2.2)
  }
  return out
}

let shared: Uint8Array<ArrayBuffer> | null = null

/** The four channels, interleaved, `x` running fastest. */
export function noiseData(): Uint8Array<ArrayBuffer> {
  if (shared) return shared
  const channels = [
    equalize(fractal([[4, 1], [8, 0.55], [16, 0.3]], 1)),
    equalize(fractal([[8, 1], [16, 0.6], [32, 0.35]], 2)),
    cellWalls(10, 3),
    normalize(fractal([[3, 1], [6, 0.45]], 4)),
  ]
  const data = new Uint8Array(N ** 3 * 4)
  channels.forEach((c, k) => c.forEach((v, i) => { data[4 * i + k] = Math.round(v * 255) }))
  return (shared = data)
}

/** Take the noise made in another thread instead of making it again. */
export function shareNoise(data: Uint8Array<ArrayBuffer>): void {
  shared = data
}

/** What the finest level of the texture returns at `x y z` with one repeat every `tile`. */
export function noiseAt(x: number, y: number, z: number, tile: number, channel: number): number {
  const data = noiseData()
  const scale = N / tile
  const px = x * scale - 0.5
  const py = y * scale - 0.5
  const pz = z * scale - 0.5
  const ix = Math.floor(px)
  const iy = Math.floor(py)
  const iz = Math.floor(pz)
  const fx = px - ix
  const fy = py - iy
  const fz = pz - iz
  // N is a power of two, so the mask wraps negative numbers too.
  const m = N - 1
  const x0 = ix & m
  const x1 = (ix + 1) & m
  const y0 = (iy & m) * N
  const y1 = ((iy + 1) & m) * N
  const z0 = (iz & m) * N * N
  const z1 = ((iz + 1) & m) * N * N
  const row = (at: number): number => data[4 * (at + x0) + channel] * (1 - fx) + data[4 * (at + x1) + channel] * fx
  const near = row(y0 + z0) * (1 - fy) + row(y1 + z0) * fy
  const far = row(y0 + z1) * (1 - fy) + row(y1 + z1) * fy
  return (near * (1 - fz) + far * fz) / 255
}

export function noiseTexture(gl: WebGL2RenderingContext): WebGLTexture {
  const data = noiseData()
  const t = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_3D, t)
  gl.texStorage3D(gl.TEXTURE_3D, 7, gl.RGBA8, N, N, N)
  gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, N, N, N, gl.RGBA, gl.UNSIGNED_BYTE, data)
  gl.generateMipmap(gl.TEXTURE_3D)
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  return t
}
