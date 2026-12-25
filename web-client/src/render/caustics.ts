/** The net of light under the waves: the numbers of `caustics.glsl` and what follows from them. */
import { noiseData } from './noise'

/** Under the names they have in `caustics.glsl`. */
export const NET = {
  NET_MESH: 0.16,
  NET_LEAST: 0.15,
  NET_SIZES: 4,
  NET_CELLS: 10,
  NET_BLUR: 0.014,
  NET_THREAD: 0.30,
  NET_BEND: 0.16,
  NET_MEAN: 0.484,
  NET_GAIN: 0.95,
} as const

export const netThread = (away: number): number => 1 / (1 + (away / NET.NET_THREAD) ** 2)

/** Mean and spread of the brightness of the net. */
export function netLight(): { mean: number; spread: number } {
  const data = noiseData()
  let sum = 0
  let square = 0
  const n = data.length / 4
  for (let i = 0; i < n; i++) {
    const v = netThread(data[4 * i + 2] / 255)
    sum += v
    square += v * v
  }
  const mean = sum / n
  // Two sheets that move apart, half of each.
  return { mean, spread: Math.sqrt((square / n - mean * mean) / 2) }
}

/** Width of a mesh and of the softening of its threads at `depth` metres. */
export const netAt = (depth: number): { mesh: number; blur: number } => ({
  mesh: Math.min(Math.max(NET.NET_MESH * depth, NET.NET_LEAST), NET.NET_LEAST * 2 ** (NET.NET_SIZES - 1)),
  blur: NET.NET_BLUR * depth,
})
