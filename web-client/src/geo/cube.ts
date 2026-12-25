/** The grid of a cube map: six faces in WebGL order, `s` and `t` from -1 to 1 along rows and columns. */
import { unit, type V3 } from './vec'

export const FACES: ((s: number, t: number) => V3)[] = [
  (s, t) => [1, -t, -s],
  (s, t) => [-1, -t, s],
  (s, t) => [s, 1, t],
  (s, t) => [s, -1, -t],
  (s, t) => [s, -t, 1],
  (s, t) => [-s, -t, -1],
]

/** Middle of a texel as `s` or `t`. Texels past the edge of a face continue its grid. */
const middle = (i: number, size: number): number => ((i + 0.5) / size) * 2 - 1

/** Unit directions of every texel, `x y z` each. */
export function cubeDirections(size: number): Float32Array {
  const out = new Float32Array(3 * 6 * size * size)
  let at = 0
  for (const face of FACES) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++, at += 3) out.set(unit(face(middle(x, size), middle(y, size))), at)
    }
  }
  return out
}

/** Face, `s` and `t` of a direction. */
function onFace([x, y, z]: V3): [number, number, number] {
  const ax = Math.abs(x)
  const ay = Math.abs(y)
  const az = Math.abs(z)
  if (ax >= ay && ax >= az) return x > 0 ? [0, -z / ax, -y / ax] : [1, z / ax, -y / ax]
  if (ay >= az) return y > 0 ? [2, x / ay, z / ay] : [3, x / ay, -z / ay]
  return z > 0 ? [4, x / az, -y / az] : [5, -x / az, -y / az]
}

/** Index of the texel that holds `d`. */
export function cubeTexel(d: V3, size: number): number {
  const [face, s, t] = onFace(d)
  const at = (v: number): number => Math.min(size - 1, Math.floor(((v + 1) / 2) * size))
  return (face * size + at(t)) * size + at(s)
}

/** The four texels around `d` on its face, and the share of each in a value read between them. */
export function cubeBetween(d: V3, size: number): [number, number][] {
  const [face, s, t] = onFace(d)
  const x = ((s + 1) / 2) * size - 0.5
  const y = ((t + 1) / 2) * size - 0.5
  const near = (v: number): number => Math.min(size - 1, Math.max(0, v))
  const x0 = Math.floor(x)
  const y0 = Math.floor(y)
  const u = x - x0
  const v = y - y0
  const at = (dx: number, dy: number): number => (face * size + near(y0 + dy)) * size + near(x0 + dx)
  return [[at(0, 0), (1 - u) * (1 - v)], [at(1, 0), u * (1 - v)], [at(0, 1), (1 - u) * v], [at(1, 1), u * v]]
}

/** The texel `dx dy` away from texel `i`, across the edges of the faces. */
export function cubeNeighbor(i: number, dx: number, dy: number, size: number): number {
  const x = (i % size) + dx
  const y = (Math.floor(i / size) % size) + dy
  if (x >= 0 && y >= 0 && x < size && y < size) return i + dx + dy * size
  return cubeTexel(FACES[Math.floor(i / (size * size))](middle(x, size), middle(y, size)), size)
}
