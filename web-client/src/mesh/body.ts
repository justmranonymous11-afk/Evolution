/** Turns a body graph into a GPU-ready skinned mesh. Pure, so the worker and the tests share it. */
import { type BodyGraph, sdf, tightGrid, triangulate } from './hull'

export interface BodyMesh {
  /** `x y z` relative to the graph origin, metres. */
  positions: Float32Array
  /** Outward normal and openness (1 = nothing of the body nearby), as signed bytes. */
  normals: Int8Array
  /** Four node indices per vertex. */
  bones: Uint8Array
  /** Their weights, summing to 255. */
  weights: Uint8Array
  /** Direction along the limb towards its parent node, `x y z 0`; short where limbs meet. */
  limbs: Int8Array
  indices: Uint32Array
}

export const bytesOf = (m: BodyMesh): number =>
  m.positions.byteLength + m.normals.byteLength + m.bones.byteLength + m.weights.byteLength + m.limbs.byteLength + m.indices.byteLength

export function buildBody(g: BodyGraph, res: number): BodyMesh {
  const grid = tightGrid(g, res)
  const hull = triangulate(g, grid)
  const count = hull.vertices.length / 3
  const n = g.parents.length
  const mesh: BodyMesh = {
    positions: Float32Array.from(hull.vertices),
    normals: new Int8Array(4 * count),
    bones: new Uint8Array(4 * count),
    weights: new Uint8Array(4 * count),
    limbs: new Int8Array(4 * count),
    indices: hull.triangles,
  }
  const e = 0.35 * grid.h
  const at = (x: number, y: number, z: number): number => sdf(x, y, z, g, grid.h)
  const share = new Float64Array(n)
  const near = new Float64Array(n)
  const along = new Float64Array(n)

  for (let v = 0; v < count; v++) {
    const [x, y, z] = hull.vertices.subarray(3 * v, 3 * v + 3)
    let nx = at(x + e, y, z) - at(x - e, y, z)
    let ny = at(x, y + e, z) - at(x, y - e, z)
    let nz = at(x, y, z + e) - at(x, y, z - e)
    const l = Math.hypot(nx, ny, nz) || 1
    nx /= l
    ny /= l
    nz /= l
    // Room around the vertex: how far the field has risen a few steps along the normal.
    let open = 1
    for (const step of [0.0015, 0.004, 0.009]) {
      open = Math.min(open, 0.15 + 0.85 * Math.max(0, at(x + nx * step, y + ny * step, z + nz * step) / step))
    }
    mesh.normals.set([nx * 127, ny * 127, nz * 127, open * 127].map(Math.round), 4 * v)

    // Each node limb (its segment to the parent) pulls by how close its surface is.
    let closest = Infinity
    for (let i = 0; i < n; i++) {
      const a = 4 * g.parents[i]
      const b = 4 * i
      const dx = g.nodes[b] - g.nodes[a], dy = g.nodes[b + 1] - g.nodes[a + 1], dz = g.nodes[b + 2] - g.nodes[a + 2]
      const ox = x - g.nodes[a], oy = y - g.nodes[a + 1], oz = z - g.nodes[a + 2]
      const d2 = dx * dx + dy * dy + dz * dz
      const t = d2 > 1e-18 ? Math.min(1, Math.max(0, (ox * dx + oy * dy + oz * dz) / d2)) : 0
      const r = g.nodes[a + 3] * (1 - t) + g.nodes[b + 3] * t
      near[i] = Math.hypot(ox - t * dx, oy - t * dy, oz - t * dz) / r
      along[i] = t
      closest = Math.min(closest, near[i])
    }
    share.fill(0)
    const limb = [0, 0, 0]
    let total = 0
    for (let i = 0; i < n; i++) {
      const w = Math.exp(-(near[i] - closest) / 0.22)
      const a = 4 * g.parents[i]
      const b = 4 * i
      const way = Math.hypot(g.nodes[a] - g.nodes[b], g.nodes[a + 1] - g.nodes[b + 1], g.nodes[a + 2] - g.nodes[b + 2])
      if (way > 1e-9) for (let d = 0; d < 3; d++) limb[d] += (w * (g.nodes[a + d] - g.nodes[b + d])) / way
      total += w
      share[i] += w * along[i]
      share[g.parents[i]] += w * (1 - along[i])
    }
    writeTop4(share, mesh, 4 * v)
    for (let d = 0; d < 3; d++) mesh.limbs[4 * v + d] = Math.round((127 * limb[d]) / total)
  }
  return mesh
}

function writeTop4(share: Float64Array, mesh: BodyMesh, at: number): void {
  let total = 0
  const picked = [0, 0, 0, 0]
  const weight = [0, 0, 0, 0]
  for (let k = 0; k < 4; k++) {
    let best = -1
    for (let i = 0; i < share.length; i++) if (share[i] > 0 && (best < 0 || share[i] > share[best])) best = i
    if (best < 0) break
    picked[k] = best
    weight[k] = share[best]
    total += share[best]
    share[best] = 0
  }
  let rest = 255
  for (let k = 3; k > 0; k--) {
    const w = Math.round((255 * weight[k]) / total)
    mesh.bones[at + k] = picked[k]
    mesh.weights[at + k] = w
    rest -= w
  }
  mesh.bones[at] = picked[0]
  mesh.weights[at] = rest
}
