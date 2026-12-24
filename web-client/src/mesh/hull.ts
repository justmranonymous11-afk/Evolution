/**
 * Welded organism surface: the signed distance field and the marching tetrahedra of
 * `sim-life/src/hull.rs`, with the same operation order. `cubicGrid` reproduces its sampling grid
 * exactly; `tightGrid` keeps the same voxel size and margins but trims the box to the body.
 */

/** Body graph with valid indices: `parent[i] <= i` is not required, but every index is in range. */
export interface BodyGraph {
  /** `x y z radius` per node, metres. */
  nodes: Float64Array
  /** Parent index per node; a root points to itself. */
  parents: Uint8Array
  /** Node index triples of the web membranes. */
  webs: Uint8Array
}

export interface Grid {
  origin: [number, number, number]
  dims: [number, number, number]
  h: number
}

export interface Hull {
  vertices: Float64Array
  triangles: Uint32Array
}

/** Exterior cells kept on every side so the blended surface never touches the grid boundary. */
const MARGIN_CELLS = 9
const GRID_NUDGE = 0.0137

const smin = (a: number, b: number, k: number): number => {
  if (k <= 1e-12) return Math.min(a, b)
  const h = Math.max(k - Math.abs(a - b), 0) / k
  return Math.min(a, b) - h * h * k * 0.25
}

const clamp01 = (t: number): number => (t < 0 ? 0 : t > 1 ? 1 : t)

/** Squared distance from `v` (relative to the segment start) to the segment `e`. */
function segmentD2(ex: number, ey: number, ez: number, vx: number, vy: number, vz: number): number {
  const e2 = ex * ex + ey * ey + ez * ez
  const t = e2 > 1e-18 ? clamp01((ex * vx + ey * vy + ez * vz) / e2) : 0
  const x = ex * t - vx
  const y = ey * t - vy
  const z = ez * t - vz
  return x * x + y * y + z * z
}

function triangleDistance(px: number, py: number, pz: number, n: Float64Array, ia: number, ib: number, ic: number): number {
  const ax = n[ia], ay = n[ia + 1], az = n[ia + 2]
  const bx = n[ib], by = n[ib + 1], bz = n[ib + 2]
  const cx = n[ic], cy = n[ic + 1], cz = n[ic + 2]
  const bax = bx - ax, bay = by - ay, baz = bz - az
  const pax = px - ax, pay = py - ay, paz = pz - az
  const cbx = cx - bx, cby = cy - by, cbz = cz - bz
  const pbx = px - bx, pby = py - by, pbz = pz - bz
  const acx = ax - cx, acy = ay - cy, acz = az - cz
  const pcx = px - cx, pcy = py - cy, pcz = pz - cz
  const nx = bay * acz - baz * acy
  const ny = baz * acx - bax * acz
  const nz = bax * acy - bay * acx
  const side = (ex: number, ey: number, ez: number, qx: number, qy: number, qz: number): boolean =>
    (ey * nz - ez * ny) * qx + (ez * nx - ex * nz) * qy + (ex * ny - ey * nx) * qz >= 0
  let d2: number
  if (side(bax, bay, baz, pax, pay, paz) && side(cbx, cby, cbz, pbx, pby, pbz) && side(acx, acy, acz, pcx, pcy, pcz)) {
    const n2 = nx * nx + ny * ny + nz * nz
    if (n2 > 1e-18) {
      const proj = nx * pax + ny * pay + nz * paz
      d2 = (proj * proj) / n2
    } else {
      d2 = pax * pax + pay * pay + paz * paz
    }
  } else {
    d2 = Math.min(
      Math.min(segmentD2(bax, bay, baz, pax, pay, paz), segmentD2(cbx, cby, cbz, pbx, pby, pbz)),
      segmentD2(acx, acy, acz, pcx, pcy, pcz),
    )
  }
  return Math.sqrt(Math.max(d2, 0))
}

/** Signed distance (negative inside) at a point, for voxel size `h`. */
export function sdf(px: number, py: number, pz: number, g: BodyGraph, h: number): number {
  const n = g.nodes
  const minR = 0.85 * h
  let d = Infinity
  for (let i = 0; i < g.parents.length; i++) {
    const ni = 4 * i
    const ai = 4 * g.parents[i]
    const dx = n[ni] - n[ai], dy = n[ni + 1] - n[ai + 1], dz = n[ni + 2] - n[ai + 2]
    const ox = px - n[ai], oy = py - n[ai + 1], oz = pz - n[ai + 2]
    const axis2 = dx * dx + dy * dy + dz * dz
    const t = axis2 <= 1e-18 ? 0 : clamp01((ox * dx + oy * dy + oz * dz) / axis2)
    const qx = ox - t * dx, qy = oy - t * dy, qz = oz - t * dz
    const ra = Math.max(n[ai + 3], minR)
    const rb = Math.max(n[ni + 3], minR)
    const cap = Math.sqrt(qx * qx + qy * qy + qz * qz) - (ra * (1 - t) + rb * t)
    d = d === Infinity ? cap : smin(d, cap, 0.45 * Math.min(ra, rb))
  }
  for (let w = 0; w < g.webs.length; w += 3) {
    const ia = 4 * g.webs[w], ib = 4 * g.webs[w + 1], ic = 4 * g.webs[w + 2]
    const avg = (n[ia + 3] + n[ib + 3] + n[ic + 3]) / 3
    const web = triangleDistance(px, py, pz, n, ia, ib, ic) - Math.max(0.85 * h, 0.28 * avg)
    d = smin(d, web, 0.35 * Math.max(avg, minR))
  }
  return d
}

function bounds(g: BodyGraph): { low: number[]; high: number[]; span: number } {
  const low = [Infinity, Infinity, Infinity]
  const high = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < g.parents.length; i++) {
    const r = g.nodes[4 * i + 3]
    for (let d = 0; d < 3; d++) {
      low[d] = Math.min(low[d], g.nodes[4 * i + d] - r)
      high[d] = Math.max(high[d], g.nodes[4 * i + d] + r)
    }
  }
  return { low, high, span: Math.max(high[0] - low[0], high[1] - low[1], high[2] - low[2], 1e-5) }
}

const place = (low: number, high: number, n: number, h: number): number =>
  0.5 * (low + high) - 0.5 * (n - 1) * h + GRID_NUDGE * h

/** The `res`³ grid of `hull.rs::triangulate`. */
export function cubicGrid(g: BodyGraph, res: number): Grid {
  const { low, high, span } = bounds(g)
  const h = span / (res - MARGIN_CELLS)
  const at = (d: number): number => place(low[d], high[d], res, h)
  return { origin: [at(0), at(1), at(2)], dims: [res, res, res], h }
}

/** Same voxel size and margin as `cubicGrid`, with each axis only as long as the body needs. */
export function tightGrid(g: BodyGraph, res: number): Grid {
  const { low, high, span } = bounds(g)
  const h = span / (res - MARGIN_CELLS)
  const count = (d: number): number => Math.min(res, Math.ceil((high[d] - low[d]) / h) + MARGIN_CELLS)
  const dims: Grid['dims'] = [count(0), count(1), count(2)]
  const at = (d: number): number => place(low[d], high[d], dims[d], h)
  return { origin: [at(0), at(1), at(2)], dims, h }
}

/** Freudenthal split of a cube into six tetrahedra around the 0-7 diagonal; corner bits are x y z. */
const TETRAHEDRA = [
  [0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
  [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7],
]

export function triangulate(g: BodyGraph, grid: Grid): Hull {
  const [nx, ny, nz] = grid.dims
  const { origin, h } = grid
  const field = new Float64Array(nx * ny * nz)
  for (let z = 0, i = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, i++) {
        field[i] = sdf(origin[0] + x * h, origin[1] + y * h, origin[2] + z * h, g, h)
      }
    }
  }
  const vertices: number[] = []
  const triangles: number[] = []
  // Every tetrahedron edge runs from a lower corner to one of 7 offsets, so (corner, offset) names it.
  const edgeVertex = new Int32Array(field.length * 8).fill(-1)
  const corner = (c: number): number => (c & 1) + nx * ((c >> 1) & 1) + nx * ny * (c >> 2)
  const step = [0, 1, 2, 3, 4, 5, 6, 7].map(corner)
  const axis = (i: number, d: number): number =>
    origin[d] + (d === 0 ? i % nx : d === 1 ? Math.floor(i / nx) % ny : Math.floor(i / (nx * ny))) * h

  const inside = [0, 0, 0, 0]
  const outside = [0, 0, 0, 0]
  let base = 0
  const edge = (p: number, q: number): number => {
    const low = Math.min(p, q)
    const high = Math.max(p, q)
    const a = base + step[low]
    const b = base + step[high]
    const slot = a * 8 + (low ^ high)
    if (edgeVertex[slot] >= 0) return edgeVertex[slot]
    const denom = field[a] - field[b]
    const t = Math.abs(denom) > 1e-18 ? clamp01(field[a] / denom) : 0.5
    const id = vertices.length / 3
    for (let d = 0; d < 3; d++) {
      const pa = axis(a, d)
      vertices.push(pa + t * (axis(b, d) - pa))
    }
    edgeVertex[slot] = id
    return id
  }
  const emit = (a: number, b: number, c: number): void => {
    // Orient away from an interior corner.
    const v = vertices
    const [ia, ib, ic] = [3 * a, 3 * b, 3 * c]
    const ux = v[ib] - v[ia], uy = v[ib + 1] - v[ia + 1], uz = v[ib + 2] - v[ia + 2]
    const wx = v[ic] - v[ia], wy = v[ic + 1] - v[ia + 1], wz = v[ic + 2] - v[ia + 2]
    const p = base + step[inside[0]]
    const s =
      (uy * wz - uz * wy) * (axis(p, 0) - v[ia]) +
      (uz * wx - ux * wz) * (axis(p, 1) - v[ia + 1]) +
      (ux * wy - uy * wx) * (axis(p, 2) - v[ia + 2])
    if (s > 0) triangles.push(a, c, b)
    else triangles.push(a, b, c)
  }

  for (let z = 0; z < nz - 1; z++) {
    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        base = x + nx * y + nx * ny * z
        let negative = 0
        for (let c = 0; c < 8; c++) if (field[base + step[c]] < 0) negative++
        if (negative === 0 || negative === 8) continue
        for (const tet of TETRAHEDRA) {
          let ni = 0
          let no = 0
          for (const c of tet) {
            if (field[base + step[c]] < 0) inside[ni++] = c
            else outside[no++] = c
          }
          if (ni === 1) {
            const a = edge(inside[0], outside[0])
            const b = edge(inside[0], outside[1])
            emit(a, b, edge(inside[0], outside[2]))
          } else if (ni === 3) {
            const a = edge(outside[0], inside[0])
            const b = edge(outside[0], inside[2])
            emit(a, b, edge(outside[0], inside[1]))
          } else if (ni === 2) {
            const a = edge(inside[0], outside[0])
            const b = edge(inside[0], outside[1])
            const c = edge(inside[1], outside[0])
            const d = edge(inside[1], outside[1])
            emit(a, b, c)
            emit(b, d, c)
          }
        }
      }
    }
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}
