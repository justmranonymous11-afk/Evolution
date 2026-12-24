/** Organisms near the focus: which to draw, their meshes, poses and per-node state. */
import { cellGrid } from '../geo/icosphere'
import { add, clamp, dot, scale, sub, type V3 } from '../geo/vec'
import { type BodyMesh, bytesOf } from '../mesh/body'
import { MeshFactory, type MeshOrder } from '../mesh/factory'
import { writePose } from '../mesh/pose'
import { TISSUE_COUNT, type Creature, type LifeState } from '../model/types'
import type { Span } from '../model/timeline'
import { nodesAt, placeInCell, type WorldModel } from '../model/world'
import { buffer, type GL, type Program } from './gl'
import { pigmentReflectance } from './spectrum'

const ROWS = 512
const MAX_NODES = 32
const NODE_TEXELS = 6
const ROW_FLOATS = MAX_NODES * NODE_TEXELS * 4
const MESH_BUDGET = 192 * 1024 * 1024
/** Creatures farther than this from the focus are never larger than a pixel. */
const RANGE_M = 16
const RESOLUTIONS = [22, 40, 64]
const MAX_CONTACTS = 4096

interface GpuMesh {
  array: WebGLVertexArrayObject
  buffers: WebGLBuffer[]
  indexCount: number
  vertexCount: number
  bytes: number
  /** Rest nodes the mesh was built from, `x y z r` relative to node 0. */
  rest: Float32Array
  used: number
}

/** A creature as placed in the current picture. */
export interface Placed {
  creature: Creature
  /** Planet-centred root node, metres. */
  root: V3
  /** Current nodes `x y z r` relative to the root, in the axes of its cell. */
  nodes: Float32Array
  /** Bounding sphere, planet-centred. */
  centre: V3
  radius: number
  /** Projected diameter, device pixels. */
  pixels: number
  row: number
  mesh: GpuMesh | null
}

const cellAxes = new Map<number, Float32Array>()
function axesOf(cell: number): Float32Array {
  let m = cellAxes.get(cell)
  if (!m) {
    const f = cellGrid().body[cell]
    m = Float32Array.from([...f.east, ...f.north, ...f.up])
    cellAxes.set(cell, m)
  }
  return m
}

/** Same genome and same grown shape share one mesh; sizes within about 4% count as the same. */
function shapeKey(c: Creature, nodes: Float32Array): string {
  const step = (v: number): number => Math.round(Math.log(Math.max(v, 1e-6)) * 25)
  let key = `${c.genome}/${c.webs.length}`
  for (let i = 0; i < c.parents.length; i++) {
    const p = c.parents[i]
    const limb = Math.hypot(nodes[4 * i] - nodes[4 * p], nodes[4 * i + 1] - nodes[4 * p + 1], nodes[4 * i + 2] - nodes[4 * p + 2])
    key += `/${p}.${step(nodes[4 * i + 3])}.${p === i ? 0 : step(limb)}`
  }
  return key
}

export class Creatures {
  placed: Placed[] = []
  /** Vertices of the body drawn largest, for the on-screen quality check. */
  largestVertexCount = 0
  private readonly gl: GL
  private readonly factory: MeshFactory
  private readonly meshes = new Map<string, GpuMesh>()
  private readonly table: WebGLTexture
  private readonly rows = new Float32Array(ROWS * ROW_FLOATS)
  private readonly contactArray: WebGLVertexArrayObject
  private readonly contactStore: WebGLBuffer
  private readonly contacts = new Float32Array(MAX_CONTACTS * 8)
  private contactCount = 0
  private frame = 0
  private bytes = 0

  constructor(gl: GL) {
    this.gl = gl
    this.factory = new MeshFactory((order, mesh) => this.store(order, mesh))
    this.table = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D, this.table)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, MAX_NODES * NODE_TEXELS, ROWS)
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST)

    this.contactArray = gl.createVertexArray()
    gl.bindVertexArray(this.contactArray)
    buffer(gl, gl.ARRAY_BUFFER, Float32Array.of(-1, -1, 1, -1, -1, 1, 1, 1))
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    this.contactStore = buffer(gl, gl.ARRAY_BUFFER, this.contacts.byteLength, gl.DYNAMIC_DRAW)
    for (const [i, offset] of [[1, 0], [2, 16]]) {
      gl.enableVertexAttribArray(i)
      gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, offset)
      gl.vertexAttribDivisor(i, 1)
    }
    gl.bindVertexArray(null)
  }

  /** Meshes still being built for the current picture. */
  get pending(): number {
    return this.factory.pending
  }

  private store(order: MeshOrder, mesh: BodyMesh): void {
    const { gl } = this
    const array = gl.createVertexArray()
    gl.bindVertexArray(array)
    const buffers = [buffer(gl, gl.ARRAY_BUFFER, mesh.positions as Float32Array<ArrayBuffer>)]
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0)
    buffers.push(buffer(gl, gl.ARRAY_BUFFER, mesh.normals as Int8Array<ArrayBuffer>))
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, 4, gl.BYTE, true, 0, 0)
    buffers.push(buffer(gl, gl.ARRAY_BUFFER, mesh.bones as Uint8Array<ArrayBuffer>))
    gl.enableVertexAttribArray(2)
    gl.vertexAttribIPointer(2, 4, gl.UNSIGNED_BYTE, 0, 0)
    buffers.push(buffer(gl, gl.ARRAY_BUFFER, mesh.weights as Uint8Array<ArrayBuffer>))
    gl.enableVertexAttribArray(3)
    gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, 0, 0)
    buffers.push(buffer(gl, gl.ELEMENT_ARRAY_BUFFER, mesh.indices as Uint32Array<ArrayBuffer>))
    gl.bindVertexArray(null)
    const bytes = bytesOf(mesh)
    this.meshes.set(order.key, {
      array, buffers, bytes,
      rest: Float32Array.from(order.graph.nodes),
      indexCount: mesh.indices.length,
      vertexCount: mesh.positions.length / 3,
      used: this.frame,
    })
    this.bytes += bytes
    this.evict()
  }

  /** Least recently drawn meshes go first once the budget is full. */
  private evict(): void {
    if (this.bytes <= MESH_BUDGET) return
    for (const [key, m] of [...this.meshes].sort((a, b) => a[1].used - b[1].used)) {
      if (this.bytes <= MESH_BUDGET || m.used >= this.frame - 1) return
      for (const b of m.buffers) this.gl.deleteBuffer(b)
      this.gl.deleteVertexArray(m.array)
      this.meshes.delete(key)
      this.bytes -= m.bytes
    }
  }

  update(world: WorldModel, span: Span<LifeState> | null, focus: V3, eye: V3, forward: V3, pixelsPerRadian: number, seaLevelM: number): void {
    this.frame++
    this.placed = []
    const surface = world.surface
    if (!span || !surface) {
      this.factory.want([])
      return
    }
    const ids = span.t < 0.5 ? span.from.creatures : span.to.creatures
    for (const [id, c] of ids) {
      const centreOfCell = scale(cellGrid().body[c.cell].up, surface.radiusM + surface.cellElevation(c.cell))
      const away = sub(centreOfCell, focus)
      if (dot(away, away) > (RANGE_M + 4) ** 2) continue
      const now = nodesAt(span.from.creatures.get(id), span.to.creatures.get(id), span.t)
      if (!now || now.length !== c.nodes.length) continue
      const root = placeInCell(surface, c.cell, now[0], now[1], now[2], seaLevelM)
      const nodes = new Float32Array(now.length)
      const mid: V3 = [0, 0, 0]
      const n = now.length / 4
      for (let i = 0; i < n; i++) {
        for (let d = 0; d < 3; d++) {
          nodes[4 * i + d] = now[4 * i + d] - now[d]
          mid[d] += nodes[4 * i + d] / n
        }
        nodes[4 * i + 3] = now[4 * i + 3]
      }
      let radius = 0
      for (let i = 0; i < n; i++) {
        radius = Math.max(radius, Math.hypot(nodes[4 * i] - mid[0], nodes[4 * i + 1] - mid[1], nodes[4 * i + 2] - mid[2]) + nodes[4 * i + 3])
      }
      const f = cellGrid().body[c.cell]
      const centre = add(root, add(scale(f.east, mid[0]), add(scale(f.north, mid[1]), scale(f.up, mid[2]))))
      const depth = dot(sub(centre, eye), forward)
      const pixels = depth > -radius ? (2 * radius * pixelsPerRadian) / Math.max(depth, radius) : 0
      if (pixels < 1) continue
      this.placed.push({ creature: c, root, nodes, centre, radius, pixels, row: 0, mesh: null })
    }
    this.placed.sort((a, b) => b.pixels - a.pixels)
    this.placed.length = Math.min(this.placed.length, ROWS)
    this.chooseMeshes()
    this.fillRows()
    this.placeContacts(world, eye)
  }

  private chooseMeshes(): void {
    const orders: MeshOrder[] = []
    this.largestVertexCount = 0
    for (const p of this.placed) {
      const shape = shapeKey(p.creature, p.nodes)
      const level = p.pixels > 190 ? 2 : p.pixels > 34 ? 1 : 0
      for (const l of [level, level - 1, level + 1, level - 2, level + 2]) {
        const m = l >= 0 && l < RESOLUTIONS.length ? this.meshes.get(`${shape}@${l}`) : undefined
        if (m) {
          m.used = this.frame
          p.mesh = m
          break
        }
      }
      const key = `${shape}@${level}`
      if (!this.meshes.has(key)) {
        // Order one stand-in level first when nothing can be drawn yet.
        const first = p.mesh === null && level === 2 ? `${shape}@1` : key
        orders.push({
          key: first,
          graph: { nodes: Float64Array.from(p.nodes), parents: p.creature.parents, webs: p.creature.webs },
          res: RESOLUTIONS[first === key ? level : 1],
          priority: p.pixels * (p.mesh ? 0.3 : 1),
        })
      }
      if (p.mesh && this.largestVertexCount === 0) this.largestVertexCount = p.mesh.vertexCount
    }
    this.factory.want(orders)
  }

  private fillRows(): void {
    let row = 0
    for (const p of this.placed) {
      if (!p.mesh) continue
      p.row = row
      const at = row * ROW_FLOATS
      const c = p.creature
      writePose(p.mesh.rest, p.nodes, c.parents, this.rows, at, NODE_TEXELS * 4)
      for (let i = 0; i < c.parents.length; i++) {
        const o = at + i * NODE_TEXELS * 4
        this.rows.set(c.tissue.subarray(TISSUE_COUNT * i, TISSUE_COUNT * (i + 1)), o + 8)
        this.rows.set([c.voltage[i], c.mineral[i], p.nodes[4 * i + 3], c.parents[i]], o + 16)
        this.rows.set(p.nodes.subarray(4 * i, 4 * i + 4), o + 20)
      }
      row++
    }
    if (row === 0) return
    const { gl } = this
    gl.bindTexture(gl.TEXTURE_2D, this.table)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, MAX_NODES * NODE_TEXELS, row, gl.RGBA, gl.FLOAT, this.rows)
  }

  private placeContacts(world: WorldModel, eye: V3): void {
    const surface = world.surface
    this.contactCount = 0
    if (!surface) return
    for (const p of this.placed) {
      if (p.pixels < 8 || !p.mesh) continue
      const f = cellGrid().body[p.creature.cell]
      const rootR = Math.hypot(...p.root)
      const bed = surface.bed(scale(p.root, 1 / rootR), p.creature.cell)
      const rootHeight = rootR - surface.radiusM - bed.height
      for (let i = 0; i < p.creature.parents.length; i++) {
        const r = p.nodes[4 * i + 3]
        const height = rootHeight + p.nodes[4 * i + 2]
        if (height > 0.05 || this.contactCount >= MAX_CONTACTS) continue
        const at = add(p.root, add(scale(f.east, p.nodes[4 * i]), add(scale(f.north, p.nodes[4 * i + 1]), scale(f.up, p.nodes[4 * i + 2]))))
        this.contacts.set([...sub(at, eye), r, ...bed.normal, Math.max(height, 0)], 8 * this.contactCount++)
      }
    }
    if (this.contactCount === 0) return
    const { gl } = this
    gl.bindBuffer(gl.ARRAY_BUFFER, this.contactStore)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.contacts, 0, 8 * this.contactCount)
  }

  drawContacts(): void {
    if (this.contactCount === 0) return
    const { gl } = this
    gl.bindVertexArray(this.contactArray)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.contactCount)
  }

  /** `shaded` adds the material uniforms; the shadow pass only needs geometry. */
  draw(p: Program, eye: V3, starK: number, shaded: boolean): void {
    const { gl } = this
    p.texture('uNodes', 0, gl.TEXTURE_2D, this.table)
    for (const c of this.placed) {
      if (!c.mesh) continue
      const o = c.creature
      p.int('uRow', c.row).mat3('uCellAxes', axesOf(o.cell)).vec3('uRootRel', sub(c.root, eye))
      if (shaded) {
        const pigment = pigmentOf(o.pigmentNm, starK)
        p.int('uNodeCount', o.parents.length)
          .vec3('uSkin', o.skinRgb)
          .vec3('uAbsorb', pigment.map((v) => -Math.log(clamp(v, 0.03, 1))))
          .vec3('uGlow', o.biolumRgb)
          .vec4('uVital', o.gutFill, o.energy, 0, 1)
      }
      gl.bindVertexArray(c.mesh.array)
      gl.drawElements(gl.TRIANGLES, c.mesh.indexCount, gl.UNSIGNED_INT, 0)
    }
  }
}

const pigments = new Map<string, V3>()
export function pigmentOf(nm: number, starK: number): V3 {
  const key = `${nm}/${starK}`
  let v = pigments.get(key)
  if (!v) {
    v = pigmentReflectance(nm, starK)
    pigments.set(key, v)
  }
  return v
}
