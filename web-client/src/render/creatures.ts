/** Organisms near the focus: which to draw, their meshes, poses and per-node state. */
import { cellGrid } from '../geo/icosphere'
import { add, clamp, dot, scale, sub, unit, type V3 } from '../geo/vec'
import { type BodyMesh, bytesOf } from '../mesh/body'
import { MeshFactory, type MeshOrder } from '../mesh/factory'
import { grownFrom, writePose } from '../mesh/pose'
import { TISSUE_COUNT, type Creature, type LifeState } from '../model/types'
import type { Span } from '../model/timeline'
import { cellVector, nodesAt, placeBody, type PlacedBody, type WorldModel } from '../model/world'
import { buffer, type GL, type Program } from './gl'
import { TISSUE_COLORS } from './palette'
import { pigmentReflectance } from './spectrum'

const ROWS = 512
const MAX_NODES = 32
const NODE_TEXELS = 5
const ROW_FLOATS = MAX_NODES * NODE_TEXELS * 4
const MESH_BUDGET = 192 * 1024 * 1024
/** Creatures farther than this from the focus are never larger than a pixel. */
const RANGE_M = 16
/** Voxels across a body per level of detail, and the projected size above which each is used. */
const RESOLUTIONS = [15, 24, 40, 64]
const LEVEL_PIXELS = [0, 22, 80, 230]
const MAX_CONTACTS = 4096
/** Fits no body. */
const NO_BODY = Uint8Array.of(255)
const TISSUE_TABLE = Float32Array.from(TISSUE_COLORS.flat())

interface GpuMesh {
  array: WebGLVertexArrayObject
  buffers: WebGLBuffer[]
  indexCount: number
  vertexCount: number
  bytes: number
  /** Rest nodes the mesh was built from, `x y z r` relative to node 0, and their parents. */
  rest: Float32Array
  parents: Uint8Array
  used: number
}

/** A creature as placed in the current picture. */
export interface Placed extends PlacedBody {
  creature: Creature
  /** How far the illustrative terrain has moved the body with the ground under it, metres. */
  rise: number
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
  /** How many of them have a mesh and are drawn. */
  get shown(): number {
    return this.placed.reduce((n, p) => n + (p.mesh ? 1 : 0), 0)
  }

  /** Vertices of the body drawn largest, for the on-screen quality check. */
  largestVertexCount = 0
  private readonly gl: GL
  private readonly factory: MeshFactory
  private readonly meshes = new Map<string, GpuMesh>()
  /** Mesh each body wore in the last picture. */
  private worn = new Map<bigint, string>()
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

  close(): void {
    this.factory.close()
  }

  /** Meshes still being built for the current picture. */
  get pending(): number {
    return this.factory.pending
  }

  /** The last picture had a mesh for every body worth seeing, and fine ones for the large bodies. */
  complete = false

  /** Meshes have arrived since the last picture, so it is out of date. */
  arrived = false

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
    buffers.push(buffer(gl, gl.ARRAY_BUFFER, mesh.limbs as Int8Array<ArrayBuffer>))
    gl.enableVertexAttribArray(4)
    gl.vertexAttribPointer(4, 3, gl.BYTE, true, 4, 0)
    buffers.push(buffer(gl, gl.ELEMENT_ARRAY_BUFFER, mesh.indices as Uint32Array<ArrayBuffer>))
    gl.bindVertexArray(null)
    const bytes = bytesOf(mesh)
    this.meshes.set(order.key, {
      array, buffers, bytes,
      rest: Float32Array.from(order.graph.nodes),
      parents: order.graph.parents,
      indexCount: mesh.indices.length,
      vertexCount: mesh.positions.length / 3,
      used: this.frame,
    })
    this.bytes += bytes
    this.arrived = true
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

  /** `rise`: how much higher than the streamed ground the ground is drawn in a direction. */
  update(
    world: WorldModel, span: Span<LifeState> | null, focus: V3, eye: V3, forward: V3, pixelsPerRadian: number, seaLevelM: number,
    rise: (dir: V3) => number,
  ): void {
    this.frame++
    this.arrived = false
    this.complete = false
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
      const body = placeBody(surface, c.cell, now, seaLevelM)
      const up = unit(body.centre)
      const risen = rise(up)
      body.centre = add(body.centre, scale(up, risen))
      body.root = add(body.root, scale(up, risen))
      const { centre, radius } = body
      const depth = dot(sub(centre, eye), forward)
      const pixels = depth > -radius ? (2 * radius * pixelsPerRadian) / Math.max(depth, radius) : 0
      if (pixels < 1) continue
      this.placed.push({ creature: c, ...body, rise: risen, pixels, row: 0, mesh: null })
    }
    this.placed.sort((a, b) => b.pixels - a.pixels)
    this.placed.length = Math.min(this.placed.length, ROWS)
    this.chooseMeshes()
    this.fillRows()
    this.placeContacts(world, eye)
  }

  private chooseMeshes(): void {
    const orders: MeshOrder[] = []
    const worn = new Map<bigint, string>()
    this.largestVertexCount = 0
    this.complete = true
    for (const p of this.placed) {
      const { id, parents, webs } = p.creature
      const shape = shapeKey(p.creature, p.nodes)
      const level = LEVEL_PIXELS.findLastIndex((least) => p.pixels >= least)
      const key = `${shape}@${level}`
      let found = [level, level - 1, level + 1, level - 2, level + 2, level - 3, level + 3]
        .map((l) => `${shape}@${l}`).find((k) => this.meshes.has(k))
      const fits = found !== undefined
      // Bodies grow many at a time. Until its new mesh is built a body keeps the one it wore, posed by its nodes of now.
      const before = this.worn.get(id)
      if (!fits && before && grownFrom(this.meshes.get(before)?.parents ?? NO_BODY, parents)) found = before
      const mesh = found ? this.meshes.get(found) : undefined
      if (found && mesh) {
        mesh.used = this.frame
        p.mesh = mesh
        worn.set(id, found)
      }
      if (!this.meshes.has(key)) {
        if (p.pixels >= LEVEL_PIXELS[fits ? 2 : 1]) this.complete = false
        // Order a quick stand-in first when nothing can be drawn yet.
        const first = p.mesh === null && level > 1 ? `${shape}@1` : key
        orders.push({
          key: first,
          graph: { nodes: Float64Array.from(p.nodes), parents, webs },
          res: RESOLUTIONS[first === key ? level : 1],
          priority: p.pixels * (fits ? 0.3 : 1),
        })
      }
      if (p.mesh && this.largestVertexCount === 0) this.largestVertexCount = p.mesh.vertexCount
    }
    this.worn = worn
    this.factory.want(orders)
  }

  private fillRows(): void {
    let row = 0
    for (const p of this.placed) {
      if (!p.mesh) continue
      p.row = row
      const at = row * ROW_FLOATS
      const c = p.creature
      writePose(p.mesh.rest, p.nodes, p.mesh.parents, this.rows, at, NODE_TEXELS * 4)
      for (let i = 0; i < c.parents.length; i++) {
        const o = at + i * NODE_TEXELS * 4
        this.rows.set(c.tissue.subarray(TISSUE_COUNT * i, TISSUE_COUNT * (i + 1)), o + 8)
        this.rows.set([c.voltage[i], c.mineral[i], p.nodes[4 * i + 3], 0], o + 16)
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
      const rootR = Math.hypot(...p.root)
      const bed = surface.bed(scale(p.root, 1 / rootR), p.creature.cell)
      const rootHeight = rootR - surface.radiusM - bed.height - p.rise
      for (let i = 0; i < p.creature.parents.length; i++) {
        const r = p.nodes[4 * i + 3]
        const height = rootHeight + p.nodes[4 * i + 2]
        if (height > 0.05 || this.contactCount >= MAX_CONTACTS) continue
        const at = add(p.root, cellVector(p.creature.cell, [p.nodes[4 * i], p.nodes[4 * i + 1], p.nodes[4 * i + 2]]))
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
    if (shaded) p.vec3s('uTissue[0]', TISSUE_TABLE)
    for (const c of this.placed) {
      if (!c.mesh) continue
      const o = c.creature
      p.int('uRow', c.row).mat3('uCellAxes', axesOf(o.cell)).vec3('uRootRel', sub(c.root, eye))
      if (shaded) {
        const pigment = pigmentOf(o.pigmentNm, starK)
        p.vec3('uSkin', o.skinRgb)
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
