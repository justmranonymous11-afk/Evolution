/** Planet mesh for orbit, with the illustrative terrain on it, and a finer bed around the focus for close range. */
import { cubeTexel } from '../geo/cube'
import { icosphere } from '../geo/icosphere'
import type { Surface } from '../geo/surface'
import { add, length, scale, sub, unit, type V3 } from '../geo/vec'
import { compass } from '../camera/view'
import { buffer, type GL, type Program } from './gl'
import { TERRAIN_SIZE, type Terrain } from './terrain'

const PLANET_LEVEL = 7
const RINGS = 150
const SECTORS = 168
/** Extent of the close-range bed, metres along the ground. */
const PATCH_RADIUS_M = 34
const PATCH_INNER_M = 0.05
/** The bed is rebuilt when the focus has moved this far from its centre. */
const PATCH_STEP_M = 1.2
export const PATCH_VIEW_M = 48

class Shell {
  readonly array: WebGLVertexArrayObject
  readonly vertices: Float32Array
  anchor: V3 = [0, 0, 0]
  revision = -1
  private readonly count: number
  private readonly gl: GL
  private readonly store: WebGLBuffer
  private readonly lift: WebGLBuffer

  constructor(gl: GL, vertexCount: number, indices: Uint32Array) {
    this.gl = gl
    this.count = indices.length
    this.vertices = new Float32Array(6 * vertexCount)
    this.array = gl.createVertexArray()
    gl.bindVertexArray(this.array)
    this.store = buffer(gl, gl.ARRAY_BUFFER, this.vertices.byteLength, gl.DYNAMIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0)
    gl.enableVertexAttribArray(1)
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12)
    this.lift = buffer(gl, gl.ARRAY_BUFFER, 4 * vertexCount, gl.STATIC_DRAW)
    gl.enableVertexAttribArray(2)
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 4, 0)
    buffer(gl, gl.ELEMENT_ARRAY_BUFFER, indices)
    gl.bindVertexArray(null)
  }

  upload(): void {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.store)
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.vertices)
  }

  /** Height the terrain adds to each vertex, metres. */
  raise(lift: Float32Array): void {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.lift)
    this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, lift)
  }

  draw(p: Program, eye: V3): void {
    p.vec3('uAnchorRel', sub(this.anchor, eye))
    this.gl.bindVertexArray(this.array)
    this.gl.drawElements(this.gl.TRIANGLES, this.count, this.gl.UNSIGNED_INT, 0)
  }
}

export class Ground {
  private readonly directions: Float64Array
  private readonly planet: Shell
  private readonly patch: Shell
  private patchDir: V3 = [0, 0, 0]

  constructor(gl: GL) {
    const mesh = icosphere(PLANET_LEVEL)
    this.directions = mesh.pos
    this.planet = new Shell(gl, mesh.pos.length / 3, mesh.faces)
    const index: number[] = []
    for (let s = 0; s < SECTORS; s++) index.push(0, 1 + s, 1 + ((s + 1) % SECTORS))
    for (let r = 0; r < RINGS - 1; r++) {
      for (let s = 0; s < SECTORS; s++) {
        const a = 1 + r * SECTORS + s
        const b = 1 + r * SECTORS + ((s + 1) % SECTORS)
        index.push(a, a + SECTORS, b, b, a + SECTORS, b + SECTORS)
      }
    }
    this.patch = new Shell(gl, 1 + RINGS * SECTORS, Uint32Array.from(index))
  }

  update(surface: Surface, focusDir: V3, distance: number): void {
    if (this.planet.revision !== surface.revision) {
      const v = this.planet.vertices
      let hint = 0
      for (let i = 0; i < this.directions.length; i += 3) {
        const d: V3 = [this.directions[i], this.directions[i + 1], this.directions[i + 2]]
        const g = surface.smooth(d, hint)
        hint = g.cell
        const r = surface.radiusM + g.height
        v.set([d[0] * r, d[1] * r, d[2] * r, ...g.normal], 2 * i)
      }
      this.planet.revision = surface.revision
      this.planet.upload()
    }
    if (distance > PATCH_VIEW_M) return
    const moved = length(sub(focusDir, this.patchDir)) * surface.radiusM
    if (this.patch.revision === surface.revision && moved < PATCH_STEP_M) return
    this.buildPatch(surface, focusDir)
  }

  raise(terrain: Terrain): void {
    const d = this.directions
    this.planet.raise(Float32Array.from({ length: d.length / 3 }, (_, i) => {
      const dir: V3 = [d[3 * i], d[3 * i + 1], d[3 * i + 2]]
      const t = 4 * cubeTexel(dir, TERRAIN_SIZE)
      return terrain[t] * dir[0] + terrain[t + 1] * dir[1] + terrain[t + 2] * dir[2]
    }))
  }

  private buildPatch(surface: Surface, dir: V3): void {
    const { east, north } = compass(dir)
    const centre = surface.bed(dir)
    const anchor = scale(dir, surface.radiusM + centre.height)
    const v = this.patch.vertices
    v.set([0, 0, 0, ...centre.normal], 0)
    const growth = Math.log(PATCH_RADIUS_M / PATCH_INNER_M)
    let hint = centre.cell
    for (let r = 0; r < RINGS; r++) {
      const rho = (PATCH_INNER_M * Math.exp((growth * r) / (RINGS - 1))) / surface.radiusM
      for (let s = 0; s < SECTORS; s++) {
        const a = (2 * Math.PI * s) / SECTORS
        const d = unit(add(dir, add(scale(east, rho * Math.cos(a)), scale(north, rho * Math.sin(a)))))
        const g = surface.bed(d, hint)
        hint = g.cell
        const p = sub(scale(d, surface.radiusM + g.height), anchor)
        v.set([...p, ...g.normal], 6 * (1 + r * SECTORS + s))
      }
    }
    this.patch.anchor = anchor
    this.patch.revision = surface.revision
    this.patchDir = dir
    this.patch.upload()
  }

  draw(p: Program, eye: V3, radiusM: number, distance: number): void {
    const close = distance <= PATCH_VIEW_M
    // The planet mesh yields under the patch, with a narrow overlap so no gap can show.
    const rim = Math.cos(Math.atan((0.97 * PATCH_RADIUS_M) / radiusM))
    p.vec4('uHole', ...this.patchDir, close ? rim : 2)
    this.planet.draw(p, eye)
    if (!close) return
    p.vec4('uHole', 0, 0, 0, 2)
    this.patch.draw(p, eye)
  }
}
