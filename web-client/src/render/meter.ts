/** Light meter: reads a coarse grid of the picture back without stalling the page. */
import { clamp } from '../geo/vec'
import { type GL, Program, Target } from './gl'

const WIDTH = 32
const HEIGHT = 18
/** Display-linear level given to the median, and the most the brightest parts may reach. The brightest of
 * the air above the sea is the star's own path on the water, which is brighter than any film can hold. */
const MIDDLE = 0.20
const BRIGHT = 0.46
const PART_UNDER_WATER = 0.99
const PART_IN_THE_AIR = 0.90

export class Meter {
  /** Exposure that suits the last picture read back; 0 before the first. */
  wanted = 0
  private readonly gl: GL
  private readonly program: Program
  private readonly target: Target
  /** Reading on its way: a fresh buffer each time, since reusing one defeats the driver's fast path. */
  private flight: { fence: WebGLSync; store: WebGLBuffer } | null = null
  /** The eye is in the air: the glare of the star on the sea may burn out. */
  glare = false
  private readonly values = new Float32Array(WIDTH * HEIGHT * 4)

  constructor(gl: GL) {
    this.gl = gl
    this.program = new Program(gl, 'quad.vert', 'meter.frag')
    this.target = new Target(gl, WIDTH, HEIGHT)
  }

  /** True while a reading is on its way. */
  get busy(): boolean {
    return this.flight !== null
  }

  /** Read a picture and wait for the answer: for the first one of a place, before anybody has seen it. */
  read(source: WebGLTexture, fill: () => void): number {
    const { gl } = this
    this.reset()
    this.draw(source, fill)
    gl.readPixels(0, 0, WIDTH, HEIGHT, gl.RGBA, gl.FLOAT, this.values)
    this.judge()
    return this.wanted
  }

  start(source: WebGLTexture, fill: () => void): void {
    if (this.flight) return
    const { gl } = this
    this.draw(source, fill)
    const store = gl.createBuffer()
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, store)
    gl.bufferData(gl.PIXEL_PACK_BUFFER, this.values.byteLength, gl.STREAM_READ)
    gl.readPixels(0, 0, WIDTH, HEIGHT, gl.RGBA, gl.FLOAT, 0)
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
    if (fence) this.flight = { fence, store }
    gl.flush()
  }

  /** Forget all readings, for example after a cut to another place. */
  reset(): void {
    if (this.flight) {
      this.gl.deleteSync(this.flight.fence)
      this.gl.deleteBuffer(this.flight.store)
    }
    this.flight = null
    this.wanted = 0
  }

  /** Returns true when a new reading has arrived. */
  poll(): boolean {
    const { gl } = this
    if (!this.flight || gl.getSyncParameter(this.flight.fence, gl.SYNC_STATUS) !== gl.SIGNALED) return false
    const { fence, store } = this.flight
    this.flight = null
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, store)
    gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.values)
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null)
    gl.deleteSync(fence)
    gl.deleteBuffer(store)
    this.judge()
    return true
  }

  private draw(source: WebGLTexture, fill: () => void): void {
    this.target.bind()
    this.program.use().texture('uSource', 0, this.gl.TEXTURE_2D, source)
    fill()
  }

  private judge(): void {
    this.wanted = exposureFor(this.values.filter((_, i) => i % 4 === 0), this.glare ? PART_IN_THE_AIR : PART_UNDER_WATER)
  }
}

/** Median to a middle tone, unless that would burn out a few small bright bodies. */
export function exposureFor(luminance: Float32Array, part = PART_UNDER_WATER): number {
  const sorted = luminance.filter((v) => v > 0).sort()
  if (sorted.length === 0) return 0
  const at = (q: number): number => sorted[Math.floor(q * (sorted.length - 1))]
  return clamp(Math.min(MIDDLE / at(0.5), BRIGHT / at(part)), 0.005, 60)
}
