/** Thin WebGL2 helpers: checked programs, textures and render targets. */
import { shaderSource } from './shaders'

export type GL = WebGL2RenderingContext

export class Program {
  readonly handle: WebGLProgram
  private readonly gl: GL
  private readonly locations = new Map<string, WebGLUniformLocation | null>()

  constructor(gl: GL, vert: string, frag: string) {
    this.gl = gl
    const program = gl.createProgram()
    for (const [type, name] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]] as const) {
      const shader = gl.createShader(type)
      if (!shader) throw new Error('WebGL context lost')
      const source = shaderSource(name)
      gl.shaderSource(shader, source)
      gl.compileShader(shader)
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) {
        throw new Error(`${name}: ${gl.getShaderInfoLog(shader)}`)
      }
      gl.attachShader(program, shader)
      gl.deleteShader(shader)
    }
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) {
      throw new Error(`${vert} + ${frag}: ${gl.getProgramInfoLog(program)}`)
    }
    this.handle = program
    const block = gl.getUniformBlockIndex(program, 'Frame')
    if (block !== gl.INVALID_INDEX) gl.uniformBlockBinding(program, block, 0)
  }

  use(): this {
    this.gl.useProgram(this.handle)
    return this
  }

  at(name: string): WebGLUniformLocation | null {
    let l = this.locations.get(name)
    if (l === undefined) {
      l = this.gl.getUniformLocation(this.handle, name)
      this.locations.set(name, l)
    }
    return l
  }

  int(name: string, v: number): this { this.gl.uniform1i(this.at(name), v); return this }
  float(name: string, v: number): this { this.gl.uniform1f(this.at(name), v); return this }
  vec2(name: string, x: number, y: number): this { this.gl.uniform2f(this.at(name), x, y); return this }
  vec3(name: string, v: ArrayLike<number>): this { this.gl.uniform3f(this.at(name), v[0], v[1], v[2]); return this }
  vec3s(name: string, v: Float32Array): this { this.gl.uniform3fv(this.at(name), v); return this }
  vec4(name: string, x: number, y: number, z: number, w: number): this { this.gl.uniform4f(this.at(name), x, y, z, w); return this }
  vec4s(name: string, v: Float32Array): this { this.gl.uniform4fv(this.at(name), v); return this }
  mat3(name: string, m: Float32Array): this { this.gl.uniformMatrix3fv(this.at(name), false, m); return this }

  texture(name: string, unit: number, target: number, texture: WebGLTexture | null): this {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit)
    this.gl.bindTexture(target, texture)
    this.gl.uniform1i(this.at(name), unit)
    return this
  }
}

export function buffer(gl: GL, target: number, data: AllowSharedBufferSource | number, usage?: number): WebGLBuffer {
  const b = gl.createBuffer()
  gl.bindBuffer(target, b)
  if (typeof data === 'number') gl.bufferData(target, data, usage ?? gl.DYNAMIC_DRAW)
  else gl.bufferData(target, data, usage ?? gl.STATIC_DRAW)
  return b
}

/** A colour texture with its framebuffer. */
export class Target {
  readonly texture: WebGLTexture
  readonly frame: WebGLFramebuffer
  readonly width: number
  readonly height: number
  private readonly gl: GL

  constructor(gl: GL, width: number, height: number, depth: WebGLTexture | null = null) {
    this.gl = gl
    this.width = width
    this.height = height
    this.texture = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D, this.texture)
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, width, height)
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR)
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE)
    this.frame = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texture, 0)
    if (depth) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0)
    checkFramebuffer(gl)
  }

  bind(): void {
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, this.frame)
    this.gl.viewport(0, 0, this.width, this.height)
  }

  dispose(): void {
    this.gl.deleteFramebuffer(this.frame)
    this.gl.deleteTexture(this.texture)
  }
}

export function checkFramebuffer(gl: GL): void {
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
  if (status !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost()) {
    throw new Error(`framebuffer incomplete: 0x${status.toString(16)}`)
  }
}

export function depthTexture(gl: GL, width: number, height: number, compare: boolean): WebGLTexture {
  const t = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, t)
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT32F, width, height)
  const filter = compare ? gl.LINEAR : gl.NEAREST
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, filter)
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE)
  if (compare) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL)
  }
  return t
}
