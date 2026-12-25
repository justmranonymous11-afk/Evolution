/** Frame orchestration: shadow map, ground, life, the medium around them, lens and film. */
import { cellGrid } from '../geo/icosphere'
import { clamp, cross, dot, scale, smoothstep, sub, unit, type V3 } from '../geo/vec'
import { poseOf, projection, TAN_HALF_FOV, type View } from '../camera/view'
import type { Creature } from '../model/types'
import type { WorldModel } from '../model/world'
import { Creatures, pigmentOf } from './creatures'
import { FieldMaps } from './fields'
import { buffer, checkFramebuffer, depthTexture, type GL, Program, Target } from './gl'
import { Ground, terrainShare } from './ground'
import { Meter } from './meter'
import { noiseTexture } from './noise'
import { starColor } from './spectrum'
import { TerrainMap } from './terrain_map'
import { type LifeTint, lifeTint } from './tint'
import { DAYLIGHT_EXPOSURE, expectedExposure, type Place } from './exposure'
import { daylightAt, whiteBalance } from './water'
import { wavesAt } from './waves'

const FAR_M = 1200
/** Depth resolves about 1 / DEPTH_SCALE metres near the eye. */
const DEPTH_SCALE = 1000
const SHADOW_SIZE = 1536
const BLOOM_LEVELS = 5
const PARTICLES = 1400
const FRAME_FLOATS = 32 + 15 * 4
/** Place of `uLens.z` in it. */
const EXPOSURE_AT = 32 + 4 * 4 + 2
const BODIES_DUE_MS = 3000
/** Atmosphere and cloud heights are not streamed; these keep Earth-like optical depths at this scale. */
const AIR_SCALE_M = 1.7
const HAZE_SCALE_M = 0.8
const CLOUD_HEIGHT_M = 4.6
/** From here on out the ground casts the shadows, closer in the organisms do. */
const RELIEF_VIEW_M = 6
/** Past this distance the shadow map holds the whole planet with its peaks. */
const GLOBE_VIEW_M = 40
const PEAK_M = 22
/** Drift of the caustic pattern per simulated second. */
const CAUSTIC_RATE = 0.06

export interface Settings {
  /** Illustrative fine texture on top of streamed fields. */
  texture: boolean
  /** Observer lamp: automatic in the dark, or forced. */
  lamp: 'auto' | 'on' | 'off'
  depthOfField: boolean
  /** Device pixels per CSS pixel. */
  pixelRatio: number
}

export interface FrameInfo {
  seaLevelM: number
  subsolar: V3
  /** Seconds of simulated time at the playhead. */
  seconds: number
  /** Every counted organism by cell, or null before the first count. */
  counted: CountedLife | null
}

export interface CountedLife {
  cells: Map<number, { cell: number; creatures: Creature[] }>
}

/** `sim-life/src/mechanics.rs::DT`. */
export const SECONDS_PER_TICK = 1 / 32

interface Buffers {
  width: number
  height: number
  samples: number
  scene: WebGLFramebuffer
  sceneColor: WebGLRenderbuffer
  sceneDepth: WebGLRenderbuffer
  depth: WebGLTexture
  resolved: Target
  behind: Target
  medium: Target
  lens: Target
  bloom: Target[]
}

export class Renderer {
  readonly creatures: Creatures
  lampOn = false
  /** Exposure of the last picture against that for level ground at noon under a clear sky. */
  longer = 1
  private readonly gl: GL
  private readonly canvas: HTMLCanvasElement
  private readonly programs: Record<'ground' | 'creature' | 'shadow' | 'relief' | 'contact' | 'medium' | 'snow' | 'lens' | 'bloom' | 'film', Program>
  private readonly frameBlock: WebGLBuffer
  private readonly frame = new Float32Array(FRAME_FLOATS)
  private readonly fields: FieldMaps
  private readonly ground: Ground
  private readonly terrain: TerrainMap
  private raised = 0
  private readonly noise: WebGLTexture
  private readonly shadowMap: WebGLTexture
  private readonly shadowFrame: WebGLFramebuffer
  private readonly quad: WebGLVertexArrayObject
  private readonly particles: WebGLVertexArrayObject
  private buffers: Buffers | null = null
  private fieldsTick = -1
  private fieldsAt = 0
  private tintOf: { counted: CountedLife; starK: number; tint: LifeTint } | null = null
  /** Way of the water past the eye, in particle boxes, and where both last stood. */
  private readonly shift: V3 = [0, 0, 0]
  private before: { eye: V3; seconds: number } | null = null
  private readonly meter: Meter
  /** Logarithm of the exposure in use close up. */
  private exposure = NaN
  /** The meter has seen the place since the last cut. */
  private arrived = false
  /** Until when, on the clock of the page, the bodies of a new place still come in, and how many the meter has seen. */
  private bodiesDue = 0
  private bodiesRead = 0
  private closeUp = 0
  private drawnAt = 0

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    const gl = canvas.getContext('webgl2', {
      antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'high-performance',
    })
    if (!gl) throw new Error('This view needs WebGL2, which this browser does not provide.')
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('This view needs floating-point render targets.')
    this.gl = gl
    this.programs = {
      ground: new Program(gl, 'ground.vert', 'ground.frag'),
      creature: new Program(gl, 'creature.vert', 'creature.frag'),
      shadow: new Program(gl, 'shadow.vert', 'shadow.frag'),
      relief: new Program(gl, 'relief.vert', 'shadow.frag'),
      contact: new Program(gl, 'contact.vert', 'contact.frag'),
      medium: new Program(gl, 'quad.vert', 'medium.frag'),
      snow: new Program(gl, 'snow.vert', 'snow.frag'),
      lens: new Program(gl, 'quad.vert', 'lens.frag'),
      bloom: new Program(gl, 'quad.vert', 'bloom.frag'),
      film: new Program(gl, 'quad.vert', 'film.frag'),
    }
    this.frameBlock = buffer(gl, gl.UNIFORM_BUFFER, this.frame.byteLength, gl.DYNAMIC_DRAW)
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.frameBlock)
    this.noise = noiseTexture(gl)
    this.fields = new FieldMaps(gl)
    this.ground = new Ground(gl)
    this.terrain = new TerrainMap(gl)
    this.creatures = new Creatures(gl)
    this.quad = gl.createVertexArray()
    this.meter = new Meter(gl)

    this.shadowMap = depthTexture(gl, SHADOW_SIZE, SHADOW_SIZE, true)
    // The same map without comparison, on a unit of its own: how far off what casts a shadow is.
    const plainDepth = gl.createSampler()
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.samplerParameteri(plainDepth, p, gl.NEAREST)
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.samplerParameteri(plainDepth, p, gl.CLAMP_TO_EDGE)
    gl.samplerParameteri(plainDepth, gl.TEXTURE_COMPARE_MODE, gl.NONE)
    gl.bindSampler(12, plainDepth)
    this.shadowFrame = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFrame)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowMap, 0)
    checkFramebuffer(gl)

    this.particles = gl.createVertexArray()
    gl.bindVertexArray(this.particles)
    let seed = 1
    const random = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647
    buffer(gl, gl.ARRAY_BUFFER, Float32Array.from({ length: 4 * PARTICLES }, random))
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0)
    gl.bindVertexArray(null)
  }

  /** Let go of the workers. The browser has already freed everything on a lost device. */
  close(): void {
    this.creatures.close()
    this.terrain.close()
  }

  /** The land seen from afar is complete, or waits to be drawn. */
  get land(): 'growing' | 'arrived' | 'drawn' {
    return this.terrain.fresh ? 'arrived' : this.terrain.complete ? 'drawn' : 'growing'
  }

  /** The exposure still has to follow the last reading; also collects that reading. */
  get adapting(): boolean {
    this.meter.poll()
    return this.closeUp > 0 && (this.meter.busy || this.exposureGap > 0.04)
  }

  /** The exposure suits the last reading taken here to within a tenth, which the eye does not see. */
  get exposed(): boolean {
    return this.closeUp === 0 || this.exposureGap < 0.1
  }

  private get exposureGap(): number {
    return this.meter.wanted > 0 ? Math.abs(this.exposure - Math.log(this.meter.wanted)) : Infinity
  }

  /** Forget the exposure of the last place, after a cut to another one. */
  cut(): void {
    this.exposure = NaN
    // Another planet or another tick is drawn with its own fields at once.
    this.fieldsAt = -Infinity
  }

  private resize(pixelRatio: number): Buffers {
    const { gl, canvas } = this
    const width = Math.max(1, Math.round(canvas.clientWidth * pixelRatio))
    const height = Math.max(1, Math.round(canvas.clientHeight * pixelRatio))
    const old = this.buffers
    if (old && old.width === width && old.height === height) return old
    canvas.width = width
    canvas.height = height
    if (old) {
      for (const t of [old.resolved, old.behind, old.medium, old.lens, ...old.bloom]) t.dispose()
      gl.deleteFramebuffer(old.scene)
      gl.deleteRenderbuffer(old.sceneColor)
      gl.deleteRenderbuffer(old.sceneDepth)
      gl.deleteTexture(old.depth)
    }
    const limit = (f: number): number => {
      const s = gl.getInternalformatParameter(gl.RENDERBUFFER, f, gl.SAMPLES) as Int32Array | null
      return s && s.length > 0 ? s[0] : 0
    }
    const samples = Math.min(4, limit(gl.RGBA16F), limit(gl.DEPTH_COMPONENT32F))
    const scene = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, scene)
    const attach = (format: number, point: number): WebGLRenderbuffer => {
      const r = gl.createRenderbuffer()
      gl.bindRenderbuffer(gl.RENDERBUFFER, r)
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, format, width, height)
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, point, gl.RENDERBUFFER, r)
      return r
    }
    const sceneColor = attach(gl.RGBA16F, gl.COLOR_ATTACHMENT0)
    const sceneDepth = attach(gl.DEPTH_COMPONENT32F, gl.DEPTH_ATTACHMENT)
    checkFramebuffer(gl)
    const depth = depthTexture(gl, width, height, false)
    const target = (w = width, h = height, d: WebGLTexture | null = null): Target => new Target(gl, w, h, d)
    this.buffers = {
      width, height, samples, scene, sceneColor, sceneDepth, depth,
      resolved: target(width, height, depth),
      behind: target(),
      medium: target(),
      lens: target(),
      bloom: Array.from({ length: BLOOM_LEVELS }, (_, i) =>
        target(Math.max(1, width >> (i + 1)), Math.max(1, height >> (i + 1)))),
    }
    return this.buffers
  }

  render(world: WorldModel, view: View, info: FrameInfo, settings: Settings, now: number): void {
    const { gl, programs } = this
    const planet = world.planet.newest
    const { surface, geology, weather } = world
    if (!planet || !surface || !geology || !weather || !world.scale) return
    const tinted = this.tintFor(info.counted, planet.starK)
    if (tinted || (this.fieldsTick !== planet.tick && (this.fieldsTick < 0 || now - this.fieldsAt > 1500))) {
      this.fields.update(planet, geology, weather, this.tintOf?.tint ?? null, surface.radiusM + CLOUD_HEIGHT_M)
      this.fieldsTick = planet.tick
      this.fieldsAt = now
    }
    const b = this.resize(settings.pixelRatio)
    const pose = poseOf(view, surface.radiusM)
    if (settings.texture) this.terrain.update(planet, surface.radiusM)
    if (this.terrain.terrain && this.raised !== this.terrain.revision) {
      this.ground.raise(this.terrain.terrain)
      this.raised = this.terrain.revision
    }
    this.ground.update(surface, view.dir, view.distance)
    const lift = settings.texture && this.raised > 0 ? terrainShare(view.distance) : 0
    const span = world.life.sample()
    this.creatures.update(world, span, pose.focus, pose.eye, pose.forward, b.height / (2 * TAN_HALF_FOV), info.seaLevelM,
      (dir) => this.ground.rise(dir, lift))
    const relief = view.distance >= RELIEF_VIEW_M
    const globe = view.distance >= GLOBE_VIEW_M
    const shadow = {
      centre: globe ? ([0, 0, 0] as V3) : pose.focus,
      radius: globe ? surface.radiusM + PEAK_M : relief ? view.distance * 1.6 : clamp(view.distance * 0.9, 0.12, 3),
      strength: relief ? smoothstep(RELIEF_VIEW_M, 1.5 * RELIEF_VIEW_M, view.distance) : 1,
    }
    this.writeFrame(world, view, info, settings, b, pose, shadow, now)
    if (settings.texture) this.fields.paint(this.noise, () => this.fill())

    gl.disable(gl.BLEND)
    gl.disable(gl.CULL_FACE)
    gl.enable(gl.DEPTH_TEST)
    gl.depthFunc(gl.LEQUAL)
    gl.depthMask(true)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFrame)
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE)
    gl.clearDepth(1)
    gl.clear(gl.DEPTH_BUFFER_BIT)
    if (relief) this.ground.draw(programs.relief.use().float('uLift', lift), pose.eye, surface.radiusM, view.distance)
    else this.creatures.draw(programs.shadow.use(), pose.eye, planet.starK, false)

    gl.bindFramebuffer(gl.FRAMEBUFFER, b.scene)
    gl.viewport(0, 0, b.width, b.height)
    gl.clearColor(0, 0, 0, 0) // alpha counts how much of a pixel surfaces cover
    gl.clearDepth(1)
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
    gl.enable(gl.CULL_FACE)
    const g = programs.ground.use()
    g.texture('uNoise', 1, gl.TEXTURE_3D, this.noise).texture('uShadowMap', 2, gl.TEXTURE_2D, this.shadowMap)
      .texture('uShadowDepth', 12, gl.TEXTURE_2D, this.shadowMap)
    this.fields.bind(g, 3)
    g.texture('uTerrain', 11, gl.TEXTURE_CUBE_MAP, this.terrain.texture).float('uLift', lift)
    this.ground.draw(g, pose.eye, surface.radiusM, view.distance)

    if (this.creatures.placed.length > 0) {
      gl.enable(gl.BLEND)
      gl.blendFunc(gl.ZERO, gl.SRC_COLOR)
      gl.depthMask(false)
      gl.disable(gl.CULL_FACE)
      programs.contact.use()
      this.creatures.drawContacts()
      gl.disable(gl.BLEND)
      gl.depthMask(true)
      gl.enable(gl.CULL_FACE)
      this.resolve(b, b.behind, gl.COLOR_BUFFER_BIT)
      gl.bindFramebuffer(gl.FRAMEBUFFER, b.scene)
      const c = programs.creature.use()
      c.texture('uNoise', 1, gl.TEXTURE_3D, this.noise)
        .texture('uShadowMap', 2, gl.TEXTURE_2D, this.shadowMap)
        .texture('uShadowDepth', 12, gl.TEXTURE_2D, this.shadowMap)
        .texture('uBehind', 3, gl.TEXTURE_2D, b.behind.texture)
      this.creatures.draw(c, pose.eye, planet.starK, true)
    }
    this.resolve(b, b.resolved, gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)

    gl.disable(gl.DEPTH_TEST)
    gl.disable(gl.CULL_FACE)
    gl.depthMask(false)
    const m = programs.medium.use()
    m.texture('uScene', 0, gl.TEXTURE_2D, b.resolved.texture)
      .texture('uSceneDepth', 1, gl.TEXTURE_2D, b.depth)
      .texture('uNoise', 2, gl.TEXTURE_3D, this.noise)
      .texture('uShadowMap', 11, gl.TEXTURE_2D, this.shadowMap)
    m.vec4s('uWaves[0]', wavesAt(info.seconds))
    this.fields.bind(m, 3)
    b.medium.bind()
    this.fill()
    const box = clamp(view.distance * 3.2, 0.12, 9)
    this.carry(world, view, pose.eye, info.seconds, box)
    if (settings.texture && view.distance < 12) this.drawParticles(b, view, box)

    b.lens.bind()
    programs.lens.use().texture('uSource', 0, gl.TEXTURE_2D, b.medium.texture)
    this.fill()
    const bodiesCame = this.drawnAt < this.bodiesDue && this.creatures.shown > this.bodiesRead
    if (this.closeUp > 0 && this.arrived && !bodiesCame) this.meter.start(b.lens.texture, () => this.fill())
    else if (this.closeUp > 0) this.arrive(b)
    this.drawBloom(b)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, b.width, b.height)
    programs.film.use()
      .texture('uSource', 0, gl.TEXTURE_2D, b.lens.texture)
      .texture('uBloom', 1, gl.TEXTURE_2D, b.bloom[0].texture)
    this.fill()
  }

  /**
   * The meter reads the first picture after a cut before it is shown, so nobody sees it exposed for another
   * light. The bodies of the place are streamed and shaped a little later; a picture with more of them is read as well.
   */
  private arrive(b: Buffers): void {
    const { gl } = this
    const wanted = this.meter.read(b.lens.texture, () => this.fill())
    if (!this.arrived) this.bodiesDue = this.drawnAt + BODIES_DUE_MS
    this.bodiesRead = this.creatures.shown
    this.arrived = true
    if (wanted <= 0) return
    this.exposure = Math.log(wanted)
    this.frame[EXPOSURE_AT] = this.shownExposure()
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameBlock)
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.frame)
  }

  private fill(): void {
    this.gl.bindVertexArray(this.quad)
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 3)
  }

  private resolve(b: Buffers, to: Target, mask: number): void {
    const { gl } = this
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, b.scene)
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, to.frame)
    gl.blitFramebuffer(0, 0, b.width, b.height, 0, 0, b.width, b.height, mask, gl.NEAREST)
  }

  /**
   * Carry the particles along: step by step, so neither a new current nor a new box size moves the
   * whole cloud at once. Zooming scales it around the eye.
   */
  private carry(world: WorldModel, view: View, eye: V3, seconds: number, box: number): void {
    const { before, shift } = this
    const cell = world.surface?.smooth(view.dir).cell
    const flow = world.planet.newest?.fields.currentMs
    this.before = { eye, seconds }
    if (!before || cell === undefined || !flow) return
    const { east, north } = cellGrid().geo[cell]
    const dt = clamp(seconds - before.seconds, 0, 10)
    for (let d = 0; d < 3; d++) {
      const current = east[d] * flow[2 * cell] + north[d] * flow[2 * cell + 1]
      shift[d] += (current * dt - (eye[d] - before.eye[d])) / box
      shift[d] -= Math.floor(shift[d])
    }
  }

  private drawParticles(b: Buffers, view: View, box: number): void {
    const { gl } = this
    const p = this.programs.snow.use()
    p.vec3('uShift', this.shift)
    p.vec2('uCloudSize', box, clamp(view.distance * 0.0011, 0.00006, 0.0011))
    // Test against the scene without writing: the depth texture is attached to `resolved`.
    gl.bindFramebuffer(gl.FRAMEBUFFER, b.medium.frame)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, b.depth, 0)
    gl.viewport(0, 0, b.width, b.height)
    gl.enable(gl.DEPTH_TEST)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE)
    gl.colorMask(true, true, true, false)
    gl.bindVertexArray(this.particles)
    gl.drawArrays(gl.POINTS, 0, PARTICLES)
    gl.colorMask(true, true, true, true)
    gl.disable(gl.BLEND)
    gl.disable(gl.DEPTH_TEST)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, null, 0)
  }

  private drawBloom(b: Buffers): void {
    const { gl } = this
    const p = this.programs.bloom.use()
    let source = b.lens
    b.bloom.forEach((t, i) => {
      t.bind()
      p.texture('uSource', 0, gl.TEXTURE_2D, source.texture)
      p.vec4('uStep', 1 / source.width, 1 / source.height, 0, i === 0 ? 1 : 0)
      this.fill()
      source = t
    })
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE)
    for (let i = BLOOM_LEVELS - 1; i > 0; i--) {
      const from = b.bloom[i]
      b.bloom[i - 1].bind()
      p.texture('uSource', 0, gl.TEXTURE_2D, from.texture)
      p.vec4('uStep', 1 / from.width, 1 / from.height, 1, 0)
      this.fill()
    }
    gl.disable(gl.BLEND)
  }

  /** Returns whether the tint has changed. */
  private tintFor(counted: CountedLife | null, starK: number): boolean {
    if (!counted || (this.tintOf?.counted === counted && this.tintOf.starK === starK)) return false
    this.tintOf = { counted, starK, tint: lifeTint(counted.cells.values(), (nm) => pigmentOf(nm, starK)) }
    return true
  }

  /** Light reaching the focus, for exposure and for the automatic lamp. */
  private daylight(view: View, info: FrameInfo, luminosity: number, cloudTau: number): { level: number; place: Place } {
    const mu = dot(view.dir, info.subsolar)
    const depth = Math.max(0, info.seaLevelM - view.height)
    const sun = 10 * luminosity * Math.max(0, mu) * Math.exp(-0.2 / Math.max(mu, 0.08))
    const sky = 1.6 * luminosity * smoothstep(-0.12, 0.35, mu)
    return { level: (sun + sky) * daylightAt(depth)[1], place: { mu, depth, cloudTau, luminosity } }
  }

  /** From orbit the exposure is fixed; close up it follows the light. */
  private shownExposure(): number {
    const exposure = Math.exp(Math.log(0.36) * (1 - this.closeUp) + this.exposure * this.closeUp)
    this.longer = exposure / DAYLIGHT_EXPOSURE
    return exposure
  }

  private writeFrame(
    world: WorldModel, view: View, info: FrameInfo, settings: Settings, b: Buffers,
    pose: ReturnType<typeof poseOf>, shadow: { centre: V3; radius: number; strength: number }, now: number,
  ): void {
    const planet = world.planet.newest
    if (!planet) return
    const aspect = b.width / b.height
    const f = this.frame
    const put = (vec4: number, x: number, y: number, z: number, w: number): void => { f.set([x, y, z, w], 32 + 4 * vec4) }
    f.set(projection(pose, aspect, view.shift), 0)

    const up = view.dir
    const mu = dot(up, info.subsolar)
    const across = sub(info.subsolar, scale(up, mu))
    const under = view.distance < RELIEF_VIEW_M && view.height < info.seaLevelM
    const bend = under ? 1.34 : 1
    const star = unit([0, 1, 2].map((d) => across[d] / bend + up[d] * Math.sqrt(Math.max(0.02, 1 - (1 - mu * mu) / (bend * bend)))) as V3)
    f.set(shadowMatrix(sub(shadow.centre, pose.eye), view.distance < RELIEF_VIEW_M ? star : info.subsolar, shadow.radius), 16)

    // Exposure follows the light at the focus close up and the lit globe from orbit.
    const cell = world.surface ? world.surface.smooth(view.dir).cell : 0
    const light = this.daylight(view, info, planet.luminosity, planet.fields.cloudTau[cell])
    const close = 1 - smoothstep(Math.log(8), Math.log(90), Math.log(view.distance))
    this.lampOn = settings.lamp === 'on' || (settings.lamp === 'auto' && close > 0.5 && light.level < 0.9)
    const lamp = this.lampOn ? 7 * close : 0
    // Until the meter has seen this place, start from the light that should reach it.
    this.meter.glare = Math.hypot(...pose.eye) > world.radiusM + info.seaLevelM
    this.meter.poll()
    const expected = Math.log(expectedExposure(light.place, view.distance, lamp))
    const wanted = this.meter.wanted > 0 ? Math.log(this.meter.wanted) : expected
    const dt = clamp((now - this.drawnAt) / 1000, 0, 2)
    this.drawnAt = now
    if (Number.isNaN(this.exposure)) {
      this.exposure = expected
      this.meter.reset()
      this.arrived = false
    } else if (close > 0) this.exposure += (wanted - this.exposure) * (1 - Math.exp(-dt / 0.3))
    this.closeUp = close

    const geo = cellGrid().geo[cell]
    const vector = (uv: Float32Array): V3 =>
      [0, 1, 2].map((d) => geo.east[d] * uv[2 * cell] + geo.north[d] * uv[2 * cell + 1]) as V3
    const current = vector(planet.fields.currentMs)
    const haze = 0.22 * smoothstep(0.08, 0.35, planet.ch4Co2)
    const aperture = settings.depthOfField ? view.distance * 0.006 * (1 - smoothstep(0.5, 2.2, view.distance)) : 0
    const color = starColor(planet.starK)
    const R = world.radiusM
    // An underwater camera's white balance, gone by the time the eye is above the waves.
    const wet = clamp((R + info.seaLevelM + 1 - Math.hypot(...pose.eye)) / 2, 0, 1)

    put(0, ...pose.eye, Math.hypot(...pose.eye))
    put(1, ...pose.right, TAN_HALF_FOV * aspect)
    put(2, ...pose.up, TAN_HALF_FOV)
    put(3, ...pose.forward, FAR_M)
    put(4, view.shift[0], view.shift[1], this.shownExposure(), (2 * TAN_HALF_FOV) / b.height)
    put(5, DEPTH_SCALE, 1 / Math.log2(1 + FAR_M * DEPTH_SCALE), b.width, b.height)
    put(6, ...info.subsolar, planet.luminosity)
    put(7, ...color, planet.starK)
    put(8, R, info.seaLevelM, planet.tauDust, planet.tauSulfate)
    put(9, haze, AIR_SCALE_M, HAZE_SCALE_M, R + CLOUD_HEIGHT_M)
    // A machine that has to draw so few pixels gets the cheaper picture: fewer samples per pixel, and no
    // shafts of light, ripples or finest waves.
    const full = settings.pixelRatio >= 0.5 * Math.min(devicePixelRatio || 1, 2)
    put(10, full ? 1 : 0, world.weather?.waveHeightM[cell] ?? 0, 0, 0)
    put(11, ...current, (info.seconds * CAUSTIC_RATE) % 10)
    put(12, ...sub(pose.focus, pose.eye), view.distance)
    put(13, lamp, shadow.strength, settings.texture ? 1 : 0, aperture)
    put(14, ...whiteBalance(this.lampOn ? [1, 1, 1] : daylightAt(light.place.depth), 0.55 * close * wet), 1 - close)
    const { gl } = this
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.frameBlock)
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, f)
  }
}

/** Orthographic light view of a sphere around `centre` (eye-relative), looking along `-star`. */
function shadowMatrix(centre: V3, star: V3, radius: number): Float32Array {
  const side = unit(Math.abs(star[2]) < 0.9 ? cross([0, 0, 1], star) : cross([1, 0, 0], star))
  const up = cross(star, side)
  const deep = 4 * radius
  const m = new Float32Array(16)
  for (let i = 0; i < 3; i++) {
    m[4 * i] = side[i] / radius
    m[4 * i + 1] = up[i] / radius
    m[4 * i + 2] = -star[i] / deep
  }
  m[12] = -dot(side, centre) / radius
  m[13] = -dot(up, centre) / radius
  m[14] = dot(star, centre) / deep
  m[15] = 1
  return m
}
