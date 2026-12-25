/**
 * Compiles and links every shader program of the client in a real WebGL2 context, and one broken
 * program that must be refused. Needs Playwright with Chromium, as capture.mjs does.
 *   node scripts/compile-shaders.mjs [--client DIR]
 */
import { createRequire } from 'node:module'
import { parseArgs } from 'node:util'
import { loadShaders } from './shader-sources.mjs'

const { chromium } = createRequire(import.meta.url)('playwright')

const { values } = parseArgs({ options: { client: { type: 'string' } } })
const { programs, sources } = await loadShaders(values.client)

const browser = await chromium.launch({
  args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
})
try {
  const page = await browser.newPage()
  const link = (pairs) => page.evaluate((pairs) => {
    const gl = document.createElement('canvas').getContext('webgl2')
    if (!gl) throw new Error('no WebGL2 context')
    const info = gl.getExtension('WEBGL_debug_renderer_info')
    const results = pairs.map(([vert, frag]) => {
      const program = gl.createProgram()
      for (const [type, text] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]]) {
        const shader = gl.createShader(type)
        gl.shaderSource(shader, text)
        gl.compileShader(shader)
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) return gl.getShaderInfoLog(shader).trim()
        gl.attachShader(program, shader)
      }
      gl.linkProgram(program)
      return gl.getProgramParameter(program, gl.LINK_STATUS) ? '' : gl.getProgramInfoLog(program).trim()
    })
    if (gl.isContextLost()) throw new Error('WebGL2 context lost')
    return { results, renderer: gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) }
  }, pairs)

  const { results, renderer } = await link(programs.map((p) => [sources[p.vert], sources[p.frag]]))
  let faults = 0
  programs.forEach((p, i) => {
    if (results[i]) faults++
    console.log(`${results[i] ? 'REFUSED' : 'ok     '} ${p.vert} + ${p.frag}  (${p.from})${results[i] ? `\n        ${results[i]}` : ''}`)
  })
  const first = programs[0]
  const broken = sources[first.frag].replace(/void main\(\) \{/, 'void main() { float x = 1;')
  const [refusal] = (await link([[sources[first.vert], broken]])).results
  if (broken === sources[first.frag] || !refusal) {
    faults++
    console.log('REFUSED nothing: the deliberately broken shader was accepted')
  } else console.log(`ok      a deliberately broken shader is refused: ${refusal.split('\n')[0]}`)
  console.log(`${programs.length} programs, ${faults} fault(s), Chromium ${browser.version()}, ${renderer}`)
  if (faults > 0) process.exitCode = 1
} finally {
  await browser.close()
}
