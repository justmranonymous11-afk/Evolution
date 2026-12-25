/**
 * The shader programs exactly as the client hands them to WebGL2, without a browser or npm packages.
 * It runs the client's own src/render/shaders/index.ts; only `import.meta.glob`, which the bundler
 * provides, is replaced by reading the same files. Programs come from the `new Program(gl, ...)` calls.
 *   node scripts/shader-sources.mjs [--client DIR]              JSON on standard output
 *   node scripts/shader-sources.mjs [--client DIR] --out DIR    one file per shader, for other tools
 */
import { mkdirSync, readFileSync, readdirSync, realpathSync, writeFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const CALL = /\bnew Program\(/g
const LITERAL_CALL = /\bnew Program\(\s*[\w.]+\s*,\s*(['"])([\w.-]+)\1\s*,\s*(['"])([\w.-]+)\3\s*,?\s*\)/g

/** Stands in for the bundler: the files of `dir` that match patterns such as './*.frag'. */
function glob(dir, patterns) {
  const found = {}
  for (const pattern of patterns) {
    const m = /^\.\/\*(\.\w+)$/.exec(pattern)
    if (!m) throw new Error(`unknown file pattern ${pattern} in the client's shader index`)
    for (const f of readdirSync(dir).sort()) {
      if (f.endsWith(m[1])) found[`./${f}`] = readFileSync(join(dir, f), 'utf8')
    }
  }
  return found
}

export async function loadShaders(client = fileURLToPath(new URL('..', import.meta.url))) {
  const src = join(client, 'src')
  const dir = join(src, 'render', 'shaders')
  const index = stripTypeScriptTypes(readFileSync(join(dir, 'index.ts'), 'utf8'))
  globalThis.__shaderGlob = (patterns) => glob(dir, [patterns].flat())
  const module = `import.meta.glob = globalThis.__shaderGlob;\n${index}`
  const { shaderSource } = await import(`data:text/javascript;base64,${Buffer.from(module).toString('base64')}`)

  const files = readdirSync(src, { recursive: true }).map(String).sort()
  const programs = []
  for (const f of files.filter((f) => f.endsWith('.ts'))) {
    const text = readFileSync(join(src, f), 'utf8')
    const literal = [...text.matchAll(LITERAL_CALL)]
    const calls = [...text.matchAll(CALL)].length
    if (calls !== literal.length) {
      throw new Error(`${f}: ${calls - literal.length} program(s) whose shader names are not plain strings`)
    }
    for (const m of literal) {
      programs.push({ vert: m[2], frag: m[4], from: relative(client, join(src, f)).split(sep).join('/') })
    }
  }
  if (programs.length === 0) throw new Error(`no shader programs found under ${src}`)

  const sources = {}
  for (const p of programs) for (const name of [p.vert, p.frag]) sources[name] ??= shaderSource(name)
  const unused = readdirSync(dir).filter((f) => /\.(vert|frag)$/.test(f) && !(f in sources)).sort()
  const wgsl = {}
  for (const f of files.filter((f) => f.endsWith('.wgsl'))) {
    wgsl[f.split(sep).join('/')] = readFileSync(join(src, f), 'utf8')
  }
  return { programs, sources, unused, wgsl }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === realpathSync(process.argv[1])) {
  const { values } = parseArgs({ options: { client: { type: 'string' }, out: { type: 'string' } } })
  const all = await loadShaders(values.client)
  if (values.out) {
    mkdirSync(values.out, { recursive: true })
    for (const [name, text] of Object.entries(all.sources)) writeFileSync(join(values.out, name), text)
    console.log(`${Object.keys(all.sources).length} shaders of ${all.programs.length} programs in ${values.out}`)
  } else {
    process.stdout.write(JSON.stringify(all))
  }
}
