/** Shader sources, with `#include <name>` resolved from the shared `.glsl` files beside them. */
const files = import.meta.glob<string>(['./*.glsl', './*.vert', './*.frag'], {
  query: '?raw', import: 'default', eager: true,
})

function read(name: string): string {
  const s = files[`./${name}`]
  if (s === undefined) throw new Error(`no shader ${name}`)
  return s
}

export function shaderSource(name: string): string {
  const seen = new Set<string>()
  const expand = (text: string): string =>
    text.replace(/^[ \t]*#include <(\w+)>[ \t]*$/gm, (_line, inc: string) => {
      if (seen.has(inc)) return ''
      seen.add(inc)
      return expand(read(`${inc}.glsl`))
    })
  const stage = name.endsWith('.frag') ? '#define FRAGMENT 1\n' : '#define VERTEX 1\n'
  return `#version 300 es\n${stage}${expand(read(name))}`
}
