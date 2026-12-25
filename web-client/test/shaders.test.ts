import { expect, it } from 'vitest'
import { shaderSource } from '../src/render/shaders'

// The offline shader check (verification/tests/shaders.rs) reads the sources through this script.
it('the offline check sees exactly the shader texts of the bundled client', async () => {
  const path = '../scripts/shader-sources.mjs'
  const { loadShaders } = (await import(/* @vite-ignore */ path)) as {
    loadShaders(): Promise<{ programs: { vert: string; frag: string }[]; sources: Record<string, string>; unused: string[] }>
  }
  const all = await loadShaders()
  expect(all.programs.length).toBeGreaterThan(0)
  expect(all.unused).toEqual([])
  for (const [name, text] of Object.entries(all.sources)) expect(text).toBe(shaderSource(name))
  expect(new Set(all.programs.flatMap((p) => [p.vert, p.frag]))).toEqual(new Set(Object.keys(all.sources)))
})
