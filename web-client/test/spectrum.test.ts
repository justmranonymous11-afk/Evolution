import { expect, it } from 'vitest'
import { pigmentReflectance, starColor } from '../src/render/spectrum'

it('a sun-like star is close to white and a red dwarf is red', () => {
  const sun = starColor(5778)
  expect(Math.max(...sun) / Math.min(...sun)).toBeLessThan(1.35)
  const dwarf = starColor(3000)
  expect(dwarf[0]).toBeGreaterThan(2.5 * dwarf[2])
})

it('pigments absorb at their streamed wavelength', () => {
  const red = pigmentReflectance(640, 5778)
  expect(red[0]).toBeLessThan(red[1])
  expect(red[0]).toBeLessThan(red[2])
  const blue = pigmentReflectance(450, 5778)
  expect(blue[2]).toBeLessThan(blue[0])
  // An infrared absorber looks nearly white.
  expect(Math.min(...pigmentReflectance(950, 5778))).toBeGreaterThan(0.95)
})
