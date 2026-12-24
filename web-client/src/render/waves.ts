/** Waves of the sea surface for `medium.frag`: fixed in space, moved only by simulated time. */
const COUNT = 9
const LONGEST_M = 9
const RATIO = 0.66
const GRAVITY = 9.81
const GOLDEN = Math.PI * (3 - Math.sqrt(5))

const WAVES = Array.from({ length: COUNT }, (_, i) => {
  const k = (2 * Math.PI) / (LONGEST_M * RATIO ** i)
  // Directions spread over the sphere, so every place has waves of several headings.
  const z = 1 - (2 * ((i * 5) % COUNT) + 1) / COUNT
  const across = Math.sqrt(1 - z * z)
  const turn = GOLDEN * i
  return { k: [k * across * Math.cos(turn), k * across * Math.sin(turn), k * z], omega: Math.sqrt(GRAVITY * k), at: 1.7 * i }
})

/** Wave vector and phase of each wave after `seconds` of simulated time, wrapped for the GPU. */
export function wavesAt(seconds: number): Float32Array {
  return Float32Array.from(WAVES.flatMap((w) => [...w.k, (w.omega * seconds + w.at) % (2 * Math.PI)]))
}
