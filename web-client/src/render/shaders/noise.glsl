// Tiling 64^3 noise: r broad fractal and g fine fractal, both with a uniform histogram; b cell
// walls; a smooth low-frequency noise. Illustrative texture only: it never carries data.
uniform sampler3D uNoise;

float interleaved(vec2 px) {
  return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}
