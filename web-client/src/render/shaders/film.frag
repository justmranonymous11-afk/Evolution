#include <frame>
#include <noise>
in vec2 vUv;
uniform sampler2D uSource;
uniform sampler2D uBloom;
out vec4 oColor;
// ACES filmic curve (Hill's fit).
vec3 aces(vec3 c) {
  const mat3 inM = mat3(0.59719, 0.07600, 0.02840, 0.35458, 0.90834, 0.13383, 0.04823, 0.01566, 0.83777);
  const mat3 outM = mat3(1.60475, -0.10208, -0.00327, -0.53108, 1.10813, -0.07276, -0.07367, -0.00605, 1.07602);
  c = inM * c;
  c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081);
  return clamp(outM * c, 0.0, 1.0);
}
void main() {
  vec3 c = texelFetch(uSource, ivec2(gl_FragCoord.xy), 0).rgb * uLens.z;
  c += textureLod(uBloom, vUv, 0.0).rgb * 0.10;
  // From orbit the air veils everything: a print with a little more contrast and colour. Over land and sea
  // on the way down the shade is printed lighter, as film for landscapes does: up to 1.8 stops.
  float light = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float between = 4.0 * uWhite.w * (1.0 - uWhite.w);
  float gamma = 0.16 * uWhite.w - (light < 0.18 ? 0.38 * between : 0.0);
  c = max(mix(vec3(light), c, 1.0 + 0.22 * uWhite.w), 0.0) * pow(max(light, 0.003) / 0.18, gamma);
  // Highlights roll off slowly, so the waves keep their form in the glare of the star.
  float bright = max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-6);
  if (bright > 0.8) c *= (0.8 + 0.9 * log(1.0 + (bright - 0.8) / 0.9)) / bright;
  c = aces(c * uWhite.rgb * 1.35);
  c = mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
  // One step of dither keeps dark gradients free of bands.
  c += (interleaved(gl_FragCoord.xy + 11.0) - 0.5) / 255.0;
  oColor = vec4(c, 1.0);
}
