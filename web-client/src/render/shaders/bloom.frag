#include <frame>
in vec2 vUv;
uniform sampler2D uSource;
uniform vec4 uStep; // texel size, x: 0 downsample 1 upsample in z, first pass in w
out vec4 oColor;
void main() {
  vec2 e = uStep.xy;
  vec3 c;
  if (uStep.z < 0.5) {
    c = textureLod(uSource, vUv, 0.0).rgb * 0.25;
    c += (textureLod(uSource, vUv + vec2(e.x, e.y), 0.0).rgb + textureLod(uSource, vUv + vec2(-e.x, e.y), 0.0).rgb
      + textureLod(uSource, vUv + vec2(e.x, -e.y), 0.0).rgb + textureLod(uSource, vUv - e, 0.0).rgb) * 0.1875;
    if (uStep.w > 0.5) {
      c *= uLens.z;
      float m = max(c.r, max(c.g, c.b));
      c *= smoothstep(0.7, 2.2, m);
      c = min(c, vec3(24.0));
    }
  } else {
    c = textureLod(uSource, vUv, 0.0).rgb * 0.25;
    c += (textureLod(uSource, vUv + vec2(e.x, 0.0), 0.0).rgb + textureLod(uSource, vUv - vec2(e.x, 0.0), 0.0).rgb
      + textureLod(uSource, vUv + vec2(0.0, e.y), 0.0).rgb + textureLod(uSource, vUv - vec2(0.0, e.y), 0.0).rgb) * 0.125;
    c += (textureLod(uSource, vUv + e, 0.0).rgb + textureLod(uSource, vUv - e, 0.0).rgb
      + textureLod(uSource, vUv + vec2(e.x, -e.y), 0.0).rgb + textureLod(uSource, vUv + vec2(-e.x, e.y), 0.0).rgb) * 0.0625;
  }
  oColor = vec4(c, 1.0);
}
