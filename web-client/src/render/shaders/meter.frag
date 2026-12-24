#include <frame>
in vec2 vUv;
uniform sampler2D uSource;
out vec4 oColor;
// Luminance in the middle part of the picture, before exposure.
void main() {
  vec2 uv = 0.5 + 0.5 * uLens.xy + (vUv - 0.5) * 0.72;
  vec3 c = textureLod(uSource, uv, 0.0).rgb * uWhite.rgb;
  oColor = vec4(dot(c, vec3(0.2126, 0.7152, 0.0722)), 0.0, 0.0, 1.0);
}
