// Depth of field for close-range views: a disc gather whose radius is the circle of confusion.
#include <frame>
#include <noise>
in vec2 vUv;
uniform sampler2D uSource; // rgb, path length in a
out vec4 oColor;
float coc(float z) {
  float f = uFocus.w;
  return clamp(uLamp.w * abs(z - f) / max(z, 1e-4) / (f * uLens.w), 0.0, 22.0);
}
void main() {
  vec4 c = texelFetch(uSource, ivec2(gl_FragCoord.xy), 0);
  if (uLamp.w <= 0.0) { oColor = c; return; }
  float zc = c.a;
  float rc = coc(zc);
  vec3 sum = c.rgb;
  float weight = 1.0;
  float spin = interleaved(gl_FragCoord.xy) * 6.2831853;
  const int TAPS = 40;
  for (int i = 0; i < TAPS; i++) {
    float r = sqrt((float(i) + 0.5) / float(TAPS)) * 22.0;
    float a = spin + float(i) * 2.399963;
    vec4 s = textureLod(uSource, vUv + vec2(cos(a), sin(a)) * r / uDepth.zw, 0.0);
    float rs = coc(s.a);
    // A sample reaches this pixel only if its own disc does; nearer sharp things stay sharp.
    float reach = s.a > zc * 1.02 ? min(rs, rc) : rs;
    float w = smoothstep(r - 1.5, r + 1.0, reach);
    sum += s.rgb * w;
    weight += w;
  }
  oColor = vec4(sum / weight, zc);
}
