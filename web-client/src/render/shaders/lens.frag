// Depth of field for close-range views: a disc gather whose radius is the circle of confusion.
#include <frame>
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
  // How far any neighbour spreads, so the samples stay as dense as the blur allows.
  float widest = rc;
  for (int i = 0; i < 8; i++) {
    float a = float(i) * 0.7853982;
    vec2 o = vec2(cos(a), sin(a)) * (i % 2 == 0 ? 7.0 : 15.0);
    float z = texelFetch(uSource, clamp(ivec2(gl_FragCoord.xy + o), ivec2(0), ivec2(uDepth.zw) - 1), 0).a;
    if (z < zc) widest = max(widest, coc(z));
  }
  if (widest < 0.6) { oColor = c; return; }
  vec3 sum = c.rgb;
  float weight = 1.0;
  const int TAPS = 40;
  for (int i = 0; i < TAPS; i++) {
    float r = sqrt((float(i) + 0.5) / float(TAPS)) * (widest + 0.5);
    float a = float(i) * 2.399963;
    vec4 s = textureLod(uSource, vUv + vec2(cos(a), sin(a)) * r / uDepth.zw, 0.0);
    float rs = coc(s.a);
    // A sample reaches this pixel only if its own disc does; nearer sharp things stay sharp.
    float reach = s.a > zc * 1.02 ? min(rs, rc) : rs;
    float w = smoothstep(r - 1.0, r + 1.0, reach);
    sum += s.rgb * w;
    weight += w;
  }
  // Softness sets in gradually, without a line on the ground where it starts.
  oColor = vec4(mix(c.rgb, sum / weight, smoothstep(0.6, 1.8, widest)), zc);
}
