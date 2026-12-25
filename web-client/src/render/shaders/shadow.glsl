// Soft shadows of bodies: the further off what casts it, the wider the edge of a shadow. The star is a
// disc, and under water waves and scattering spread its light further.
uniform sampler2DShadow uShadowMap;
uniform sampler2D uShadowDepth; // the same map, read as depth

const float WATER_SPREAD = 0.024;  // the same after a metre of water; it grows with the root of the depth
const float SHADOW_DEEP = 4.0;     // depth of the map over its width

// `s`: place in the map. `depth`: water above, metres.
float softShadow(vec3 s, float depth, float bias) {
  float spread = STAR_SPREAD + WATER_SPREAD * sqrt(max(depth, 0.0));
  float turn = 6.2832 * interleaved(gl_FragCoord.xy);
  int taps = uMake.x > 0.5 ? 16 : 9;
  // How far off is what stands in the light? Look as wide as a body half a map away would blur.
  float wide = clamp(spread * 0.5, 0.004, 0.03);
  float sum = 0.0, found = 0.0;
  for (int i = 0; i < 8; i++) {
    float r = sqrt((float(i) + 0.5) / 8.0) * wide;
    float a = float(i) * 2.399963;
    float z = textureLod(uShadowDepth, s.xy + r * vec2(cos(a), sin(a)), 0.0).r;
    if (z < s.z - bias) { sum += z; found += 1.0; }
  }
  // In widths of the map. The few looks can all miss what casts a shadow here, so finding nothing is no
  // proof of light: then the edge is drawn at its sharpest.
  float away = found < 0.5 ? 0.0 : (s.z - sum / found) * SHADOW_DEEP;
  float blur = clamp(away * spread, 0.0010, wide);
  float lit = 0.0;
  for (int i = 0; i < taps; i++) {
    float r = sqrt((float(i) + 0.5) / float(taps)) * blur;
    float a = float(i) * 2.399963 + turn;
    lit += texture(uShadowMap, vec3(s.xy + r * vec2(cos(a), sin(a)), s.z - bias));
  }
  return lit / float(taps);
}
