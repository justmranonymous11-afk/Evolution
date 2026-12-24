// Suspended particles: depth cues only. They fill a box that wraps around the eye, are pinned to
// the water and drift with the streamed current, so parallax is right; they are not data.
#include <frame>
#include <light>
layout(location = 0) in vec4 aSeed;
uniform vec3 uBox;      // eye position modulo the box, planet axes
uniform vec2 uCloudSize; // box edge, particle radius
out float vSoft;
out vec3 vLight;
void main() {
  float box = uCloudSize.x;
  vec3 q = aSeed.xyz * box + uDrift.xyz * uDrift.w;
  vec3 rel = mod(q - uBox + box * 0.5, box) - box * 0.5;
  float z = dot(rel, uFwd.xyz);
  float edge = 1.0 - smoothstep(0.34 * box, 0.5 * box, length(rel));
  float size = uCloudSize.y * (0.35 + 0.9 * sq(sq(aSeed.w)));
  vec3 p = uCam.xyz + rel;
  float r = length(p);
  vec3 up = p / r;
  gl_Position = project(rel);
  gl_Position.z = (encodeDepth(max(z, 0.0)) * 2.0 - 1.0) * gl_Position.w;
  // Out-of-focus particles spread into dim discs.
  float focus = uFocus.w;
  float coc = uLamp.w * abs(z - focus) / max(z, 1e-4);
  float radius = size + coc * 0.75;
  float px = radius / max(z * uLens.w, 1e-9);
  float drawn = clamp(px, 0.8, 14.0);
  gl_PointSize = 2.0 * drawn + 1.0;
  float dim = sq(size / max(drawn * z * uLens.w, 1e-9));
  if (r > uWorld.x + uWorld.y || z < 0.06 * focus) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); }
  Light l = lightAt(up, r);
  vec3 lamp = vec3(uLamp.x) * sq(focus / max(length(rel), 0.3 * focus)) * waterTransmittance(length(rel));
  float mu = dot(normalize(rel), l.dir);
  float phase = 0.05 + 0.35 * pow(sat(mu * 0.5 + 0.5), 6.0);
  vLight = (l.beam * phase + l.ambient * 0.08 + lamp * 0.07) * waterTransmittance(length(rel)) * min(dim, 1.0) * edge * 0.7;
  vSoft = clamp(1.5 / drawn, 0.05, 1.0);
}
