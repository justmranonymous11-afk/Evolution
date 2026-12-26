// Suspended particles: depth cues only. They fill a box that wraps around the eye, are pinned to
// the water and drift with the streamed current, so parallax is right; they are not data.
#include <frame>
#include <light>
layout(location = 0) in vec4 aSeed;
uniform vec3 uShift;     // way of the water past the eye so far, in boxes, wrapped at 1
uniform vec2 uCloudSize; // box edge, particle radius
out float vSoft;
out vec3 vLight;
void main() {
  float box = uCloudSize.x;
  vec3 rel = (fract(aSeed.xyz + uShift) - 0.5) * box;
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
  float near = smoothstep(0.30, 0.50, z / max(focus, 1e-6)); // one right before the lens would only be a blur
  if (r > uWorld.x + uWorld.y || near <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); }
  Light l = lightAt(up, r);
  vec3 lamp = vec3(uLamp.x) * sq(focus / max(length(rel), 0.3 * focus)) * waterTransmittance(length(rel));
  float mu = dot(normalize(rel), l.dir);
  float phase = 0.05 + 0.35 * pow(sat(mu * 0.5 + 0.5), 6.0);
  vLight = (l.beam * phase + l.ambient * 0.08 + lamp * 0.07) * waterTransmittance(length(rel)) * min(dim, 1.0) * edge * near * 0.7;
  // Spread over a disc a particle is dim and soft, however long the exposure is.
  float shown = uLens.z * max(vLight.r, max(vLight.g, vLight.b));
  vLight *= min(1.0, mix(0.6, 0.10, smoothstep(1.5, 7.0, drawn)) / max(shown, 1e-9));
  vSoft = clamp(1.5 / drawn, 0.5, 1.0);
}
