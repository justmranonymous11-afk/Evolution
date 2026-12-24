// One disc per body node on the bed below it: ambient light the body blocks.
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec4 aSphere;  // camera-relative centre, radius
layout(location = 2) in vec4 aPlane;   // bed normal, height of the centre above the bed
#include <frame>
out vec2 vAt;
flat out vec2 vShape;
void main() {
  vec3 side = normalize(abs(aPlane.z) < 0.9 ? cross(aPlane.xyz, vec3(0.0, 0.0, 1.0)) : cross(aPlane.xyz, vec3(1.0, 0.0, 0.0)));
  vec3 other = cross(aPlane.xyz, side);
  float reach = 3.2 * aSphere.w + 1.2 * aPlane.w;
  vec3 foot = aSphere.xyz - aPlane.xyz * aPlane.w;
  vAt = aCorner * reach;
  vShape = vec2(aSphere.w, max(aPlane.w, 0.6 * aSphere.w));
  vec3 rel = foot + (side * aCorner.x + other * aCorner.y) * reach;
  // Lift towards the eye by a hair so the disc wins the depth test against its own bed.
  gl_Position = project(rel);
  gl_Position.z = (encodeDepth(gl_Position.w * 0.9995 - 2e-6) * 2.0 - 1.0) * gl_Position.w;
}
