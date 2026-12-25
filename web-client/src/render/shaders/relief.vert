// The ground as seen from the star, for the shadows mountains cast.
layout(location = 0) in vec3 aPos;
layout(location = 2) in float aLift;
uniform vec3 uAnchorRel;
uniform float uLift;
uniform vec4 uHole;
#include <frame>
void main() {
  vec3 rel = aPos + uAnchorRel;
  vec3 dir = normalize(uCam.xyz + rel);
  // The coarse planet mesh sinks out of the way of the finer ground, or it would shade its valleys.
  rel += dir * (dot(dir, uHole.xyz) > uHole.w ? -2.0 : aLift * uLift);
  gl_Position = uShadowProj * vec4(rel, 1.0);
}
