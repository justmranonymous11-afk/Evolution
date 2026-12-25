// Planet mesh and the finer ground around the focus share this stage. Positions are relative to an anchor.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aLift; // illustrative terrain, metres
uniform float uLift; // its share
uniform vec3 uAnchorRel; // anchor minus camera
out vec3 vRel;
out vec3 vNormal;
#include <frame>
void main() {
  vRel = aPos + uAnchorRel;
  vRel += normalize(uCam.xyz + vRel) * aLift * uLift;
  vNormal = aNormal;
  gl_Position = project(vRel);
}
