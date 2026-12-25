// Planet mesh and close-range bed share this stage. Positions are relative to uAnchor.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aLift; // illustrative terrain on the planet mesh, metres
uniform float uLift; // its share
uniform vec3 uAnchorRel; // anchor minus camera
out vec3 vRel;
out vec3 vNormal;
#include <frame>
void main() {
  vRel = aPos * (1.0 + aLift * uLift / max(length(aPos), 1.0)) + uAnchorRel;
  vNormal = aNormal;
  gl_Position = project(vRel);
}
