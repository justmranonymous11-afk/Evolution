// Planet mesh and close-range bed share this stage. Positions are relative to uAnchor.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
uniform vec3 uAnchorRel; // anchor minus camera
out vec3 vRel;
out vec3 vNormal;
#include <frame>
void main() {
  vRel = aPos + uAnchorRel;
  vNormal = aNormal;
  gl_Position = project(vRel);
}
