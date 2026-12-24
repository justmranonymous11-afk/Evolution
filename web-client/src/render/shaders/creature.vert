layout(location = 0) in vec3 aPos;     // rest pose, relative to the root node
layout(location = 1) in vec4 aNormal;  // xyz normal, w openness
layout(location = 2) in uvec4 aBone;
layout(location = 3) in vec4 aWeight;
#include <frame>
#include <creature>
out vec3 vLocal;
out vec3 vRest;
out vec3 vNormal;
out vec3 vRel;
out vec4 vTissueA;
out vec4 vTissueB;
out vec4 vState;   // voltage, mineral, radius, openness
void main() {
  vec4 rot, dual;
  ivec4 bone = ivec4(aBone);
  blendPose(bone, aWeight, rot, dual);
  vLocal = posed(rot, dual, aPos);
  vRest = aPos;
  vNormal = turn(rot, aNormal.xyz);
  vTissueA = vec4(0.0);
  vTissueB = vec4(0.0);
  vec3 state = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (aWeight[i] <= 0.0) continue;
    vTissueA += aWeight[i] * nodeTexel(bone[i], 2);
    vTissueB += aWeight[i] * nodeTexel(bone[i], 3);
    state += aWeight[i] * nodeTexel(bone[i], 4).xyz;
  }
  vState = vec4(state, aNormal.w);
  vRel = uCellAxes * vLocal + uRootRel;
  gl_Position = project(vRel);
}
