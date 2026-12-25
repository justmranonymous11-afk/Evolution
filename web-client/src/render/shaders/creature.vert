layout(location = 0) in vec3 aPos;     // rest pose, relative to the root node
layout(location = 1) in vec4 aNormal;  // xyz normal, w openness
layout(location = 2) in uvec4 aBone;
layout(location = 3) in vec4 aWeight;
layout(location = 4) in vec3 aLimb;    // rest pose, along the limb to its parent node
#include <frame>
#include <light>
#include <creature>
out vec3 vRest;
out vec3 vRestNormal;
out vec3 vRestEye;   // towards the eye, in the axes of the rest pose
out vec3 vRestSun;   // towards the star, likewise
out vec3 vLimb;
out vec3 vNormal;
out vec3 vRel;
out vec4 vTissueA;
out vec4 vTissueB;
out vec4 vState;   // voltage, mineral, radius, openness
void main() {
  vec4 rot, dual;
  ivec4 bone = ivec4(aBone);
  blendPose(bone, aWeight, rot, dual);
  vRest = aPos;
  vRestNormal = aNormal.xyz;
  vLimb = aLimb;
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
  vRel = uCellAxes * posed(rot, dual, aPos) + uRootRel;
  vec4 back = vec4(-rot.xyz, rot.w);
  vRestEye = turn(back, -vRel * uCellAxes);
  vRestSun = turn(back, starInWater(normalize(uCam.xyz + vRel)) * uCellAxes);
  gl_Position = project(vRel);
  // Triangles are far smaller than their distance, so depth per vertex is exact enough and
  // hidden fragments are skipped before shading.
  gl_Position.z = (encodeDepth(max(gl_Position.w, 0.0)) * 2.0 - 1.0) * gl_Position.w;
}
