layout(location = 0) in vec3 aPos;
layout(location = 2) in uvec4 aBone;
layout(location = 3) in vec4 aWeight;
#include <frame>
#include <creature>
void main() {
  vec4 rot, dual;
  blendPose(ivec4(aBone), aWeight, rot, dual);
  gl_Position = uShadowProj * vec4(uCellAxes * posed(rot, dual, aPos) + uRootRel, 1.0);
}
