// Per-creature state shared by the creature stages.
const int NODE_TEXELS = 6;
uniform sampler2D uNodes; // rows of creatures: rotation, dual part, tissue 0-3, tissue 4-7, state, sphere
uniform int uRow;
uniform mat3 uCellAxes;   // cell frame (east, north, up) to planet axes
uniform vec3 uRootRel;    // body root minus camera

vec4 nodeTexel(int node, int k) { return texelFetch(uNodes, ivec2(node * NODE_TEXELS + k, uRow), 0); }

vec3 turn(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

// Dual quaternion blend with every quaternion brought to the hemisphere of the first.
void blendPose(ivec4 bone, vec4 weight, out vec4 rot, out vec4 dual) {
  vec4 first = nodeTexel(bone.x, 0);
  rot = first * weight.x;
  dual = nodeTexel(bone.x, 1) * weight.x;
  for (int i = 1; i < 4; i++) {
    if (weight[i] <= 0.0) continue;
    vec4 q = nodeTexel(bone[i], 0);
    float s = dot(q, first) < 0.0 ? -weight[i] : weight[i];
    rot += q * s;
    dual += nodeTexel(bone[i], 1) * s;
  }
  float inv = 1.0 / length(rot);
  rot *= inv;
  dual *= inv;
}

vec3 posed(vec4 rot, vec4 dual, vec3 p) {
  vec3 t = 2.0 * (rot.w * dual.xyz - dual.w * rot.xyz + cross(rot.xyz, dual.xyz));
  return turn(rot, p) + t;
}
