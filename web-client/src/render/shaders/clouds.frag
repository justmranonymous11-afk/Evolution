// One face of the cloud cube map: see clouds.glsl.
#include <frame>
#include <noise>
#include <fields>
#include <clouds>
in vec2 vUv;
uniform vec3 uFace[3]; // direction of the middle of the face, along its rows, along its columns
out vec4 oColor;
void main() {
  vec2 at = vUv * 2.0 - 1.0;
  vec3 dir = normalize(uFace[0] + uFace[1] * at.x + uFace[2] * at.y);
  vec3 p = dir * uAir.w;
  float mean = exp(textureLod(uField6, normalize(cloudFray(p)), 0.0).w);
  vec3 level = textureLod(uField6, dir, 0.0).xyz; // centre, spread, log gain
  float lumps = cloudLumps(p, textureLod(uField2, dir, 0.0).xyz);
  oColor = vec4(exp(level.z) * mean * cloudShape(lumps, level.x, max(level.y, 0.02), mean), 0.0, 0.0, 1.0);
}
