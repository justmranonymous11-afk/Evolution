// The ground as seen from the star, for the shadows mountains cast.
layout(location = 0) in vec3 aPos;
layout(location = 2) in float aLift;
uniform vec3 uAnchorRel;
uniform float uLift;
#include <frame>
void main() { gl_Position = uShadowProj * vec4(aPos * (1.0 + aLift * uLift / max(length(aPos), 1.0)) + uAnchorRel, 1.0); }
