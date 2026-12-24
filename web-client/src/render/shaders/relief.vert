// The ground as seen from the star, for the shadows mountains cast.
layout(location = 0) in vec3 aPos;
uniform vec3 uAnchorRel;
#include <frame>
void main() { gl_Position = uShadowProj * vec4(aPos + uAnchorRel, 1.0); }
