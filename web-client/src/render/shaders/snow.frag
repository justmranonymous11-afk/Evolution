precision highp float;
in float vSoft;
in vec3 vLight;
out vec4 oColor;
void main() {
  float r = length(gl_PointCoord * 2.0 - 1.0);
  oColor = vec4(vLight * (1.0 - smoothstep(1.0 - vSoft, 1.0, r)), 0.0);
}
