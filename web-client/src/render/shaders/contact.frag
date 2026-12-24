precision highp float;
in vec2 vAt;
flat in vec2 vShape;
out vec4 oColor;
void main() {
  float d2 = dot(vAt, vAt) + vShape.y * vShape.y;
  float block = vShape.x * vShape.x * vShape.y / (d2 * sqrt(d2)); // cosine-weighted sphere occlusion
  float edge = 1.0 - smoothstep(0.55, 1.0, length(vAt) / (3.2 * vShape.x + 1.2 * vShape.y));
  oColor = vec4(vec3(1.0 - 0.62 * min(block, 1.0) * edge), 1.0);
}
