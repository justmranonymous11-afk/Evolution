precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;
precision highp samplerCube;
precision highp sampler2DShadow;

// Shared per-frame state. Positions handed to shaders are camera-relative, planet-fixed axes, metres.
layout(std140) uniform Frame {
  mat4 uViewProj;
  mat4 uShadowProj;   // camera-relative position to shadow map
  vec4 uCam;          // xyz camera from the planet centre, w its radius
  vec4 uRight;        // xyz axis, w tan(half horizontal field)
  vec4 uUp;           // xyz axis, w tan(half vertical field)
  vec4 uFwd;          // xyz axis, w far distance
  vec4 uLens;         // xy lens shift, z exposure, w metres per pixel at one metre
  vec4 uDepth;        // x scale, y 1 / log2(1 + far * scale), zw viewport pixels
  vec4 uSun;          // xyz direction to the star (streamed), w streamed luminosity
  vec4 uStar;         // rgb colour of the streamed star temperature, w temperature
  vec4 uWorld;        // x reference radius, y streamed sea level, z streamed dust, w streamed sulfate
  vec4 uAir;          // x organic haze from the streamed CH4/CO2, y scale height, z haze height, w cloud height
  vec4 uMake;         // x 1 for the full picture, 0 for the cheaper one, y streamed wave height at the focus
  vec4 uDrift;        // xyz streamed current at the focus, w caustic drift, wrapped at 10
  vec4 uFocus;        // xyz camera-relative focus, w focus distance
  vec4 uLamp;         // x observer lamp, y shadow map strength, z illustrative texture, w aperture
  vec4 uWhite;        // rgb gains of the camera white balance, w share of the print for views from orbit
};

const float PI = 3.14159265;

float sat(float x) { return clamp(x, 0.0, 1.0); }
float sq(float x) { return x * x; }
#ifdef FRAGMENT
float viewDepth() { return 1.0 / gl_FragCoord.w; }
#endif
// Width of the shadow map in metres: it holds organisms close up, the ground from afar.
float shadowSpan() { return 2.0 / length(vec3(uShadowProj[0].x, uShadowProj[1].x, uShadowProj[2].x)); }
// Turns a tiled noise off the axes of the planet: a flat piece of ground then cuts through its repeats
// at a slant, and no row of them lines up.
const mat3 ASLANT = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);
float encodeDepth(float z) { return log2(1.0 + z * uDepth.x) * uDepth.y; }
float decodeDepth(float d) { return (exp2(d / uDepth.y) - 1.0) / uDepth.x; }
vec4 project(vec3 rel) {
  vec4 p = uViewProj * vec4(rel, 1.0);
  p.z = 0.0; // depth is logarithmic and written per fragment
  return p;
}
