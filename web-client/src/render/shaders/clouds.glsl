// Cloud layer. The streamed optical depth of a cell fixes how much cloud it has. With illustrative
// texture on, that amount is spread into masses and wisps finer than a cell, drawn out along the
// streamed wind. `clouds.ts` holds the same pattern and constants and finds, per cell, the level and
// gain that keep the mean of the cell at the streamed value. `clouds.frag` paints the result into a
// cube map whenever the streamed depth or wind has changed, so a picture reads it only once per place.
uniform samplerCube uClouds; // optical depth as drawn

const float FRAY_WIDE_TILE = 40.0;
const float FRAY_WIDE = 6.0;
const float FRAY_FINE_TILE = 15.0;
const float FRAY_FINE = 2.5;
const float SWIRL_TILE = 43.0;
const float SWIRL = 6.0;
const float TAPS = 13.0;
const float REACH = 6.0;
const float CALM = 5.0;
const float MASS_TILE = 40.0;
const float MASS = 0.28;
const float WISP_TILE = 26.0;
const float WISP = 0.34;
const float STRAND_TILE = 13.0;
const float STRAND = 0.24;
const float PUFF_TILE = 9.0;
const float PUFF = 0.20;
const float EVEN = 0.25;
const float BROKEN = 0.75;
const float LEVEL = 1.5;

float noiseAt(vec3 p, float tile, int channel) { return textureLod(uNoise, p / tile, 0.0)[channel]; }

vec3 triple(vec3 p, float tile, int channel) {
  return vec3(noiseAt(p, tile, channel), noiseAt(vec3(p.y + 7.0, p.z, p.x), tile, channel),
    noiseAt(vec3(p.z, p.x + 13.0, p.y), tile, channel)) - 0.5;
}

vec3 cloudFray(vec3 p) {
  return p + FRAY_WIDE * triple(p, FRAY_WIDE_TILE, 0) + FRAY_FINE * triple(p, FRAY_FINE_TILE, 1);
}

float cloudLumps(vec3 p, vec3 wind) {
  vec3 q = p + SWIRL * triple(p, SWIRL_TILE, 3);
  vec3 draw = wind * (REACH / (CALM + length(wind)));
  float sum = 0.0;
  float weight = 0.0;
  for (float i = 0.0; i < TAPS; i++) {
    float t = (2.0 * i + 1.0) / TAPS - 1.0;
    float w = 1.0 - 0.75 * abs(t);
    vec3 at = q + draw * t;
    sum += w * (WISP * noiseAt(at, WISP_TILE, 0) + STRAND * noiseAt(at, STRAND_TILE, 0));
    weight += w;
  }
  return MASS * noiseAt(q, MASS_TILE, 0) + sum / weight + PUFF * noiseAt(q, PUFF_TILE, 1);
}

float cloudShape(float lumps, float centre, float spread, float mean) {
  float s = EVEN + BROKEN * min(1.0, mean);
  float x = LEVEL * tanh((lumps - centre) / (spread * LEVEL));
  return exp(s * (x - 0.5 * s));
}

// Optical depth of the layer above `dir`, averaged over `foot` metres. Close by, small curls with a
// mean of one take over where the cube map runs out of detail.
float cloudTau(vec3 dir, float foot) {
  if (uLamp.z < 0.5) return textureLod(uField0, dir, 0.0).a;
  float tau = textureLod(uClouds, dir, max(log2(foot * float(textureSize(uClouds, 0).x) * 0.637 / uAir.w), 0.0)).r;
  if (foot > 0.12) return tau;
  vec3 p = ASLANT * dir * uAir.w;
  float near = 1.0 - smoothstep(0.04, 0.12, foot);
  float curl = textureLod(uNoise, p / 5.3, max(log2(foot * 12.0), 0.0)).g - 0.5;
  float finer = 1.0 - smoothstep(0.012, 0.035, foot);
  float mist = finer > 0.0 ? finer * (textureLod(uNoise, p / 1.7 + 0.12 * curl, max(log2(foot * 38.0), 0.0)).g - 0.5) : 0.0;
  return tau * max(1.0 + near * 0.75 * curl + 0.5 * mist, 0.0);
}

// Reflectance of a non-absorbing cloud, Lacis and Hansen (1974), for optical depth along the path.
float cloudReflect(float tau) {
  return 0.13 * tau / (1.0 + 0.13 * tau);
}

// Light left by the clouds between `dir` at radius r and the star. The star's disc and light
// scattered inside the cloud blur the edge of the shadow over about a metre.
float cloudShadow(vec3 dir, float r) {
  float mu = dot(dir, uSun.xyz);
  if (mu < 0.02 || r > uAir.w) return 1.0;
  float b = r * mu;
  float t = -b + sqrt(b * b + uAir.w * uAir.w - r * r);
  return 1.0 - cloudReflect(cloudTau(normalize(dir * r + uSun.xyz * t), 1.1) / max(mu, 0.25));
}
