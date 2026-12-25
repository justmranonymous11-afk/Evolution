// Star light through air and water. Uses frame.glsl.

const vec3 RAYLEIGH_TAU = vec3(0.050, 0.112, 0.262); // vertical, 640 / 540 / 450 nm
const vec3 HAZE_ABSORB = vec3(0.10, 0.42, 1.00);     // organic haze: absorbs blue
const float STAR_E = 10.0;
const float STAR_SPREAD = 0.0046; // half the width of the star at a distance of one: 0.53 degrees across

// Coastal sea water, per metre at 620 / 545 / 455 nm: one sees about 8 m far. Not streamed; `water.ts`
// holds the same values.
const vec3 WATER_A = vec3(0.300, 0.070, 0.062);
const vec3 WATER_B = vec3(0.430, 0.460, 0.510);
const vec3 WATER_KD = WATER_A + 0.18 * WATER_B;
// Most scattered light stays in the water and is scattered on: each channel gains by its share.
const vec3 WATER_GAIN = (WATER_A + WATER_B) / (WATER_A + 0.13 * WATER_B);
const float WATER_N = 1.34;

// Optical path through an exponential atmosphere, in scale heights (Schuler's Chapman function).
float chapman(float x, float h, float c) {
  float k = sqrt(x + h);
  if (c >= 0.0) return k / (k * c + 1.0) * exp(-h);
  float x0 = sqrt(max(1.0 - c * c, 0.0)) * (x + h);
  return 2.0 * sqrt(x0) * exp(min(x - x0, 0.0)) - k / (1.0 - k * c) * exp(-h);
}

float hazeTau() { return 0.045 + uWorld.z + uWorld.w; }

vec3 airTau(float rayleigh, float haze) {
  return RAYLEIGH_TAU * rayleigh + vec3(hazeTau()) * haze + HAZE_ABSORB * uAir.x * haze;
}

// Star light reaching radius r where the star stands at cosine mu; zero in the planet's shadow.
vec3 starTransmittance(float r, float mu) {
  float h = max(r - uWorld.x, 0.0);
  // Height of the ray over the horizon of the planet. The disc of the star sets, so night has a soft edge.
  float over = mu > 0.0 ? h + 0.5 * uWorld.x * mu * mu : r * sqrt(max(1.0 - mu * mu, 0.0)) - uWorld.x;
  float lit = smoothstep(-0.6, 1.2, over);
  if (lit <= 0.0) return vec3(0.0);
  float ray = chapman(uWorld.x / uAir.y, h / uAir.y, mu);
  float mie = chapman(uWorld.x / uAir.z, h / uAir.z, mu);
  return lit * exp(-airTau(ray, mie));
}

vec3 starLight(float r, float mu) {
  return STAR_E * uSun.w * uStar.rgb * starTransmittance(r, mu);
}

// Diffuse sky light on level ground.
vec3 skyLight(float mu) {
  vec3 scattered = vec3(1.0) - exp(-(RAYLEIGH_TAU * 1.3 + 0.35 * hazeTau()));
  float day = smoothstep(-0.12, 0.35, mu);
  return STAR_E * uSun.w * uStar.rgb * scattered * day * (0.25 + 0.55 * max(mu, 0.0));
}

float fresnel(float c, float eta) {
  float g2 = eta * eta - 1.0 + c * c;
  if (g2 <= 0.0) return 1.0;
  float g = sqrt(g2);
  float a = (g - c) / (g + c);
  float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
  return sat(0.5 * a * a * (1.0 + b * b));
}

// Direction to the star as seen from under water.
vec3 starInWater(vec3 up) {
  float mu = max(dot(up, uSun.xyz), 0.0);
  vec3 across = uSun.xyz - up * dot(up, uSun.xyz);
  across *= 1.0 / WATER_N;
  return normalize(across + up * sqrt(max(1.0 - (1.0 - mu * mu) / (WATER_N * WATER_N), 0.0)));
}

struct Light {
  vec3 dir;      // towards the star, refracted under water
  vec3 beam;     // irradiance on a surface facing it
  vec3 ambient;  // diffuse irradiance on level ground
  float depth;   // below the sea surface, metres; negative above it
};

Light lightAt(vec3 up, float r) {
  Light l;
  float sea = uWorld.x + uWorld.y;
  float mu = dot(up, uSun.xyz);
  l.depth = sea - r;
  vec3 beam = starLight(max(r, sea), mu);
  // High ground sees over the edge of night into sky that is still lit, but has less air above it.
  float high = max(r - sea, 0.0);
  vec3 sky = skyLight(mu + 0.6 * sqrt(2.0 * high / uWorld.x)) * mix(0.35, 1.0, exp(-high / (2.0 * uAir.y)));
  if (l.depth <= 0.0) {
    l.dir = uSun.xyz;
    l.beam = beam;
    l.ambient = sky;
    return l;
  }
  l.dir = starInWater(up);
  float muw = max(dot(l.dir, up), 0.3);
  float enter = 1.0 - fresnel(max(mu, 0.0), WATER_N);
  float horizon = smoothstep(-0.05, 0.12, mu);
  vec3 level = beam * max(mu, 0.0) * enter * horizon;
  vec3 direct = exp(-(WATER_A + WATER_B * 0.15) * l.depth / muw);
  // Scattered light has come a longer way than the depth, so it is bluer than the beam.
  vec3 diffuse = exp(-WATER_KD * 1.2 * l.depth);
  l.beam = level / muw * direct;
  l.ambient = sky * 0.9 * diffuse + level * diffuse * vec3(0.10, 0.17, 0.24) * (1.0 - exp(-0.5 * l.depth));
  return l;
}

// What the sea, its clouds and the land around send up to ground that stands `side` (0 to 1) away from
// the sky, `n` its normal: irradiance. Clouds are the streamed ones above the place.
vec3 lightFromBelow(vec3 up, vec3 n, float cloud) {
  float sea = uWorld.x + uWorld.y;
  vec3 out_ = n - up * dot(n, up);
  float mu = dot(normalize(up + 0.30 * out_), uSun.xyz);
  vec3 falls = starLight(sea, mu) * max(mu, 0.0) + skyLight(mu);
  return falls * (0.09 + 0.13 * cloud / (1.0 + 0.13 * cloud) * 1.5) * (0.5 - 0.5 * dot(n, up));
}

// Radiance scattered towards the eye along a water path that starts at depth d0 and gains
// slope * t metres of depth; toStar is the cosine between the path and the refracted star.
vec3 waterGlow(vec3 up, float r, float slope, float t, float toStar) {
  vec3 c = WATER_A + WATER_B;
  Light l = lightAt(up, r);
  float g = 0.80;
  float forward = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * toStar, 1.5) / (4.0 * PI);
  vec3 source = (l.ambient * 0.13 + l.beam * (0.035 + 0.12 * forward)) * WATER_B * WATER_GAIN * 0.17;
  vec3 k = c * 0.85 + WATER_KD * slope;
  vec3 kt = k * t;
  vec3 whole = mix((1.0 - exp(-kt)) / k, vec3(t) * (1.0 - 0.5 * kt), lessThan(abs(kt), vec3(1e-3)));
  return source * whole;
}

vec3 waterTransmittance(float t) { return exp(-(WATER_A + WATER_B) * 0.85 * t); }
