#include <frame>
#include <noise>
#include <fields>
#include <light>
#include <clouds>
in vec3 vRel;
in vec3 vNormal;
uniform vec4 uHole;      // xyz direction, w cosine: the planet mesh yields to the close-range bed
uniform sampler2DShadow uShadowMap;
out vec4 oColor;

float shadowAt(vec3 rel, float ndl) {
  if (uLamp.y <= 0.0) return 1.0;
  vec4 q = uShadowProj * vec4(rel, 1.0);
  vec3 s = q.xyz * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  // Soft edge: the star is no point, and waves blur it further.
  const int TAPS = 20;
  float lit = 0.0;
  for (int i = 0; i < TAPS; i++) {
    float r = sqrt((float(i) + 0.5) / float(TAPS));
    float t = float(i) * 2.399963;
    lit += texture(uShadowMap, vec3(s.xy + vec2(cos(t), sin(t)) * r * 0.0055, s.z - 0.0012));
  }
  vec2 edge = smoothstep(vec2(0.0), vec2(0.08), s.xy) * smoothstep(vec2(0.0), vec2(0.08), 1.0 - s.xy);
  return mix(1.0, lit / float(TAPS), uLamp.y * edge.x * edge.y);
}

// Light focused by the waves. The pattern is illustrative; its strength follows the streamed
// wave height and the depth, and it moves only with simulated time.
float caustics(vec3 p, vec3 up, Light l) {
  float strength = uLamp.z * smoothstep(0.0, 0.02, uSea.w) * exp(-max(l.depth, 0.0) * 0.10)
    * smoothstep(0.02, 0.5, l.depth);
  if (strength < 0.01) return 1.0;
  vec3 q = p - l.dir * (dot(p, up) / max(dot(l.dir, up), 0.3));
  float t = uDrift.w;
  float a = texture(uNoise, q / 1.9 + vec3(t, 0.3 * t, 0.0)).b;
  float b = texture(uNoise, q / 1.3 + vec3(0.37, -0.6 * t, t)).b;
  float web = pow(sat(1.0 - abs(a - b) * 2.4), 5.0);
  return mix(1.0, 0.72 + 1.5 * web, strength);
}

// Gradient of one noise channel by forward differences.
vec3 relief(vec3 q, int channel, float e) {
  float c = texture(uNoise, q)[channel];
  return vec3(texture(uNoise, q + vec3(e, 0.0, 0.0))[channel], texture(uNoise, q + vec3(0.0, e, 0.0))[channel],
    texture(uNoise, q + vec3(0.0, 0.0, e))[channel]) - c;
}

void main() {
  vec3 p = uCam.xyz + vRel;
  float r = length(p);
  vec3 dir = p / r;
  if (dot(dir, uHole.xyz) > uHole.w) discard;
  vec3 n = normalize(vNormal);
  float h = r - uWorld.x;
  float below = uWorld.y - h;

  vec4 f0 = textureLod(uField0, dir, 0.0);
  vec4 f1 = textureLod(uField1, dir, 0.0);
  vec4 f3 = textureLod(uField3, dir, 0.0);
  vec4 f4 = textureLod(uField4, dir, 0.0);

  // Fine relief of sediment and rock, each octave faded out before it could alias. Illustrative:
  // it is centred on the streamed bed and never lifts or tints a region as a whole.
  float px = viewDepth() * uLens.w;
  float grain = 0.0;
  float speck = 0.0;
  float hollow = 0.0;
  float slope = 1.0 - dot(n, dir);
  float rugged = 0.0;
  if (uLamp.z > 0.5 && px > 0.008) {
    // Texture between the streamed cells, seen from afar: rougher where the streamed uplift is.
    float far = smoothstep(0.008, 0.05, px);
    float rough = 0.35 + 1.4 * sat(f1.z * 0.6 + slope * 3.0);
    vec3 q0 = p / 27.0;
    vec3 q1 = p / 8.3 + 0.19;
    vec2 seen = 1.0 - smoothstep(vec2(0.35, 0.10), vec2(0.9, 0.30), vec2(px));
    vec3 g = relief(q0, 0, 0.010) * seen.x * 0.55 + relief(q1, 0, 0.010) * seen.y * 0.50;
    g *= far * rough * mix(0.35, 1.0, smoothstep(0.4, -0.2, below));
    n = normalize(n - (g - n * dot(g, n)));
    rugged = ((texture(uNoise, q0).r - 0.5) * seen.x + (texture(uNoise, q1).g - 0.5) * 0.7 * seen.y) * far;
    grain += rugged * 0.34;
  }
  if (uLamp.z > 0.5 && px < 0.06) {
    vec4 seen = 1.0 - smoothstep(vec4(0.03, 0.0035, 0.0009, 0.00022), vec4(0.06, 0.010, 0.0028, 0.0007), vec4(px));
    vec3 g = vec3(0.0);
    g += relief(p / 2.9, 0, 0.006) * seen.x * 1.2;
    if (seen.y > 0.0) {
      vec3 q = p / 0.47;
      g += relief(q, 1, 0.010) * seen.y * 0.85;
      float lump = texture(uNoise, q).g - 0.5;
      grain += lump * 0.20 * seen.y;
      hollow += lump * seen.y;
    }
    if (seen.z > 0.0) {
      vec3 q = p / 0.098 + 0.37;
      g += relief(q, 1, 0.010) * seen.z * 0.62;
      float bead = texture(uNoise, q).g;
      grain += (bead - 0.5) * 0.26 * seen.z;
    }
    if (seen.w > 0.0) {
      vec3 q = p / 0.019 + 0.71;
      g += relief(q, 1, 0.012) * seen.w * 0.55;
      float bead = texture(uNoise, q).g;
      grain += (bead - 0.5) * 0.34 * seen.w;
      // Shell and dark mineral grit among the sand.
      speck += (smoothstep(0.93, 0.98, bead) - 0.7 * smoothstep(0.06, 0.02, bead)) * 0.55 * seen.w;
    }
    float finest = 1.0 - smoothstep(0.00012, 0.00032, px);
    if (finest > 0.0) grain += (texture(uNoise, p / 0.0067 + 0.13).g - 0.5) * 0.45 * finest;
    n = normalize(n - (g - n * dot(g, n)));
  }

  // Rock and sediment from streamed crust type, crust age, uplift, relief and rain.
  float crust = smoothstep(0.35, 0.65, f1.x);
  float cover = 1.0 - exp(-f1.y * 100.0 / 40.0);
  float bare = smoothstep(0.03, 0.16, slope);
  vec3 basalt = vec3(0.060, 0.056, 0.056);
  vec3 ooze = vec3(0.420, 0.350, 0.250);
  vec3 ocean = mix(basalt, ooze, cover * (1.0 - 0.75 * bare));
  vec3 sand = vec3(0.500, 0.400, 0.265);
  vec3 soil = vec3(0.235, 0.165, 0.105);
  vec3 granite = vec3(0.255, 0.215, 0.185);
  float wet = f3.z;
  vec3 land = mix(sand, soil, sat(wet * 1.1 - 0.15) * smoothstep(-0.3, 0.6, -below));
  land = mix(land, granite, sat(bare * 0.8 + f1.z * 0.35 + rugged * 0.5));
  vec3 albedo = mix(ocean, land, crust);
  albedo = mix(albedo, vec3(0.42, 0.24, 0.075), 0.55 * smoothstep(0.25, 0.9, f1.w)); // vent iron and sulfur
  albedo *= max(1.0 + grain + 0.55 * speck, 0.15);

  // Living carbon in the pigments of the organisms counted there, on a saturating scale.
  // Close up the organisms themselves are drawn, so the tint gives way to them.
  vec4 f5 = textureLod(uField5, dir, 0.0);
  float life = (1.0 - exp(-f5.a / 0.8)) * smoothstep(0.004, 0.03, px);
  albedo = mix(albedo, f5.rgb / max(f5.a, 1e-5) * 0.30 * (1.0 + grain), 0.78 * life);

  // Snow fraction and ice thickness are streamed; snow does not lie under water.
  float snow = max(f3.x, smoothstep(0.0, 0.04, f0.y)) * smoothstep(0.0, 0.25, -below);
  albedo = mix(albedo, vec3(0.84, 0.88, 0.92), snow * (1.0 - 0.35 * bare));

  Light l = lightAt(dir, r);
  float ndl = sat(dot(n, l.dir));
  float open = (0.5 + 0.5 * dot(n, dir)) * (1.0 + 0.5 * min(hollow, 0.0));
  float shade = cloudShadow(dir, max(r, uWorld.x + uWorld.y));
  vec3 beam = l.beam * ndl * shadowAt(vRel, ndl) * shade * caustics(p, dir, l);
  vec3 color = albedo / PI * (beam + l.ambient * open * mix(0.75, 1.0, shade));

  // Observer lamp beside the camera.
  if (uLamp.x > 0.0) {
    vec3 toLamp = -vRel + uUp.xyz * 0.12 * uFocus.w - uRight.xyz * 0.10 * uFocus.w;
    float d = length(toLamp);
    float fall = sq(uFocus.w / max(d, 0.2 * uFocus.w));
    color += albedo / PI * uLamp.x * fall * sat(dot(n, toLamp / d)) * waterTransmittance(below > 0.0 ? d : 0.0);
  }

  // Lava glows only where the streamed flux is positive, at the streamed temperature.
  if (f3.w > 0.0) {
    float t = max(f4.x * 1000.0, 300.0);
    vec3 planck = 1.0 / (exp(vec3(14388.0) / (vec3(0.64, 0.55, 0.45) * t)) - 1.0);
    vec3 ref = vec3(1.0 / (exp(14388.0 / (0.64 * 1250.0)) - 1.0));
    float vein = uLamp.z > 0.5 ? smoothstep(0.80, 0.98, texture(uNoise, p / 7.0).r + 0.5 * f3.w) : 0.12;
    color += 2.6 * planck / ref * vec3(1.0, 0.55, 0.25) * vein * sat(f3.w * 6.0);
  }
  oColor = vec4(min(color, vec3(400.0)), 1.0);
  gl_FragDepth = encodeDepth(viewDepth());
}
