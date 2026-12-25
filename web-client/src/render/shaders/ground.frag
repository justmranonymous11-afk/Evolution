#include <frame>
#include <noise>
#include <fields>
#include <light>
#include <clouds>
#include <caustics>
#include <shadow>
in vec3 vRel;
in vec3 vNormal;
uniform vec4 uHole;      // xyz direction, w cosine: the planet mesh yields to the close-range bed
uniform samplerCube uTerrain; // terrain.ts: gradient of the added height plus direction times that height, river
uniform float uLift;          // share of that terrain in the ground: shape, shading and colours come and go together
out vec4 oColor;

float shadowAt(vec3 rel, vec3 n) {
  if (uLamp.y <= 0.0) return 1.0;
  // From afar the ground casts the shadows itself: start off it, so it does not shade itself in stripes.
  float span = shadowSpan();
  bool self = span > 8.0;
  vec3 s = (uShadowProj * vec4(self ? rel + n * span * 0.004 : rel, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  if (!self) {
    float depth = uWorld.x + uWorld.y - length(uCam.xyz + rel);
    vec2 edge = smoothstep(vec2(0.0), vec2(0.08), s.xy) * smoothstep(vec2(0.0), vec2(0.08), 1.0 - s.xy);
    return mix(1.0, softShadow(s, depth, 0.0012), uLamp.y * edge.x * edge.y);
  }
  float turn = 6.2832 * interleaved(gl_FragCoord.xy);
  float lit = 0.0;
  for (int i = 0; i < 8; i++) {
    float r = sqrt((float(i) + 0.5) / 8.0);
    float t = float(i) * 2.399963 + turn;
    lit += texture(uShadowMap, vec3(s.xy + vec2(cos(t), sin(t)) * r * 0.0024, s.z - 0.0012));
  }
  return mix(1.0, lit / 8.0, uLamp.y);
}

// Glow of a black body at t kelvin, against one of 1300 K in red.
vec3 lavaGlow(float t) {
  vec3 planck = 1.0 / (exp(vec3(14388.0) / (vec3(0.61, 0.55, 0.46) * t)) - 1.0);
  return planck * (exp(14388.0 / (0.61 * 1300.0)) - 1.0) * vec3(1.0, 1.15, 0.6);
}

// Gradient of one noise channel by forward differences, and its value.
vec4 relief(vec3 q, int channel, float e) {
  float c = texture(uNoise, q)[channel];
  return vec4(vec3(texture(uNoise, q + vec3(e, 0.0, 0.0))[channel], texture(uNoise, q + vec3(0.0, e, 0.0))[channel],
    texture(uNoise, q + vec3(0.0, 0.0, e))[channel]) - c, c);
}

// Ripple marks of the sediment, a hand apart: gradient of their height, and in w -1 in a trough to 1 on a
// crest. Illustrative, as the grain is. Their run is fixed to the planet.
vec4 ripples(vec3 p, float px) {
  const vec3 AXIS = vec3(0.4082, -0.5774, 0.7071);
  float seen = 1.0 - smoothstep(0.012, 0.030, px);
  if (seen <= 0.0) return vec4(0.0);
  vec3 bend = 0.62 * (textureLod(uNoise, p / 5.1, 0.0).rga - 0.5) + 0.10 * (textureLod(uNoise, p / 0.9, 0.0).gar - 0.5);
  float at = (dot(p, AXIS) + dot(bend, vec3(1.0))) * (2.0 * PI / 0.115);
  float some = smoothstep(0.35, 0.75, textureLod(uNoise, p / 7.7 + 0.4, 0.0).r); // patches, with flat bed between
  float wave = sin(at + 0.35 * sin(at)); // steeper on one side
  return vec4(AXIS * cos(at) * 0.34, wave) * seen * some;
}

// Grains of sand about `size` metres wide, packed at random: slope of the grain at `p` as a gradient, and
// in w how far `p` is from its gaps, 0 to 1. `kind` is a random number of the grain. Illustrative.
vec4 sand(vec3 p, float size, out vec3 kind) {
  vec3 q = p / size - 0.5;
  vec3 i = floor(q);
  vec3 f = q - i;
  float first = 9.0, second = 9.0;
  vec3 to = vec3(0.0);
  for (int k = 0; k < 8; k++) {
    vec3 o = vec3(k & 1, (k >> 1) & 1, k >> 2);
    uvec3 h = uvec3(ivec3(i + o)) * 1664525u + 1013904223u;
    h.x += h.y * h.z; h.y += h.z * h.x; h.z += h.x * h.y;
    h ^= h >> 16u;
    h.x += h.y * h.z; h.y += h.z * h.x; h.z += h.x * h.y;
    vec3 r = vec3(h >> 8u) / 16777216.0;
    vec3 d = o + 0.7 * (r - 0.5) - f;
    float away = dot(d, d);
    if (away < first) { second = first; first = away; to = d; kind = r; }
    else second = min(second, away);
  }
  return vec4(to, smoothstep(0.0, 0.28, sqrt(second) - sqrt(first)));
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
  vec4 f2 = textureLod(uField2, dir, 0.0);
  vec4 f3 = textureLod(uField3, dir, 0.0);
  vec4 f4 = textureLod(uField4, dir, 0.0);

  // Fine relief of sediment and rock, each octave faded out before it could alias. Illustrative:
  // it is centred on the streamed bed and never lifts or tints a region as a whole.
  float px = viewDepth() * uLens.w;
  float grain = 0.0;
  float speck = 0.0;
  float hollow = 0.0;
  float crag = 0.0;   // unevenness from half a metre down to a hand, frays the edges of rock and silt
  float slope = 1.0 - dot(n, dir);
  float rugged = 0.0;
  float cut = 0.0;    // height the rivers have left (+) or taken (-) against the streamed ground, metres
  float river = 0.0;
  // Rock and sediment from streamed crust type, crust age, uplift, relief and rain.
  float crust = smoothstep(0.35, 0.65, f1.x);
  float cover = 1.0 - exp(-f1.y * 100.0 / 40.0);
  if (uLamp.z > 0.5) {
    // Broad tones, one to seven metres wide.
    rugged = texture(uNoise, p / 27.0).r - 0.5 + 0.7 * (texture(uNoise, p / 8.3 + 0.19).g - 0.5);
    grain += rugged * 0.24;
  }
  if (uLamp.z > 0.5 && uLift > 0.0) {
    // Hills and valleys between the streamed cells, seen from afar.
    float far = uLift * smoothstep(1.0, 0.0, below);
    vec4 land = texture(uTerrain, dir);
    cut = dot(land.xyz, dir);
    vec3 g = dir - n / max(dot(n, dir), 0.2) + (land.xyz - dir * cut) * far;
    slope = 1.0 - inversesqrt(1.0 + dot(g, g));
    // Shaded as on a relief map: gentle slopes are drawn steeper than they are, steep ones are not.
    g *= 1.0 + 1.6 * far / (1.0 + 5.0 * dot(g, g));
    n = normalize(dir - g);
    cut *= far;
    river = land.a * far;
  }
  if (uLamp.z > 0.5 && px < 0.06) {
    // Seen at a low angle a pixel is longer than it is wide, and the smallest grains go first.
    float foot = px * inversesqrt(max(dot(normalize(vNormal), normalize(-vRel)), 0.05));
    vec4 seen = 1.0 - smoothstep(vec4(0.03, 0.0060, 0.0014, 0.00016), vec4(0.06, 0.018, 0.0045, 0.00042), vec4(px, px, px, foot));
    vec3 g = vec3(0.0);
    vec4 broad = relief(p / 2.9, 0, 0.006);
    // Steep faces are the most broken ones.
    g += broad.xyz * seen.x * (1.2 + 1.8 * smoothstep(0.03, 0.16, slope));
    crag = (broad.w - 0.5) * seen.x;
    float soft = smoothstep(0.1, 0.5, below) * (1.0 - smoothstep(0.02, 0.08, slope)) * (0.35 + 0.65 * max(cover, crust));
    if (soft > 0.0 && uMake.x > 0.5) {
      vec4 marks = ripples(p, px) * soft;
      g += marks.xyz;
      grain += 0.07 * marks.w;
      hollow += 0.35 * marks.w;
    }
    if (seen.y > 0.0) {
      vec3 q = p / 0.47;
      vec4 lumps = relief(q, 1, 0.010);
      g += lumps.xyz * seen.y * 0.80;
      float lump = lumps.w - 0.5;
      grain += lump * 0.12 * seen.y;
      hollow += lump * seen.y;
    }
    if (seen.z > 0.0) {
      vec3 q = p / 0.098 + 0.37;
      vec4 lumps = relief(q, 1, 0.010);
      g += lumps.xyz * seen.z * 0.55;
      grain += (lumps.w - 0.5) * 0.13 * seen.z;
    }
    float loose = smoothstep(0.08, 0.35, max(cover, crust) + 0.5 * crag + 0.3 * rugged); // the rest is bare rock
    float drifts = 1.0 - smoothstep(0.0006, 0.0020, px);
    if (drifts > 0.0) {
      // Darker and paler grains gather in streaks a few millimetres wide.
      vec4 fleck = texture(uNoise, p / 0.047 + 0.71);
      grain += (0.30 * (fleck.g - 0.5) + 0.22 * (fleck.r - 0.5)) * drifts;
      // From too far off to tell the grains apart, what is seen are clumps of them.
      float clumps = smoothstep(0.00008, 0.00032, foot) * (1.0 - smoothstep(0.0005, 0.0016, foot));
      if (clumps > 0.0) {
        vec4 clump = relief(p / 0.029 + 0.71, 2, 0.016);
        g -= clump.xyz * clumps * 0.38;
        grain += (0.26 * (smoothstep(0.0, 0.45, clump.w) - 0.72) + 0.9 * (textureLod(uNoise, p / 0.021 + 0.29, 1.6).g - 0.5)) * clumps;
      }
    }
    if (seen.w > 0.0) {
      vec3 kind;
      vec4 one = sand(p, 0.00085, kind);
      float part = seen.w;
      // Round grains with gaps between them; in rock the faces of crystals, each tilted its own way.
      g += mix((kind - 0.5) * 0.32, one.xyz * 1.1, loose) * part;
      grain += (mix(0.24, 0.50, loose) * (kind.x - 0.5) + 0.34 * (one.w - 0.8) * loose) * part;
      speck += (step(0.94, kind.y) - 0.9 * step(0.93, kind.z)) * mix(0.4, 1.0, loose) * part;
      if (uMake.x > 0.5) {
        // Now and then a coarse one, half sunk in the rest; in rock a hole left by a bubble.
        vec4 coarse = sand(p + 0.31, 0.0052, kind);
        float round = step(0.86, kind.x) * smoothstep(0.30, 0.22, length(coarse.xyz)) * coarse.w
          * (1.0 - smoothstep(0.0004, 0.0012, foot));
        g = mix(g, coarse.xyz * mix(-2.4, 2.4, loose), round);
        grain = mix(grain, mix(-0.5, 0.9 * (kind.y - 0.45), loose), round);
      }
    }
    n = normalize(n - (g - n * dot(g, n)));
  }

  float bare = smoothstep(0.03, 0.16, slope * (1.0 + 1.4 * crag));
  vec3 basalt = vec3(0.060, 0.056, 0.056);
  vec3 ooze = vec3(0.420, 0.350, 0.250);
  // Sediment rests under water; ocean crust that stands out of the sea is bare rock and its scree.
  float dry = smoothstep(-0.2, 0.5, -below);
  vec3 scree = vec3(0.150, 0.122, 0.100);
  vec3 ocean = mix(mix(basalt, vec3(0.110, 0.096, 0.086), dry), mix(ooze, scree, dry), cover * (1.0 - 0.75 * bare));
  // Land, from the streamed rain, temperature, crust age and height above the sea: pale sand where it is
  // dry, dark soil where it rains, iron red in warmth and grey brown in cold, old crust the darkest.
  float wet = smoothstep(0.18, 0.80, f3.z + 0.10 * rugged);
  float warm = smoothstep(0.88, 1.0, f0.x);
  vec3 sand = mix(vec3(0.330, 0.290, 0.240), vec3(0.455, 0.320, 0.190), warm);
  vec3 soil = mix(vec3(0.150, 0.130, 0.108), vec3(0.185, 0.098, 0.055), warm);
  vec3 land = mix(sand, soil, wet * smoothstep(-0.3, 0.6, -below));
  land *= mix(1.12, 0.82, smoothstep(9.0, 16.0, f1.y));
  // Lowlands gather bright sediment; uplands and steep faces are bare rock.
  vec3 granite = mix(vec3(0.215, 0.195, 0.180), vec3(0.235, 0.165, 0.125), warm);
  land *= mix(1.15, 1.0, smoothstep(2.3, 3.0, -below));
  granite *= 1.0 + 0.5 * crag;
  land = mix(land, granite, sat(0.45 * smoothstep(3.0, 4.2, -below) + 0.8 * bare + f1.z * 0.35 + rugged * 0.3));
  // Rivers bare older, darker beds on the way down and leave silt along their course.
  land *= clamp(1.0 + 0.16 * cut, 0.70, 1.15);
  land = mix(land, mix(vec3(0.400, 0.330, 0.235), vec3(0.120, 0.105, 0.080), wet), 0.55 * smoothstep(0.15, 0.7, river * (1.0 + 1.6 * crag)));
  vec3 albedo = mix(ocean, land, crust);
  albedo = mix(albedo, vec3(0.42, 0.24, 0.075), 0.55 * smoothstep(0.25, 0.9, f1.w)); // vent iron and sulfur
  albedo *= max(1.0 + grain + 0.55 * speck, 0.15);
  // Ground the sea has just left stays dark. Illustrative: the stream has no tide and no wet shore.
  if (uLamp.z > 0.5) albedo *= mix(0.62, 1.0, smoothstep(0.0, 0.35, abs(-below - 0.05)));

  // Living carbon in the pigments of the organisms counted there, on a saturating scale.
  // Close up the organisms themselves are drawn, so the tint gives way to them.
  vec4 f5 = textureLod(uField5, dir, 0.0);
  float life = (1.0 - exp(-f5.a / 0.8)) * smoothstep(0.004, 0.03, px);
  albedo = mix(albedo, f5.rgb / max(f5.a, 1e-5) * 0.30 * (1.0 + grain), 0.78 * life);

  // Snow fraction and ice thickness are streamed; snow does not lie under water.
  float share = max(f3.x, smoothstep(0.0, 0.04, f0.y));
  float snow = share * (1.0 - 0.35 * bare);
  if (uLamp.z > 0.5) {
    // Illustrative inside a cell: snow slides off steep faces and leaves gullies and the snow line ragged.
    float hold = share * 1.30 + 0.45 * rugged - 1.25 * smoothstep(0.40, 0.72, slope) - 0.10;
    snow = share * smoothstep(0.0, 0.50, hold);
  }
  snow *= smoothstep(0.0, 0.25, -below);
  albedo = mix(albedo, vec3(0.82, 0.87, 0.92) * (1.0 + 0.10 * rugged), snow);

  Light l = lightAt(dir, r);
  float ndl = sat(dot(n, l.dir));
  // From afar a face that is turned from the star stays dark up to its crest, however round it is shaded.
  if (shadowSpan() > 8.0) ndl *= smoothstep(0.0, 0.14, dot(normalize(cross(dFdx(vRel), dFdy(vRel))), l.dir));
  float open = (0.5 + 0.5 * dot(n, dir)) * (1.0 + 0.5 * min(hollow, 0.0));
  // The foot of a mountain sees less sky: compare with the mean height of the cells around.
  open *= 1.0 - 0.45 * smoothstep(0.3, 6.0, f4.w - h);
  float shade = cloudShadow(dir, max(r, uWorld.x + uWorld.y));
  vec3 beam = l.beam * ndl * shadowAt(vRel, normalize(vNormal)) * shade;
  if (l.depth > 0.0) beam *= caustics(p, dir, l.dir, l.depth, f2.w, px);
  vec3 falls = beam + l.ambient * open * mix(0.75, 1.0, shade);
  if (l.depth <= 0.0) falls += lightFromBelow(dir, n, f0.a);
  vec3 color = albedo / PI * falls;

  // Observer lamp beside the camera.
  if (uLamp.x > 0.0) {
    vec3 toLamp = -vRel + uUp.xyz * 0.12 * uFocus.w - uRight.xyz * 0.10 * uFocus.w;
    float d = length(toLamp);
    float fall = sq(uFocus.w / max(d, 0.2 * uFocus.w));
    color += albedo / PI * uLamp.x * fall * sat(dot(n, toLamp / d)) * waterTransmittance(below > 0.0 ? d : 0.0);
  }

  // Lava glows only where the streamed flux is positive, at the streamed temperature: seams between
  // plates of dark crust, their number and width set by the flux. The seams cool towards their edges and
  // light the crust beside them.
  if (f3.w > 0.0) {
    float t = max(f4.x * 1000.0, 300.0);
    float flow = 1.0 - exp(-24.0 * f3.w);
    float seam = 0.10, near = 0.10, warmth = 1.0;
    if (uLamp.z > 0.5) {
      vec3 q = p + 1.1 * (texture(uNoise, p / 7.0).rga - 0.5); // cracks are never straight
      float big = texture(uNoise, q / 23.0 + 0.11).b, small = texture(uNoise, ASLANT * q / 9.0 + 0.53).b;
      float reach = smoothstep(0.80 - 0.75 * flow, 1.0 - 0.45 * flow, texture(uNoise, p / 17.0 + 0.3).r);
      float wide = 0.07 + 0.13 * flow;
      float seen = wide + 0.45 * px; // a seam thinner than a pixel keeps its light
      float wander = 0.55 + 0.9 * texture(uNoise, p / 5.0).g;
      float a = big / (seen * wander), b = small / (1.2 * seen * wander);
      seam = max(exp(-a * a), 0.6 * exp(-b * b)) * reach * wide / seen;
      warmth = 0.80 + 0.20 * max(exp(-2.0 * a * a), exp(-2.0 * b * b));
      near = (1.0 / (1.0 + sq(big / 0.16)) + 0.35 / (1.0 + sq(small / 0.20))) * reach * (0.4 + 2.2 * wide);
    }
    color += lavaGlow(t * warmth) * flow * 40.0 * seam;
    // Light of the seams on the plates between them: a tenth of what a seam gives reaches a hand's breadth on.
    color += albedo / PI * lavaGlow(t * 0.96) * flow * 85.0 * near * (0.55 + 0.45 * dot(n, dir));
  }
  oColor = vec4(min(color, vec3(400.0)), 1.0);
  gl_FragDepth = encodeDepth(viewDepth());
}
