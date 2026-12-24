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
  float a = interleaved(gl_FragCoord.xy) * 6.2831853;
  mat2 turn = mat2(cos(a), sin(a), -sin(a), cos(a));
  // Penumbra widens with height above the bed as the star and scattered light are not points.
  float lit = 0.0;
  for (int i = 0; i < 12; i++) {
    float r = sqrt((float(i) + 0.5) / 12.0);
    float t = float(i) * 2.399963;
    vec2 o = turn * vec2(cos(t), sin(t)) * r * 0.0065;
    lit += texture(uShadowMap, vec3(s.xy + o, s.z - 0.0012));
  }
  vec2 edge = smoothstep(vec2(0.0), vec2(0.08), s.xy) * smoothstep(vec2(0.0), vec2(0.08), 1.0 - s.xy);
  return mix(1.0, lit / 12.0, uLamp.y * edge.x * edge.y);
}

// Light focused by the waves. The pattern is illustrative; its strength follows the streamed
// wave height and the depth, and it moves only with simulated time.
float caustics(vec3 p, vec3 up, Light l) {
  float strength = uLamp.z * smoothstep(0.0, 0.02, uSea.w) * exp(-max(l.depth, 0.0) * 0.10)
    * smoothstep(0.02, 0.5, l.depth);
  if (strength < 0.01) return 1.0;
  vec3 q = p - l.dir * (dot(p, up) / max(dot(l.dir, up), 0.3));
  float t = uDrift.w * 0.06;
  float a = texture(uNoise, q / 1.9 + vec3(t, 0.3 * t, 0.0)).b;
  float b = texture(uNoise, q / 1.3 + vec3(0.37, -0.6 * t, t)).b;
  float web = pow(sat(1.0 - abs(a - b) * 2.4), 5.0);
  return mix(1.0, 0.72 + 1.5 * web, strength);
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

  // Fine sediment and rock grain, faded out before it could alias.
  float px = viewDepth() * uLens.w;
  float grain = 0.0;
  float slope = 1.0 - dot(n, dir);
  if (uLamp.z > 0.5 && px < 0.05) {
    float a0 = 1.0 - smoothstep(0.02, 0.05, px);
    float a1 = 1.0 - smoothstep(0.0012, 0.0045, px);
    float a2 = 1.0 - smoothstep(0.00012, 0.00045, px);
    vec3 e = vec3(0.004, 0.0, 0.0);
    vec3 q0 = p / 1.7;
    vec3 q1 = p / 0.142;
    vec3 q2 = p / 0.021;
    float n0 = texture(uNoise, q0).a;
    float n1 = texture(uNoise, q1).g;
    float n2 = texture(uNoise, q2).g;
    vec3 g0 = vec3(texture(uNoise, q0 + e.xyy).a, texture(uNoise, q0 + e.yxy).a, texture(uNoise, q0 + e.yyx).a) - n0;
    vec3 g1 = vec3(texture(uNoise, q1 + e.xyy).g, texture(uNoise, q1 + e.yxy).g, texture(uNoise, q1 + e.yyx).g) - n1;
    vec3 g2 = vec3(texture(uNoise, q2 + e.xyy).g, texture(uNoise, q2 + e.yxy).g, texture(uNoise, q2 + e.yyx).g) - n2;
    vec3 g = g0 * a0 * 3.0 + g1 * a1 * 2.4 + g2 * a2 * 1.7;
    n = normalize(n - (g - n * dot(g, n)));
    grain = (n0 - 0.5) * a0 * 0.5 + (n1 - 0.5) * a1 * 0.55 + (n2 - 0.5) * a2 * 0.5;
  }

  // Rock and sediment from streamed crust type, crust age, uplift, relief and rain.
  float crust = smoothstep(0.35, 0.65, f1.x);
  float cover = 1.0 - exp(-f1.y * 100.0 / 40.0);
  float bare = smoothstep(0.03, 0.16, slope);
  vec3 basalt = vec3(0.060, 0.056, 0.056);
  vec3 ooze = vec3(0.355, 0.300, 0.215);
  vec3 ocean = mix(basalt, ooze, cover * (1.0 - 0.75 * bare));
  vec3 sand = vec3(0.500, 0.400, 0.265);
  vec3 soil = vec3(0.235, 0.165, 0.105);
  vec3 granite = vec3(0.255, 0.215, 0.185);
  float wet = f3.z;
  vec3 land = mix(sand, soil, sat(wet * 1.1 - 0.15) * smoothstep(-0.3, 0.6, -below));
  land = mix(land, granite, sat(bare * 0.8 + f1.z * 0.35));
  vec3 albedo = mix(ocean, land, crust);
  albedo = mix(albedo, vec3(0.42, 0.24, 0.075), 0.55 * smoothstep(0.25, 0.9, f1.w)); // vent iron and sulfur
  albedo *= 1.0 + grain;

  // Living carbon: the median streamed pigment, on a saturating scale.
  float life = 1.0 - exp(-f0.z / 0.8);
  albedo = mix(albedo, albedo * 0.35 + uPigment.rgb * vec3(0.16, 0.27, 0.19), 0.72 * life);

  // Snow fraction and ice thickness are streamed; snow does not lie under water.
  float snow = max(f3.x, smoothstep(0.0, 0.04, f0.y)) * smoothstep(0.0, 0.25, -below);
  albedo = mix(albedo, vec3(0.80, 0.84, 0.89), snow * (1.0 - 0.45 * bare));

  Light l = lightAt(dir, r);
  float ndl = sat(dot(n, l.dir));
  float open = 0.5 + 0.5 * dot(n, dir);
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
