#include <frame>
#include <noise>
#include <light>
#include <creature>
in vec3 vLocal;
in vec3 vRest;
in vec3 vNormal;
in vec3 vRel;
in vec4 vTissueA; // photosynthetic, chemosynthetic, gut, muscle
in vec4 vTissueB; // neural, structural, hydrostatic + vascular, lipid + adhesive + cuticle
in vec4 vState;
uniform sampler2D uBehind;       // the lit bed, for what shows through thin tissue
uniform sampler2DShadow uShadowMap;
uniform int uNodeCount;
uniform vec3 uSkin;              // streamed chromatophore reflectance
uniform vec3 uAbsorb;            // absorption of the streamed pigment wavelength, rgb
uniform vec3 uGlow;              // streamed bioluminescence
uniform vec4 uVital;             // gut fill, energy, selected, fade
out vec4 oColor;

// Display palette of tissues. Amounts are streamed; the hues are ours, since tissues have no
// streamed colour of their own.
const vec3 CHEMO = vec3(0.86, 0.52, 0.20);
const vec3 GUT_WALL = vec3(0.93, 0.62, 0.42);
const vec3 GUT_FILL = vec3(0.34, 0.20, 0.07);
const vec3 MUSCLE = vec3(0.95, 0.46, 0.38);
const vec3 NERVE = vec3(0.80, 0.78, 1.00);
const vec3 SKELETON = vec3(1.00, 0.94, 0.82);
const vec3 LIPID = vec3(1.00, 0.86, 0.48);

float shadowAt(vec3 rel, float bias) {
  if (uLamp.y <= 0.0) return 1.0;
  vec3 s = (uShadowProj * vec4(rel, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  float a = interleaved(gl_FragCoord.xy) * 6.2831853;
  float lit = 0.0;
  for (int i = 0; i < 6; i++) {
    float r = sqrt((float(i) + 0.5) / 6.0) * 0.004;
    float t = a + float(i) * 2.399963;
    lit += texture(uShadowMap, vec3(s.xy + r * vec2(cos(t), sin(t)), s.z - bias));
  }
  return mix(1.0, lit / 6.0, uLamp.y);
}

// Column of a soft rod along the segment a-b seen along the ray p + s v.
float rodColumn(vec3 p, vec3 v, vec3 a, vec3 b, out float along, out float ahead, out float d2) {
  vec3 u = b - a;
  vec3 w = p - a;
  float uu = dot(u, u);
  float uv = dot(u, v);
  float den = uu - uv * uv;
  float t = den > 1e-12 ? clamp((dot(u, w) - uv * dot(v, w)) / den, 0.0, 1.0) : 0.5;
  float s = dot(a + u * t - p, v);
  vec3 q = p + v * s - (a + u * t);
  along = t;
  ahead = s;
  d2 = dot(q, q);
  return 1.0 / sqrt(max(1.0 - uv * uv / max(uu, 1e-12), 0.12));
}

void main() {
  vec3 n = normalize(uCellAxes * vNormal);
  vec3 v = normalize(-vRel);
  vec3 p = uCam.xyz + vRel;
  float r = length(p);
  vec3 up = p / r;
  float radius = max(vState.z, 1e-4);
  float energy = uVital.y;
  float px = viewDepth() * uLens.w;

  // Fine surface texture fixed to the body. Illustrative; mean-preserving.
  float cells = 0.5;
  float mottle = 0.5;
  if (uLamp.z > 0.5) {
    float near = 1.0 - smoothstep(0.00004, 0.00022, px);
    vec3 q = vRest / 0.0135;
    mottle = texture(uNoise, q).g;
    if (near > 0.0) {
      vec3 c = vRest / 0.0062;
      const vec2 e = vec2(0.006, 0.0);
      cells = mix(0.5, texture(uNoise, c).b, near);
      vec3 g = vec3(texture(uNoise, c + e.xyy).b, texture(uNoise, c + e.yxy).b, texture(uNoise, c + e.yyx).b)
        - texture(uNoise, c).b;
      g = uCellAxes * g;
      n = normalize(n - (g - n * dot(g, n)) * 0.55 * near * (0.35 + vTissueB.y + vTissueB.w));
    }
  }
  float nv = sat(dot(n, v));

  // Inside: rods of tissue along the streamed body graph, integrated along the refracted view ray.
  vec3 vIn = transpose(uCellAxes) * refract(-v, n, 1.0 / 1.05);
  float gut = 0.0, fill = 0.0, muscle = 0.0, nerve = 0.0, bone = 0.0, body = 0.0, lipid = 0.0;
  for (int i = 0; i < uNodeCount; i++) {
    vec4 b = nodeTexel(i, 5);
    vec4 state = nodeTexel(i, 4);
    int parent = int(state.w + 0.5);
    vec4 a = nodeTexel(parent, 5);
    float t, s, d2;
    float stretch = parent == i ? 1.0 : 0.0;
    float slant = 1.0;
    if (parent == i) {
      vec3 o = b.xyz - vLocal;
      s = dot(o, vIn);
      d2 = max(dot(o, o) - s * s, 0.0);
      t = 1.0;
    } else {
      slant = rodColumn(vLocal, vIn, a.xyz, b.xyz, t, s, d2);
    }
    float rr = mix(a.w, b.w, t);
    if (s < 0.0 || d2 > rr * rr * 1.4) continue;
    float e = d2 / (rr * rr);
    vec4 ta = mix(nodeTexel(parent, 2), nodeTexel(i, 2), t);
    vec4 tb = mix(nodeTexel(parent, 3), nodeTexel(i, 3), t);
    float whole = exp(-e * 2.2) * slant;
    float core = exp(-e * 7.0) * slant;
    float axis = exp(-e * 26.0) * slant;
    body = max(body, whole);
    gut += ta.z * core;
    muscle += ta.w * whole;
    nerve += tb.x * axis;
    bone += tb.y * mix(axis, core, 0.35);
    lipid += tb.w * core;
  }
  fill = gut * uVital.x;

  float chord = 2.0 * radius * nv;
  float thick = chord / 0.004;
  float shell = 1.0 / (nv + 0.22);

  // Pigment sits in the outer layer with the photosynthetic tissue.
  float photo = vTissueA.x * mix(1.0, 0.55 + 0.9 * mottle, uLamp.z);
  float grains = mix(1.0, 0.62 + 0.76 * cells, uLamp.z);
  vec3 pigment = exp(-uAbsorb * photo * grains * (0.55 * shell + 1.25 * thick * 0.6) * (0.65 + 0.55 * energy));
  vec3 flesh = mix(vec3(0.80, 0.82, 0.78), vec3(0.98, 0.95, 0.86), energy);
  vec3 skin = mix(flesh, uSkin * 0.55 + 0.45, 0.65 * vTissueA.x) * pigment;
  skin = mix(skin, CHEMO, sat(vTissueA.y * 1.3));

  // Colour of the tissue mass under the skin.
  vec4 inner = vec4(flesh * pigment, 0.55);
  inner += vec4(GUT_WALL, 1.0) * gut * 2.4;
  inner += vec4(GUT_FILL, 1.0) * fill * 7.0;
  inner += vec4(MUSCLE, 1.0) * muscle * 2.6;
  inner += vec4(NERVE, 1.0) * nerve * 3.6;
  inner += vec4(SKELETON, 1.0) * bone * 3.4;
  inner += vec4(LIPID, 1.0) * lipid * 2.4;
  vec3 mass = inner.rgb / inner.a;
  float density = 0.42 + 1.5 * photo + 1.8 * vTissueB.y + 1.1 * (gut + muscle + lipid) + 3.0 * fill - 0.35 * vTissueB.z;

  Light l = lightAt(up, r);
  float open = vState.w;
  float sun = shadowAt(vRel, 0.0016);
  float ndl = dot(n, l.dir);
  float wrap = sat((ndl + 0.45) / 1.45);
  float through = pow(sat(dot(-v, l.dir) * 0.5 + 0.5), 4.0) * exp(-0.55 * density * thick);
  vec3 bounce = l.beam * max(dot(l.dir, up), 0.0) * vec3(0.17, 0.15, 0.11);
  vec3 around = l.ambient * mix(0.35, 1.0, 0.5 + 0.5 * dot(n, up)) + bounce * sat(0.5 - 0.5 * dot(n, up));
  around *= 0.30 + 0.70 * open;
  vec3 sunlit = l.beam * mix(0.35, 1.0, sun);

  vec3 toLamp = normalize(v + uUp.xyz * 0.55 - uRight.xyz * 0.45);
  vec3 lamp = vec3(uLamp.x) * sq(uFocus.w / max(length(vRel), 0.3 * uFocus.w)) * waterTransmittance(length(vRel));
  float lampWrap = sat((dot(n, toLamp) + 0.35) / 1.35);

  // Surface layer: diffuse, plus the bright rim of a thin scattering skin.
  float opacity = 1.0 - exp(-density * (0.30 * shell + 0.55 * thick));
  vec3 light = sunlit * wrap + around + lamp * lampWrap * (0.45 + 0.55 * open);
  vec3 color = mix(mass, skin, 0.42) * light / PI * opacity;
  float rim = pow(1.0 - nv, 2.6);
  color += mix(skin, vec3(1.0), 0.25) * rim * (sunlit * (0.10 + 0.32 * sat(dot(l.dir, -v) * 0.5 + 0.5)) + around * 0.35 + lamp * 0.10) / PI;
  color += mass * through * l.beam * mix(0.5, 1.0, sun) * 0.95 / PI;

  // Cuticle and mineral add a wet highlight; soft tissue nearly matches the index of water.
  float armour = sat(vState.y * 1.6 + vTissueB.w * 1.8);
  float f0 = mix(0.0025, 0.035, armour);
  float rough = mix(0.34, 0.17, armour);
  float a2 = sq(rough * rough);
  for (int k = 0; k < 2; k++) {
    vec3 dirL = k == 0 ? l.dir : toLamp;
    vec3 power = k == 0 ? sunlit * sun : lamp;
    float nl = sat(dot(n, dirL));
    vec3 hv = normalize(dirL + v);
    float nh = sat(dot(n, hv));
    float d = a2 / (PI * sq(nh * nh * (a2 - 1.0) + 1.0));
    float f = f0 + (1.0 - f0) * pow(1.0 - sat(dot(hv, v)), 5.0);
    color += power * nl * d * f * 0.25 / max(sq(nv * 0.7 + 0.3), 0.05);
  }
  // Mineral grains scatter white where the streamed mineral fraction is high.
  float spicule = uLamp.z > 0.5 ? smoothstep(0.90 - 0.5 * vState.y, 1.0, texture(uNoise, vRest / 0.0047).g) : vState.y;
  color += vec3(0.95, 0.97, 1.0) * light / PI * spicule * vState.y * 0.9;

  // Background through what tissue leaves clear, bent slightly by the surface.
  vec2 uv = gl_FragCoord.xy / uDepth.zw;
  vec2 bend = vec2(dot(n, uRight.xyz), dot(n, uUp.xyz)) * radius / (uLens.w * viewDepth()) * 0.5;
  vec3 behind = textureLod(uBehind, uv - bend / uDepth.zw, 0.0).rgb;
  color += behind * pigment * (1.0 - opacity);

  // Light the body makes itself: streamed bioluminescence, and wound depolarisation of the
  // streamed membrane voltage (rest is about -0.7).
  color += uGlow * (0.6 + 0.8 * mottle) * (0.5 + shell * 0.5) * 1.6;
  color += vec3(0.35, 0.75, 1.0) * smoothstep(-0.35, 0.6, vState.x) * 1.2;

  oColor = vec4(min(color, vec3(400.0)), 1.0);
  gl_FragDepth = encodeDepth(viewDepth());
}
