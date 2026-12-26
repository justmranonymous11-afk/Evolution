#include <frame>
#include <noise>
#include <light>
#include <caustics>
#include <shadow>
in vec3 vRest;
in vec3 vRestNormal;
in vec3 vRestEye;
in vec3 vRestSun;
in vec3 vLimb;    // along the limb towards the rest of the body
in vec3 vNormal;
in vec3 vRel;
in vec4 vTissueA; // photosynthetic, chemosynthetic, gut, muscle
in vec4 vTissueB; // neural, structural, hydrostatic + vascular, lipid + adhesive + cuticle
in vec4 vState;   // voltage, mineral, radius, openness
uniform mat3 uCellAxes;
uniform sampler2D uBehind;       // the lit bed, for what shows through thin tissue
uniform vec3 uAbsorb;            // absorption of the streamed pigment wavelength, rgb
uniform vec3 uSkin;              // streamed chromatophore reflectance
uniform vec3 uGlow;              // streamed bioluminescence
uniform vec4 uVital;             // gut fill, energy
uniform vec3 uTissue[8];         // display colours of the tissue channels (palette.ts)
out vec4 oColor;

float shadowAt(vec3 rel, vec3 n, float bias) {
  if (uLamp.y <= 0.0) return 1.0;
  // Start a few texels off the skin, so a body does not shade itself in stripes.
  float span = 1.0 / length(vec3(uShadowProj[0].x, uShadowProj[1].x, uShadowProj[2].x));
  vec3 s = (uShadowProj * vec4(rel + n * span * 0.0042, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  return mix(1.0, softShadow(s, uWorld.x + uWorld.y - length(uCam.xyz + rel), bias), uLamp.y);
}

// Way out of a limb of radius r along d, from the point o relative to its axis.
float wayOut(vec3 o, vec3 d, float r) {
  float b = dot(o, d);
  return -b + sqrt(max(b * b + r * r - dot(o, o), 0.0));
}

void main() {
  vec3 n = normalize(uCellAxes * vNormal);
  vec3 v = normalize(-vRel);
  vec3 up = normalize(uCam.xyz + vRel);
  float r = length(uCam.xyz + vRel);
  float px = viewDepth() * uLens.w;
  float radius = max(vState.z, 1e-4);
  float fine = uLamp.z;
  float energy = uVital.y;

  vec3 rn = normalize(vRestNormal);
  vec3 re = normalize(vRestEye);
  vec3 rs = normalize(vRestSun);

  // Skin relief, fixed to the body. Illustrative.
  float near = fine * (1.0 - smoothstep(0.00025, 0.0009, px));
  if (near > 0.0) {
    vec3 c = vRest / 0.0155;
    const vec2 e = vec2(0.012, 0.0);
    vec4 here = texture(uNoise, c);
    vec3 g = vec3(texture(uNoise, c + e.xyy).b, texture(uNoise, c + e.yxy).b, texture(uNoise, c + e.yyx).b) - here.b;
    vec3 k = vec3(texture(uNoise, c * 0.4 + e.xyy).g, texture(uNoise, c * 0.4 + e.yxy).g, texture(uNoise, c * 0.4 + e.yyx).g)
      - texture(uNoise, c * 0.4).g;
    g = -g * 0.22 + k * 0.34;
    vec3 tilt = (g - rn * dot(g, rn)) * near;
    rn = normalize(rn - tilt);
    n = normalize(n - uCellAxes * (tilt)); // rest and posed axes differ little for so small a tilt
  }
  float nv = sat(dot(n, v));

  Light l = lightAt(up, r);
  float open = vState.w;
  float sun = shadowAt(vRel, normalize(uCellAxes * vNormal), 0.0014);
  vec3 beam = l.beam * mix(0.12, 1.0, sun);
  if (l.depth > 0.0) beam *= caustics(uCam.xyz + vRel, up, l.dir, l.depth, uMake.y, px);
  vec3 toLamp = normalize(v + uUp.xyz * 0.55 - uRight.xyz * 0.45);
  vec3 lamp = vec3(uLamp.x) * sq(uFocus.w / max(length(vRel), 0.3 * uFocus.w)) * waterTransmittance(length(vRel));
  // Light scattered in the water comes mostly from above; the bed returns some from below.
  vec3 bounce = (l.beam * max(dot(l.dir, up), 0.0) + l.ambient) * vec3(0.20, 0.17, 0.13);
  float sky = 0.5 + 0.5 * dot(n, up);
  vec3 around = (l.ambient * mix(0.10, 1.0, sky * sky) + bounce * (1.0 - sky)) * (0.18 + 0.82 * open);

  // March through the limb. Tissue amounts, pigment, gut fill and mineral are streamed; how the
  // tissues are layered between skin and axis is ours.
  float photo = vTissueA.x;
  float dense = 0.60 + 1.1 * photo + 1.6 * vTissueB.y + 1.2 * (vTissueA.y + vTissueA.w + vTissueB.x + vTissueB.w)
    + vTissueA.z * (1.0 + 5.0 * uVital.x) - 0.5 * vTissueB.z;
  vec3 rin = refract(-re, rn, 1.0 / 1.06);
  float chord = min(2.0 * radius * max(-dot(rin, rn), 0.02), 2.0 * radius);
  const int STEPS = 7;
  float ds = chord / float(STEPS);
  float jitter = interleaved(gl_FragCoord.xy + 5.0);
  vec3 pass = vec3(1.0);
  vec3 color = vec3(0.0);
  // Energy is streamed for the whole body: a full one is dense with pigment and shows amber reserves, a
  // spent one is pale and lets the light through.
  vec3 stored = mix(vec3(0.44, 0.50, 0.50), vec3(0.88, 0.70, 0.36), energy);
  float filled = 0.35 + 0.95 * energy;
  for (int i = 0; i < STEPS; i++) {
    float s = (float(i) + 0.42 + 0.16 * jitter) * ds;
    vec3 o = rn * radius + rin * s;                // from the limb axis
    float x = 1.0 - min(length(o) / radius, 1.0);  // 0 skin, 1 axis
    vec3 q = vRest + rin * s;
    float grain = 0.5, mottle = 0.5, cell = 0.5;
    if (fine > 0.5) {
      vec4 a = texture(uNoise, q / 0.0155);
      cell = mix(0.5, a.b, near);
      grain = mix(0.5, a.g, near);
      mottle = texture(uNoise, q / 0.052).r;
    }
    // A clear skin, pigmented cells below it, skeleton and gut towards the axis.
    float skin = smoothstep(0.02, 0.16, x);
    float band = skin * (1.0 - smoothstep(0.35, 0.85, x));
    float core = smoothstep(0.30, 0.75, x);
    float granules = band * photo * (0.62 + 0.95 * smoothstep(0.08, 0.60, cell)) * (0.35 + 1.3 * mottle) * (0.7 + 0.6 * grain) * filled;
    float bone = core * vTissueB.y * 2.2;
    float gut = core * vTissueA.z * 3.0;
    float food = gut * uVital.x * (0.5 + grain) * 2.5;
    float flesh = 0.22 + 0.5 * skin;

    vec4 mix_ = vec4(stored, 1.0) * flesh * 0.45;
    float drops = near * band * energy * smoothstep(0.80, 0.92, grain);
    mix_ += vec4(1.0, 0.80, 0.42, 1.0) * drops * 2.4;
    mix_ += vec4(uSkin * 0.5 + 0.5, 1.0) * granules;
    mix_ += vec4(uTissue[1], 1.0) * band * vTissueA.y * 1.8;
    mix_ += vec4(uTissue[2], 1.0) * gut;
    mix_ += vec4(0.16, 0.085, 0.025, 1.0) * food;
    mix_ += vec4(uTissue[3], 1.0) * (skin * vTissueA.w) * 2.2;
    mix_ += vec4(uTissue[4], 1.0) * smoothstep(0.70, 0.95, x) * vTissueB.x * 4.0;
    mix_ += vec4(uTissue[5], 1.0) * bone;
    mix_ += vec4(uTissue[7], 1.0) * band * vTissueB.w * 2.0 * (0.5 + grain);
    vec3 hue = mix_.rgb / mix_.a;
    float scatter = mix_.a * dense * 0.50 / radius;
    vec3 absorb = (uAbsorb * (granules * 3.6 + 0.16 * photo) + vec3(0.10, 0.12, 0.16) * flesh) / radius;

    float inSun = wayOut(o, rs, radius);
    float inEye = x * radius;
    vec3 k = absorb + scatter * 0.55;
    vec3 lit = beam * exp(-k * inSun) * 0.62 + around * exp(-k * inEye * 0.9) + lamp * exp(-k * (s + 0.3 * inEye)) * 0.75;
    vec3 t = exp(-(absorb + scatter) * ds);
    color += pass * hue * lit * scatter / (absorb + scatter) * (1.0 - t) / PI * 1.15;
    pass *= t;
  }
  color *= 1.0 + 0.9 * pow(sat(dot(-v, l.dir)), 3.0) * (1.0 - nv); // forward scattering at thin edges

  // What lies behind, bent a little by the body. Looking down a limb from its tip, that is more of the
  // same body and not the bed.
  vec2 bend = vec2(dot(n, uRight.xyz), dot(n, uUp.xyz)) * radius / px * 0.5;
  vec3 flesh = color / max(1.0 - pass, vec3(0.05)) * exp(-0.35 - 2.0 * photo * uAbsorb);
  vec4 behind = textureLod(uBehind, (gl_FragCoord.xy - bend) / uDepth.zw, 0.0);
  if (behind.a < 0.99 && l.depth > 0.0) {
    // No ground there: the glow of the open water, up to its surface.
    float climb = -dot(v, up);
    float way = climb > 0.0 ? min(l.depth / max(climb, 0.02), 14.0) : 14.0;
    behind.rgb += (1.0 - behind.a) * waterGlow(up, r, -climb, way, -dot(v, l.dir));
  }
  color += mix(flesh, behind.rgb, 1.0 - smoothstep(0.35, 0.80, dot(-re, vLimb))) * pass;

  // Wet surface. Soft tissue nearly matches the index of water; cuticle and mineral do not. Mineral
  // grains under the skin show only as glitter inside the highlights, where they mirror the light.
  float armour = sat(vState.y * 1.6 + vTissueB.w * 1.8);
  float f0 = mix(0.006, 0.040, armour);
  float rough = mix(0.36, 0.20, armour);
  float a2 = sq(rough * rough);
  float spicule = fine > 0.5 ? smoothstep(0.55, 0.95, texture(uNoise, vRest / 0.0068 + 0.31).g) * near : 0.3;
  float glitter = 1.0 + 3.0 * sat(3.0 * vState.y) * (spicule - 0.3 * near);
  for (int k = 0; k < 2; k++) {
    vec3 dirL = k == 0 ? l.dir : toLamp;
    vec3 power = k == 0 ? l.beam * sun : lamp;
    vec3 hv = normalize(dirL + v);
    float d = a2 / (PI * sq(sq(sat(dot(n, hv))) * (a2 - 1.0) + 1.0));
    float f = f0 + (1.0 - f0) * pow(1.0 - sat(dot(hv, v)), 5.0);
    color += power * sat(dot(n, dirL)) * d * f * glitter * 0.25 / max(sq(nv * 0.7 + 0.3), 0.05);
  }
  // The skin mirrors what is around: from below, the whole sky lies in a bright disc overhead (Snell's
  // window), and beside it there is only dim water.
  float window = l.depth > 0.0 ? 0.45 + 2.2 * smoothstep(0.52, 0.74, dot(reflect(-v, n), up)) : 0.4 + 0.6 * sky;
  color += around / PI * window * (f0 + (0.30 - f0) * pow(1.0 - nv, 4.0));
  // Mineral also pales the skin above it.
  color += vec3(0.95, 0.97, 1.0) * (beam * sat(dot(n, l.dir) * 0.7 + 0.3) + around) / PI * 0.05 * sat(3.0 * vState.y);

  // Light the body makes itself: streamed bioluminescence, and wound depolarisation of the
  // streamed membrane voltage (rest is about -0.7).
  color += uGlow * (0.5 + 0.5 * nv) * 1.8;
  color += vec3(0.35, 0.75, 1.0) * smoothstep(-0.35, 0.6, vState.x) * 1.2;

  oColor = vec4(min(color, vec3(400.0)), 1.0);
}
