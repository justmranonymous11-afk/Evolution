// Everything between the eye and the surfaces: air, clouds, the sea surface and sea water.
#include <frame>
#include <noise>
#include <fields>
#include <light>
#include <clouds>
#include <caustics>
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uSceneDepth;
uniform sampler2DShadow uShadowMap;
uniform vec4 uWaves[9]; // wave vector, radians per metre, and phase now (waves.ts)
out vec4 oColor;

const float NONE = 1e9;

vec2 sphere(vec3 o, vec3 d, float r) {
  float b = dot(o, d);
  float c = dot(o, o) - r * r;
  float h = b * b - c;
  if (h < 0.0) return vec2(NONE, -NONE);
  h = sqrt(h);
  return vec2(-b - h, -b + h);
}

// Shadow of the mountains on the sea and the cloud layer, at `rel` from the eye.
float reliefShadow(vec3 rel) {
  if (uFocus.w < 6.0) return 1.0;
  vec3 s = (uShadowProj * vec4(rel, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  float lit = 0.0;
  for (int i = 0; i < 4; i++) {
    lit += texture(uShadowMap, vec3(s.xy + (vec2(i & 1, i >> 1) - 0.5) * 0.0035, s.z - 0.0010));
  }
  return mix(1.0, lit * 0.25, uLamp.y);
}

// Scattering along [t0, t1] outside the water. Returns radiance; trans is the transmittance.
vec3 air(vec3 o, vec3 d, float t0, float t1, float dither, out vec3 trans) {
  trans = vec3(1.0);
  float top = uWorld.x + 7.0 * uAir.y;
  vec2 s = sphere(o, d, top);
  t0 = max(t0, max(s.x, 0.0));
  t1 = min(t1, s.y);
  if (t1 <= t0) return vec3(0.0);
  float mu = dot(d, uSun.xyz);
  float rayleigh = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
  float g = 0.76;
  float mie = 0.5 * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * mu, 1.5) / (4.0 * PI) + 0.5 / (4.0 * PI);
  const int STEPS = 14;
  float dt = (t1 - t0) / float(STEPS);
  vec3 sum = vec3(0.0);
  vec3 tau = vec3(0.0);
  vec3 star = STAR_E * uSun.w * uStar.rgb;
  for (int i = 0; i < STEPS; i++) {
    vec3 q = o + d * (t0 + (float(i) + 0.25 + 0.5 * dither) * dt);
    float r = length(q);
    float h = max(r - uWorld.x, 0.0);
    float dr = exp(-h / uAir.y) / uAir.y * dt;
    float dm = exp(-h / uAir.z) / uAir.z * dt;
    vec3 sr = RAYLEIGH_TAU * dr;
    vec3 sm = vec3(hazeTau() * dm * 0.92) + vec3(0.55, 0.42, 0.20) * uAir.x * dm * 0.5;
    vec3 dtau = airTau(dr, dm);
    vec3 lit = starTransmittance(r, dot(q, uSun.xyz) / r);
    vec3 view = exp(-(tau + 0.5 * dtau));
    // The last term stands in for light scattered more than once.
    sum += view * star * (lit * (sr * rayleigh + sm * mie) + sqrt(lit) * (sr + sm) * 0.022);
    tau += dtau;
  }
  trans = exp(-tau);
  return sum;
}

// The most a pixel holds, with its colour kept.
vec3 held(vec3 c) { return c * min(1.0, 400.0 / max(max(c.r, max(c.g, c.b)), 1e-6)); }

// The sky beyond the star is not simulated, so space stays black.
vec3 starDisc(vec3 d) {
  float away = length(d - uSun.xyz);
  if (away > 2.0 * STAR_SPREAD) return vec3(0.0);
  float edge = 0.7 * uLens.w; // a pixel
  return STAR_E * uSun.w * uStar.rgb / (PI * sq(STAR_SPREAD)) * (1.0 - smoothstep(STAR_SPREAD - edge, STAR_SPREAD + edge, away));
}

// Cheap sky for reflections and for looking up out of the water.
// `spread`: width of the bundle of directions one pixel looks into.
vec3 skyDome(vec3 o, vec3 d, float spread, bool disc) {
  vec3 trans;
  vec3 c = air(o, d, 0.0, 400.0, 0.5, trans);
  vec2 k = sphere(o, d, uAir.w);
  vec3 q = normalize(o + d * k.y);
  float tau = cloudTau(q, max(k.y, 2.0) * spread) / max(dot(q, d), 0.2);
  float a = 1.0 - exp(-0.28 * tau); // forward scattering counts as passing through
  float mu = dot(q, uSun.xyz);
  vec3 lit = starLight(uAir.w, mu) * (0.10 + 0.05 * pow(sat(dot(d, uSun.xyz)), 8.0)) + skyLight(mu) * 0.30;
  c = mix(c, lit, a);
  if (disc) c += starDisc(d) * trans * exp(-tau);
  return c;
}

// Mean square slope of a clean sea at a wind, m/s: Cox and Munk (1954).
float seaRoughness(float wind) { return 0.003 + 0.00512 * wind; }

// A noise sample eased between texels, so that slopes made of it show no facets.
vec3 eased(vec3 q) {
  vec3 x = q * 64.0 - 0.5;
  vec3 i = floor(x);
  vec3 f = x - i;
  return textureLod(uNoise, (i + f * f * (3.0 - 2.0 * f) + 0.5) / 64.0, 0.0).rga - 0.5;
}

// The sea at `p` under the streamed wind and wave height `f2` of that place: its normal as far as waves
// can be told apart at `px` metres per pixel, and in w the mean square slope of all finer ones. Together
// they always make up what Cox and Munk measured for the wind. The waves are illustrative and advance
// only with simulated time. Their lengths and directions are fixed in space; height and wind only choose
// how strong each one is, so a change of either cannot make the pattern jump.
vec4 seaSurface(vec3 p, vec3 up, float px, vec4 f2) {
  float height = f2.w;
  float speed = length(f2.xyz);
  // Gusts roughen the sea in streaks some metres wide, which keep the mean of the wind.
  float gust = uLamp.z > 0.5 ? 0.55 + 0.9 * textureLod(uNoise, ASLANT * p / 21.0 + 0.2, max(log2(px * 3.0), 0.0)).g : 1.0;
  float rough = seaRoughness(speed * gust);
  if (uLamp.z < 0.5) return vec4(up, rough);
  vec3 wind = f2.xyz - up * dot(f2.xyz, up);
  float blow = length(wind);
  float longest = clamp(height * 9.0, 0.5, 9.0);
  vec3 g = vec3(0.0);
  float drawn = 0.0;
  int waves = height <= 0.0 ? 0 : uMake.x > 0.5 ? 9 : 5;
  for (int i = 0; i < waves; i++) {
    vec3 k = uWaves[i].xyz - up * dot(uWaves[i].xyz, up);
    float kl = max(length(k), 1e-4);
    float whole = length(uWaves[i].xyz);
    float len = 2.0 * PI / whole;
    float fade = 1.0 - smoothstep(0.03, 0.11, px / len);
    if (fade <= 0.0) continue;
    float level = kl / whole; // a wave that runs into the ground has no crest here
    float amp = 0.15 * height * pow(len / longest, 1.15) * (1.0 - smoothstep(1.0, 1.7, len / longest));
    float along = blow > 0.05 ? dot(k, wind) / (kl * blow) : 0.7;
    float strong = 0.30 + 0.70 * along * along;
    // Uneven crests, in groups.
    vec4 sway = textureLod(uNoise, ASLANT * p / (6.0 * len) + 0.37 * float(i), 0.0);
    float bend = 7.0 * (sway.a - 0.5);
    float s = amp * strong * fade * level * level * (0.5 + sway.r);
    g += k * (s * cos(dot(p, uWaves[i].xyz) + bend - sign(along) * uWaves[i].w));
    drawn += 0.5 * s * s * kl * kl;
  }
  // The long waves carry a small part of all slopes, however high they are.
  float most = 0.12 * rough;
  if (drawn > most) { g *= sqrt(most / drawn); drawn = most; }
  // Chop between the long waves, in four sizes. Each is gone before its repeats could be seen.
  vec4 share = vec4(0.17, 0.16, 0.05, 0.18)
    * (1.0 - smoothstep(vec4(0.006, 0.012, 0.04, 0.004), vec4(0.020, 0.045, 0.16, 0.012), vec4(px)));
  float t = uDrift.w;
  vec3 chop = vec3(0.0);
  if (share.x > 0.0) chop += sqrt(6.0 * share.x) * eased(ASLANT * p / 1.3 - t);
  if (share.y > 0.0) chop += sqrt(6.0 * share.y) * eased(p / 4.7 + 0.5 * t).zxy;
  if (share.z > 0.0) chop += sqrt(6.0 * share.z) * eased(ASLANT * p.yzx / 17.0 + 0.1 * t);
  if (share.w > 0.0 && uMake.x > 0.5) {
    vec3 q = p * ASLANT / 0.43 - 2.0 * t;
    chop += sqrt(6.0 * share.w) * (textureLod(uNoise, q, max(log2(px * 100.0), 0.0)).gar - 0.5);
  } else share.w = 0.0;
  g += chop * sqrt(rough);
  drawn += dot(share, vec4(1.0)) * rough;
  return vec4(normalize(up - (g - up * dot(g, up))), rough - drawn);
}

// Glitter: waves too small to draw still flash one by one where few of them mirror the star. A flicker of
// mean one, eased between points two to four pixels apart that stay on the sea and turn with simulated time.
float glitter(vec3 p, float px) {
  float level = log2(2.0 * px);
  float cell = exp2(floor(level) + 1.0);
  float sum = 0.0;
  for (int i = 0; i < 16; i++) {
    vec3 q = ASLANT * p / (i < 8 ? cell : 0.5 * cell);
    vec3 corner = vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    vec3 f = fract(q);
    f = f * f * (3.0 - 2.0 * f);
    vec3 share = mix(1.0 - f, f, corner);
    vec3 h = fract((floor(q) + corner) * vec3(0.1031, 0.1030, 0.0973));
    h += dot(h, h.yxz + 33.33);
    vec2 r = fract((h.xx + h.yz) * h.zy);
    float turn = 0.5 + 0.5 * sin(2.0 * PI * (r.x + uDrift.w * (1.0 + floor(r.y * 5.0)) * 0.7));
    float flash = pow(turn, 6.0) * 4.433; // mean one
    sum += flash * share.x * share.y * share.z * (i < 8 ? fract(level) : 1.0 - fract(level));
  }
  return sum;
}

// room: distance to the ground behind the layer, so peaks that reach into it do not cut an edge.
vec3 cloudLayer(vec3 base, vec3 o, vec3 d, float t, float room, inout float pass) {
  vec3 q = normalize(o + d * t);
  float graze = abs(dot(q, d));
  float c = max(graze, 0.10);
  float foot = t * uLens.w / c;
  float tau = cloudTau(q, foot);
  if (tau < 0.002) return base;
  float mu = dot(q, uSun.xyz);
  // What the layer reflects is lost to the light from below: the same rule with and without texture.
  float way = 0.5 / max(c, 0.22) + 0.5 / max(mu, 0.22);
  float cover = cloudReflect(tau * way) * smoothstep(0.0, 0.14, graze) * smoothstep(0.0, 2.0, room);
  // Cut-away: coming down through the layer, it opens to show what is below.
  if (uCam.w > uAir.w) cover *= smoothstep(4.0, 34.0, t);
  // Relief: compare with the cloud a little nearer the star.
  float relief = 1.0;
  if (uLamp.z > 0.5) {
    float rise = tau - cloudTau(normalize(q + uSun.xyz * 0.012), foot);
    relief += 0.42 * rise / (1.0 + abs(rise));
  }
  float silver = 0.55 * pow(sat(dot(d, uSun.xyz)), 6.0) * exp(-0.5 * tau);
  float level = 0.5 * (mu + sqrt(mu * mu + 0.012)); // soft end of day
  vec3 lit = starLight(uAir.w, mu) * reliefShadow(d * t) * (level * relief + silver) / PI + skyLight(mu) / PI;
  pass = 1.0 - cover;
  return mix(base, lit, cover);
}

// Share of its glow that open water has left right at the bed. Set by eye.
const vec3 NEAR_BED = vec3(1.35, 0.63, 0.57);

// Light along the ray `d` that meets a surface of radiance `color` at `hit`, or nothing at NONE.
// meets: whether the ray touches the sea; at its very edge the caller asks for both answers. Long, so
// it is called from one place only: drivers copy it into every call.
vec4 look(vec3 color, float hit, vec3 o, vec3 d, bool meets, float dither) {
  // Cut-away: on the way down the water is clearer than it is, so the bed stays in sight.
  float murk = 1.0 - 0.7 * smoothstep(1.0, 4.0, uFocus.w) * (1.0 - smoothstep(8.0, 20.0, uFocus.w));
  bool empty = hit >= NONE;
  float sea = uWorld.x + uWorld.y;
  vec2 s = sphere(o, d, sea);
  if (!meets) s = vec2(NONE, -NONE);
  else if (s.x >= NONE) s = vec2(-dot(o, d));

  if (uCam.w < sea) {
    // Under water: light travels to a surface below, or up to the sea surface.
    vec3 up = o / uCam.w;
    float t = min(hit, s.y);
    vec3 starDir = starInWater(up);
    if (s.y < hit) {
      vec3 p = o + d * s.y;
      vec3 upHere = p / sea;
      vec3 n = seaSurface(p, upHere, s.y * uLens.w / max(dot(d, upHere), 0.12), textureLod(uField2, upHere, 0.0)).xyz;
      float c = max(dot(d, n), 0.02);
      vec3 out_ = refract(d, -n, WATER_N);
      float mirror = dot(out_, out_) < 0.5 ? 1.0 : fresnel(c, 1.0 / WATER_N);
      vec3 above = vec3(0.0);
      if (mirror < 0.999) above = skyDome(p + upHere * 0.02, normalize(out_), 0.02, true);
      // Beyond the critical angle the surface mirrors the water below it.
      vec3 back = reflect(d, -n);
      vec3 below = waterGlow(upHere, sea - 0.05, max(-dot(back, upHere), 0.05), 12.0, dot(back, starDir));
      color = mix(above, below, mirror);
    }
    float slope = -(dot(d, up));
    // Depth gained per metre along a chord of the sphere, over the stretch one can see.
    float bent = slope - min(t, 2.0) / (2.0 * uCam.w);
    // The bed takes up light that open water would scatter on and gives back a warmer one, so the water
    // just above it is darker and less blue.
    float clear = uCam.w - uWorld.x - textureLod(uField4, up, 0.0).w;
    vec3 glow = waterGlow(up, uCam.w, bent, t * murk, dot(d, starDir))
      * mix(vec3(1.0), NEAR_BED, exp(-max(clear, 0.0) / 2.0));
    float mu = dot(up, uSun.xyz);
    if (uLamp.z > 0.5 && uMake.x > 0.5 && mu > 0.05) {
      // The net of light on the bed reaches it in shafts, which show in the water on the way.
      const int LOOKS = 6;
      float way = min(t, 5.0);
      float lit = 0.0, all = 0.0;
      for (int i = 0; i < LOOKS; i++) {
        float s = (float(i) + 0.5) / float(LOOKS) * way;
        vec3 q = o + d * s;
        float w = exp(-0.5 * s);
        lit += w * shaft(q, up, starDir, max(sea - length(q), 0.0));
        all += w;
      }
      float depth = sea - uCam.w;
      float beamed = 0.55 * smoothstep(0.05, 0.4, mu) * exp(-0.10 * depth) * smoothstep(0.0, 0.06, textureLod(uField2, up, 0.0).w);
      glow *= 1.0 + beamed * (lit / all - 1.0);
    }
    color = color * waterTransmittance(t * murk) + glow;
    return vec4(held(color), t);
  }

  float end = hit;
  if (s.x > 0.0 && s.x < hit) {
    // Looking down into the sea.
    vec3 p = o + d * s.x;
    vec3 up = p / sea;
    vec4 f3 = textureLod(uField3, up, 0.0);
    vec4 f2 = textureLod(uField2, up, 0.0);
    float px = s.x * uLens.w / max(-dot(d, up), 0.08);
    vec4 waves = seaSurface(p, up, px, f2);
    vec3 n = waves.xyz;
    // Slopes too small to draw turn towards the eye as often as away: at a low angle the sea mirrors the
    // sky far less than still water would.
    float c = max(-dot(d, n), 0.02);
    float seen = sqrt(c * c + 0.7 * waves.w);
    float deep = empty ? 60.0 : max(sea - length(o + d * hit), 0.0);
    vec3 down = refract(d, n, 1.0 / WATER_N);
    float slope = max(-dot(down, up), 0.3);
    float path = deep / slope;
    float mirror = fresnel(min(seen, 1.0), WATER_N);
    vec3 starDir = starInWater(up);
    float shade = cloudShadow(up, sea) * reliefShadow(d * s.x);
    vec3 water = color * waterTransmittance(path * murk) + waterGlow(up, sea - 0.01, slope, path * murk, dot(down, starDir)) * mix(0.6, 1.0, shade);
    vec3 back = reflect(d, n);
    back = normalize(back + up * (max(0.02 - dot(back, up), 0.0) + 1.2 * sqrt(waves.w) * (1.0 - min(seen, 1.0))));
    vec3 sky = skyDome(p + up * 0.02, back, 0.02 + 1.4 * sqrt(waves.w), false);
    color = mix(water, sky, mirror);
    // Star glint over the waves too small to draw; together with the drawn ones they have the slopes of the
    // streamed wind.
    float mu = dot(up, uSun.xyz);
    if (mu > 0.0) {
      float speed = length(f2.xyz);
      float var = waves.w;
      vec3 hv = normalize(uSun.xyz - d);
      float ch = max(dot(hv, n), 1e-3);
      float tan2 = (1.0 - ch * ch) / (ch * ch);
      float slopes = exp(-tan2 / var) / (PI * var);
      // Waves hide one another from a low star (Smith 1967), so the glint ends before the night begins.
      float low = mu / sqrt(var * max(1.0 - mu * mu, 1e-4));
      slopes *= low < 1.6 ? low * (3.535 + 2.181 * low) / (1.0 + low * (2.276 + 2.577 * low)) : 1.0;
      float f = fresnel(max(dot(hv, -d), 0.0), WATER_N);
      // Where the chance of a flash is small, single flashes are seen; in the middle they run together.
      // They also run together where a pixel holds many waves, and in the light a cloud in front scatters.
      float alone = uLamp.z * exp(-3.0 * slopes * PI * var) * (1.0 - smoothstep(0.03, 0.14, px));
      float over = sphere(o, d, uAir.w).x;
      if (alone > 0.02 && uCam.w > uAir.w && over > 0.0) {
        vec3 q = normalize(o + d * over);
        alone *= mix(1.0, exp(-cloudTau(q, over * uLens.w) / max(abs(dot(q, d)), 0.1)), smoothstep(4.0, 34.0, over));
      }
      if (alone > 0.02 && slopes > 1e-4) slopes *= mix(1.0, glitter(p, s.x * uLens.w), 0.9 * alone);
      color += starLight(sea, mu) * f * slopes / (4.0 * max(seen, 0.1) * pow(ch, 4.0)) * shade;
      // Whitecaps: Monahan's cover for the streamed wind.
      color += (starLight(sea, mu) * mu * shade + skyLight(mu)) / PI * 0.5 * min(3.84e-6 * pow(speed, 3.41), 0.06);
    }
    // Surf on the shore: illustrative in shape, its strength from the streamed wave height.
    if (uLamp.z > 0.5 && deep < 0.6) {
      float froth = textureLod(uNoise, p / 4.1, max(log2(px * 16.0), 0.0)).g;
      float surf = smoothstep(0.6, 0.0, deep + 0.5 * froth) * sat(f2.w * 3.0);
      color = mix(color, vec3(0.75) * (starLight(sea, mu) * max(mu, 0.0) * shade + skyLight(mu)) / PI, 0.7 * surf);
    }
    // Sea ice, from the streamed albedo.
    float ice = f3.y;
    if (ice > 0.004) {
      float rim = uLamp.z > 0.5 ? texture(uNoise, up * sea / 5.3).r * 0.7 + texture(uNoise, up * sea / 1.6).g * 0.3 : 0.5;
      float sheet = uLamp.z > 0.5 ? smoothstep(1.0 - ice - 0.12, 1.0 - ice + 0.12, rim) : ice;
      vec3 lit = starLight(sea, mu) * max(mu, 0.0) * shade + skyLight(mu);
      vec3 floe = vec3(0.78, 0.84, 0.89) * (uLamp.z > 0.5 ? 0.86 + 0.28 * texture(uNoise, up * sea / 2.3).b : 1.0);
      color = mix(color, floe * lit / PI, sheet);
    }
    end = s.x;
  }

  // Clouds split the air into up to three stretches.
  vec2 k = sphere(o, d, uAir.w);
  float dist = min(end, NONE);
  vec3 trans;
  if (uCam.w > uAir.w && k.x > 0.0 && k.x < end) {
    bool throughLimb = k.y < end;
    if (throughLimb) {
      // Behind the limb there may still be a mountain that stands above the clouds.
      vec3 far = air(o, d, k.y, end, dither, trans);
      color = color * trans + far;
      float pass;
      color = cloudLayer(color, o, d, k.y, end - k.y, pass);
      end = k.y;
    }
    vec3 under = air(o, d, k.x, end, dither, trans);
    color = color * trans + under;
    float pass;
    color = cloudLayer(color, o, d, k.x, end - k.x, pass);
    vec3 over = air(o, d, 0.0, k.x, dither, trans);
    color = color * trans + over;
  } else if (uCam.w <= uAir.w && k.y < end) {
    vec3 far = air(o, d, k.y, end, dither, trans);
    if (empty) color = starDisc(d);
    color = color * trans + far;
    float pass;
    color = cloudLayer(color, o, d, k.y, end - k.y, pass);
    vec3 near = air(o, d, 0.0, k.y, dither, trans);
    color = color * trans + near;
  } else {
    vec3 all = air(o, d, 0.0, end, dither, trans);
    if (empty && end >= NONE) color = starDisc(d);
    color = color * trans + all;
  }
  return vec4(held(max(color, vec3(0.0))), min(dist, 1e4));
}

// Share of the pixel whose rays meet the sea: its horizon is a sharp edge too.
float seaShare(float hit, vec3 o, vec3 d) {
  float sea = uWorld.x + uWorld.y;
  if (uCam.w <= sea) return 1.0;
  float mid = -dot(o, d);
  if (mid <= 0.0) return 0.0;
  float over = sea - sqrt(max(dot(o, o) - mid * mid, 0.0));
  float share = sat(0.5 + over / max(mid * uLens.w, 1e-6));
  return mix(over > 0.0 ? 1.0 : 0.0, share, smoothstep(0.0, 4.0, hit - mid));
}

void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  ivec2 last = ivec2(uDepth.zw) - 1;
  vec4 scene = texelFetch(uScene, at, 0); // a: share of the pixel covered by surfaces
  float depth = texelFetch(uSceneDepth, at, 0).r;
  vec2 ndc = vUv * 2.0 - 1.0 - uLens.xy;
  vec3 ray = uFwd.xyz + uRight.xyz * ndc.x * uRight.w + uUp.xyz * ndc.y * uUp.w;
  float stretch = length(ray);
  vec3 d = ray / stretch;
  float dither = interleaved(gl_FragCoord.xy);
  const float SKY = 0.99999;

  // What the pixel shows: one surface, or on an outline two, each with its own way of light.
  vec3 color[2] = vec3[2](vec3(0.0), vec3(0.0));
  vec2 part[2] = vec2[2](vec2(NONE, 1.0), vec2(NONE, 0.0)); // distance, share
  if (scene.a >= 0.01) {
    float hit = depth;
    float close = NONE, away = 0.0;
    ivec2 a = at, b = at;
    for (int i = 0; i < 9; i++) {
      ivec2 q = clamp(at + ivec2(i % 3 - 1, i / 3 - 1), ivec2(0), last);
      float z = texelFetch(uSceneDepth, q, 0).r;
      if (scene.a < 0.99) hit = min(hit, z);
      if (z >= SKY || i % 2 == 0) continue;
      z = decodeDepth(z);
      if (z < close) { close = z; a = q; }
      if (z > away) { away = z; b = q; }
    }
    color[0] = scene.rgb / scene.a;
    part[0].x = hit >= SKY ? NONE : decodeDepth(hit) * stretch;
    if (scene.a < 0.99) {
      part[0].y = scene.a;
      part[1].y = 1.0 - scene.a;
    } else if (away > 1.15 * close) {
      vec4 one = texelFetch(uScene, a, 0), two = texelFetch(uScene, b, 0);
      vec3 apart = one.rgb - two.rgb;
      float share = sat(dot(scene.rgb - two.rgb, apart) / max(dot(apart, apart), 1e-9));
      if (one.a >= 0.99 && two.a >= 0.99 && share > 0.02 && share < 0.98) {
        color[0] = one.rgb;
        color[1] = two.rgb;
        part[0] = vec2(close * stretch, share);
        part[1] = vec2(away * stretch, 1.0 - share);
      }
    }
  }

  vec3 sum = vec3(0.0);
  vec2 heaviest = vec2(0.0);
  for (int i = 0; i < 4; i++) {
    int k = i / 2;
    if (part[k].y <= 0.0) continue;
    float wet = seaShare(part[k].x, uCam.xyz, d);
    float w = part[k].y * (i % 2 == 0 ? wet : 1.0 - wet);
    if (w <= 0.0) continue;
    vec4 seen = look(color[k], part[k].x, uCam.xyz, d, i % 2 == 0, dither);
    sum += seen.rgb * w;
    if (w > heaviest.x) heaviest = vec2(w, seen.a);
  }
  oColor = vec4(sum, heaviest.y);
}
