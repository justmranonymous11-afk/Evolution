// Everything between the eye and the surfaces: air, clouds, the sea surface and sea water.
#include <frame>
#include <noise>
#include <fields>
#include <light>
#include <clouds>
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uSceneDepth;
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

// The sky beyond the star is not simulated, so space stays black.
vec3 starDisc(vec3 d) {
  float c = dot(d, uSun.xyz);
  return STAR_E * uSun.w * uStar.rgb * 260.0 * smoothstep(0.99994, 0.99997, c);
}

// Cheap sky for reflections and for looking up out of the water.
vec3 skyDome(vec3 o, vec3 d, float dither, bool disc) {
  vec3 trans;
  vec3 c = air(o, d, 0.0, 400.0, dither, trans);
  vec2 k = sphere(o, d, uAir.w);
  vec3 q = normalize(o + d * k.y);
  vec3 wind = textureLod(uField2, q, 0.0).xyz;
  float tau = cloudTau(q, wind, max(k.y, 2.0) * 0.02) / max(dot(q, d), 0.2);
  float a = 1.0 - exp(-0.55 * tau);
  float mu = dot(q, uSun.xyz);
  vec3 lit = starLight(uAir.w, mu) * (0.10 + 0.05 * pow(sat(dot(d, uSun.xyz)), 8.0)) + skyLight(mu) * 0.30;
  c = mix(c, lit, a * 0.75);
  if (disc) c += starDisc(d) * trans * exp(-tau);
  return c;
}

// Sea surface slope from the streamed wave height and wind. Shape is illustrative and advances
// only with simulated time.
vec3 seaNormal(vec3 p, vec3 up, float px) {
  float height = uSea.w;
  if (height <= 0.0 || uLamp.z < 0.5) return up;
  vec3 wind = uSea.xyz - up * dot(uSea.xyz, up);
  float w = length(wind);
  vec3 a = w > 0.05 ? wind / w : normalize(cross(up, vec3(0.31, 0.77, 0.55)));
  vec3 b = cross(up, a);
  vec2 g = vec2(0.0);
  float amp = 0.5 * height * 0.42;
  float len = clamp(height * 14.0, 0.5, 9.0);
  float turn = 0.0;
  for (int i = 0; i < 9; i++) {
    float k = 2.0 * PI / len;
    float fade = 1.0 - smoothstep(0.12, 0.45, px / len);
    vec2 dir = vec2(cos(turn), sin(turn));
    float phase = dot(vec2(dot(p, a), dot(p, b)), dir) * k - sqrt(9.81 * k) * uDrift.w + float(i) * 1.7;
    g += dir * amp * k * cos(phase) * fade;
    len *= 0.66;
    amp *= 0.62;
    turn = -turn + (i % 2 == 0 ? 0.55 + 0.12 * float(i) : 0.0);
  }
  return normalize(up - a * g.x - b * g.y);
}

// room: distance to the ground behind the layer, so peaks that reach into it do not cut an edge.
vec3 cloudLayer(vec3 base, vec3 o, vec3 d, float t, float room, inout float pass) {
  vec3 q = normalize(o + d * t);
  vec3 wind = textureLod(uField2, q, 0.0).xyz;
  float graze = abs(dot(q, d));
  float c = max(graze, 0.10);
  float foot = t * uLens.w / c;
  float tau = cloudTau(q, wind, foot);
  if (tau < 0.002) return base;
  c = max(c, 0.22);
  float slant = tau / c;
  float cover = (1.0 - exp(-0.75 * slant)) * smoothstep(0.0, 0.14, graze) * smoothstep(0.0, 2.0, room);
  // Cut-away: coming down through the layer, it opens to show what is below.
  if (uCam.w > uAir.w) cover *= smoothstep(4.0, 34.0, t);
  float mu = dot(q, uSun.xyz);
  // Relief: compare with the cloud a little nearer the star.
  float toward = cloudTau(normalize(q + uSun.xyz * 0.012), wind, foot);
  float rise = tau - toward;
  float relief = uLamp.z > 0.5 ? 1.0 + 0.34 * rise / (0.7 + abs(rise)) : 1.0;
  float bright = 0.52 + 0.42 * cloudReflect(tau * 2.0);
  float silver = 0.55 * pow(sat(dot(d, uSun.xyz)), 6.0) * exp(-0.5 * tau);
  vec3 lit = starLight(uAir.w, mu) * (smoothstep(-0.10, 0.45, mu) * bright * relief + silver) / PI + skyLight(mu) * 0.42;
  pass = 1.0 - cover;
  return mix(base, lit, cover);
}

void main() {
  vec4 scene = texelFetch(uScene, ivec2(gl_FragCoord.xy), 0);
  float depth = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  vec2 ndc = vUv * 2.0 - 1.0 - uLens.xy;
  vec3 ray = uFwd.xyz + uRight.xyz * ndc.x * uRight.w + uUp.xyz * ndc.y * uUp.w;
  float stretch = length(ray);
  vec3 d = ray / stretch;
  vec3 o = uCam.xyz;
  bool empty = depth >= 0.99999;
  float hit = empty ? NONE : decodeDepth(depth) * stretch;
  float dither = interleaved(gl_FragCoord.xy);
  float sea = uWorld.x + uWorld.y;
  vec2 s = sphere(o, d, sea);
  vec3 color = empty ? vec3(0.0) : scene.rgb;

  if (uCam.w < sea) {
    // Under water: light travels to a surface below, or up to the sea surface.
    vec3 up = o / uCam.w;
    float t = min(hit, s.y);
    vec3 starDir = starInWater(up);
    if (s.y < hit) {
      vec3 p = o + d * s.y;
      vec3 upHere = p / sea;
      vec3 n = seaNormal(p, upHere, s.y * uLens.w / max(dot(d, upHere), 0.12));
      float c = max(dot(d, n), 0.02);
      vec3 out_ = refract(d, -n, WATER_N);
      float mirror = dot(out_, out_) < 0.5 ? 1.0 : fresnel(c, 1.0 / WATER_N);
      vec3 above = vec3(0.0);
      if (mirror < 0.999) above = skyDome(p + upHere * 0.02, normalize(out_), 0.5, true);
      // Beyond the critical angle the surface mirrors the water below it.
      vec3 back = reflect(d, -n);
      vec3 below = waterGlow(upHere, sea - 0.05, max(-dot(back, upHere), 0.05), 12.0, dot(back, starDir));
      color = mix(above, below, mirror);
    }
    float slope = -(dot(d, up));
    float bent = slope - t / (2.0 * uCam.w); // depth gained per metre along a chord of the sphere
    color = color * waterTransmittance(t) + waterGlow(up, uCam.w, bent, t, dot(d, starDir));
    oColor = vec4(min(color, vec3(400.0)), t);
    return;
  }

  float end = hit;
  if (s.x > 0.0 && s.x < hit) {
    // Looking down into the sea.
    vec3 p = o + d * s.x;
    vec3 up = p / sea;
    vec4 f3 = textureLod(uField3, up, 0.0);
    vec4 f2 = textureLod(uField2, up, 0.0);
    float px = s.x * uLens.w / max(-dot(d, up), 0.08);
    vec3 n = seaNormal(p, up, px);
    float c = max(-dot(d, n), 0.02);
    float deep = empty ? 60.0 : max(sea - length(o + d * hit), 0.0);
    vec3 down = refract(d, n, 1.0 / WATER_N);
    float slope = max(-dot(down, up), 0.3);
    float path = deep / slope;
    float mirror = fresnel(c, WATER_N);
    vec3 starDir = starInWater(up);
    float shade = cloudShadow(up, sea);
    vec3 water = color * waterTransmittance(path) + waterGlow(up, sea - 0.01, slope, path, dot(down, starDir)) * mix(0.6, 1.0, shade);
    vec3 back = reflect(d, n);
    back = normalize(back + up * max(0.02 - dot(back, up), 0.0));
    vec3 sky = skyDome(p + up * 0.02, back, 0.5, false);
    color = mix(water, sky, mirror);
    // Star glint over the unresolved waves; their slope variance follows the streamed wind.
    float mu = dot(up, uSun.xyz);
    if (mu > 0.0) {
      float speed = length(f2.xyz);
      float var = 0.003 + 0.00512 * speed;
      vec3 hv = normalize(uSun.xyz - d);
      float ch = max(dot(hv, n), 1e-3);
      float tan2 = (1.0 - ch * ch) / (ch * ch);
      float slopes = exp(-tan2 / var) / (PI * var);
      float f = fresnel(max(dot(hv, -d), 0.0), WATER_N);
      color += starLight(sea, mu) * f * slopes / (4.0 * max(c, 0.1) * pow(ch, 4.0)) * shade;
      // Whitecaps: Monahan's cover for the streamed wind.
      color += starLight(sea, mu) * mu / PI * 0.5 * min(3.84e-6 * pow(speed, 3.41), 0.06) * shade;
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
      vec3 far = air(o, d, k.y, NONE, dither, trans);
      color = far;
      float pass;
      color = cloudLayer(color, o, d, k.y, NONE, pass);
      end = k.y;
    }
    vec3 under = air(o, d, k.x, end, dither, trans);
    color = color * trans + under;
    float pass;
    color = cloudLayer(color, o, d, k.x, end - k.x, pass);
    vec3 over = air(o, d, 0.0, k.x, dither, trans);
    color = color * trans + over;
  } else if (uCam.w <= uAir.w && k.y < end) {
    vec3 far = air(o, d, k.y, NONE, dither, trans);
    color = far + starDisc(d) * trans;
    float pass;
    color = cloudLayer(color, o, d, k.y, NONE, pass);
    vec3 near = air(o, d, 0.0, k.y, dither, trans);
    color = color * trans + near;
  } else {
    vec3 all = air(o, d, 0.0, end, dither, trans);
    if (empty && end >= NONE) color = starDisc(d);
    color = color * trans + all;
  }
  oColor = vec4(min(max(color, vec3(0.0)), vec3(400.0)), min(dist, 1e4));
}
