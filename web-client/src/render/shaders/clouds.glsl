// Cloud layer. The streamed optical depth of a cell fixes how much cloud there is: with
// illustrative texture on, it is gathered into broken clouds of the same mean optical depth.
const float CLOUD_TAU = 4.5;

float cloudTau(vec3 dir, vec3 wind) {
  float mean = textureLod(uField0, dir, 0.0).a;
  if (uLamp.z < 0.5) return mean;
  vec3 p = dir * uAir.w;
  float speed = length(wind);
  vec3 along = speed > 0.1 ? wind / speed : vec3(0.0);
  // Streets run along the streamed wind.
  p -= along * dot(p, along) * 0.45;
  float broad = texture(uNoise, p / 31.0).r;
  float fine = texture(uNoise, p / 9.7 + broad * 0.17).g;
  float fringe = texture(uNoise, p / 3.1 + fine * 0.11).g;
  float n = broad * 0.62 + fine * 0.27 + fringe * 0.11;
  n = smoothstep(0.17, 0.83, n);
  float cover = sat(mean / CLOUD_TAU);
  float edge = 0.16;
  float body = smoothstep(1.0 - cover - edge, 1.0 - cover + edge, n);
  return body * max(CLOUD_TAU, mean) * (0.55 + 0.9 * body * body);
}

// Reflectance of a non-absorbing scattering layer (two-stream, g = 0.85).
float cloudReflect(float tau) {
  float s = 0.15 * tau * 1.9;
  return s / (1.0 + s);
}

float cloudShadow(vec3 dir, float r) {
  float mu = dot(dir, uSun.xyz);
  if (mu < 0.02 || r > uAir.w) return 1.0;
  float b = r * mu;
  float t = -b + sqrt(b * b + uAir.w * uAir.w - r * r);
  vec3 q = normalize(dir * r + uSun.xyz * t);
  vec3 wind = textureLod(uField2, q, 0.0).xyz;
  return 1.0 - 0.92 * cloudReflect(cloudTau(q, wind) / max(mu, 0.25));
}
