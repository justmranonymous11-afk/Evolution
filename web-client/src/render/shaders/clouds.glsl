// Cloud layer. The streamed optical depth of a cell fixes how much cloud there is: with
// illustrative texture on, it is gathered into broken clouds of the same mean optical depth.
float noiseAt(vec3 p, float tile, float foot, int channel) {
  return textureLod(uNoise, p / tile, max(log2(foot * 64.0 / tile), 0.0))[channel];
}

// foot: metres on the cloud layer covered by one pixel.
float cloudTau(vec3 dir, vec3 wind, float foot) {
  float mean = textureLod(uField0, dir, 0.0).a;
  if (uLamp.z < 0.5) return mean;
  vec3 p = dir * uAir.w;
  // Drawn out along the streamed wind, and folded a little. Fades out as the wind drops, where
  // its direction means nothing.
  p -= wind * (dot(p, wind) / (dot(wind, wind) + 9.0)) * 0.35;
  vec3 fold = vec3(noiseAt(p, 47.0, foot, 3), noiseAt(p.yzx + 9.0, 47.0, foot, 3), noiseAt(p.zxy + 23.0, 47.0, foot, 3)) - 0.5;
  p += fold * 15.0;
  float broad = noiseAt(p, 39.0, foot, 0);
  float fine = noiseAt(p + fold.yzx * 4.0, 13.0, foot, 0);
  float wisp = noiseAt(p, 5.3, foot, 1);
  float n = smoothstep(0.16, 0.84, broad * 0.56 + fine * 0.30 + wisp * 0.14);
  // n is close to uniform on 0-1, so the mean of 3 x^2 over the covered share is one.
  float cover = min(0.14 + 0.50 * sqrt(mean), 1.0);
  float x = sat((n - 1.0 + cover) / cover);
  return mean / cover * 3.0 * x * x;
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
  return 1.0 - 0.92 * cloudReflect(1.6 * cloudTau(q, wind, 0.25) / max(mu, 0.25));
}
