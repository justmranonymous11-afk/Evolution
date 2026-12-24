// Cloud layer. The streamed optical depth of a cell fixes how much cloud it has. With illustrative
// texture on, that amount is gathered into broken clouds finer than a cell, drawn out along the
// streamed wind. `clouds.ts` holds the same pattern and finds, per cell, the level and gain that
// keep the mean of the cell at the streamed value.
float noiseAt(vec3 p, float tile, float foot, int channel) {
  return textureLod(uNoise, p / tile, max(log2(foot * 64.0 / tile), 0.0))[channel];
}

// foot: metres on the cloud layer covered by one pixel.
float cloudTau(vec3 dir, vec3 wind, float foot) {
  float mean = textureLod(uField0, dir, 0.0).a;
  if (uLamp.z < 0.5) return mean;
  vec3 shape = textureLod(uField6, dir, 0.0).xyz; // centre and spread of the lumps, gain
  vec3 p = dir * uAir.w;
  vec3 draw = wind * 1.4 / (2.0 + length(wind));
  float puff = (noiseAt(p - draw, 17.0, foot, 2) + noiseAt(p + draw, 17.0, foot, 2)) * 0.5;
  float patches = noiseAt(p, 13.0, foot, 0);
  float wisp = (noiseAt(p + 0.35 * draw, 3.1, foot, 1) + noiseAt(p - 0.35 * draw, 3.1, foot, 1)) * 0.5;
  float lumps = 0.35 * puff + 0.42 * patches + 0.23 * wisp;
  float rank = 1.0 / (1.0 + exp(-1.7 * (lumps - shape.x) / max(shape.y, 0.02)));
  float cover = min(0.16 + 0.34 * mean, 1.0);
  float x = max((rank - 1.0 + cover) / cover, 0.0);
  return shape.z * mean * (0.35 + 0.65 * 3.0 * x * x / cover); // a thin even veil, and the clouds
}

// Reflectance of a non-absorbing cloud, Lacis and Hansen (1974), for optical depth along the path.
float cloudReflect(float tau) {
  return 0.13 * tau / (1.0 + 0.13 * tau);
}

float cloudShadow(vec3 dir, float r) {
  float mu = dot(dir, uSun.xyz);
  if (mu < 0.02 || r > uAir.w) return 1.0;
  float b = r * mu;
  float t = -b + sqrt(b * b + uAir.w * uAir.w - r * r);
  vec3 q = normalize(dir * r + uSun.xyz * t);
  vec3 wind = textureLod(uField2, q, 0.0).xyz;
  return 1.0 - cloudReflect(cloudTau(q, wind, 0.25) / max(mu, 0.25));
}
