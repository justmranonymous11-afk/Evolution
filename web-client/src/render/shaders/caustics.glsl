// Light focused by the waves on what lies below them. The net of light is illustrative; its strength
// follows the streamed wave height, and it moves only with simulated time. Its sizes are those of real
// water: waves focus at about six times their length, so the meshes grow with the depth, and the width
// of the star, waves too small to focus and scattering soften the threads in proportion to it. In less than
// about a metre of water the meshes would be smaller than the least one drawn, so the net fades there.
const float NET_MESH = 0.16;    // width of a mesh over the depth
const float NET_LEAST = 0.15;   // smallest mesh drawn, metres; each next size is twice as wide
const float NET_SIZES = 4.0;
const float NET_CELLS = 10.0;   // cells of the noise per repeat
const float NET_BLUR = 0.014;   // softening over the depth
const float NET_THREAD = 0.30;  // width of a thread against the reach of the noise around a wall
const float NET_BEND = 0.16;    // how far the threads are bent out of straight, repeats
const float NET_MEAN = 0.484;   // mean of `netThread` over the net
const float NET_GAIN = 0.95;

// Brightness across a thread, from the distance to it.
float netThread(float away) { return 1.0 / (1.0 + (away / NET_THREAD) * (away / NET_THREAD)); }

float net(vec3 q, float size, float blur) {
  float tile = NET_CELLS * NET_LEAST * exp2(size);
  float lod = max(log2(blur * 64.0 / tile), 0.0);
  float t = uDrift.w; // wraps at 10: whole steps of the repeat
  q += NET_BEND * tile * (textureLod(uNoise, q / (1.4 * tile), 0.0).rga - 0.5);
  float a = textureLod(uNoise, q / tile + vec3(t, 0.3 * t, 0.0), lod).b;
  float b = textureLod(uNoise, ASLANT * q / (0.8 * tile) + vec3(0.37, -0.6 * t, t), lod).b;
  return 0.5 * (netThread(a) + netThread(b));
}

// Light of the star at `depth` below the waves against its mean, seen with `px` metres per pixel.
float caustics(vec3 p, vec3 up, vec3 star, float depth, float waves, float px) {
  float strength = uLamp.z * smoothstep(0.0, 0.06, waves) * exp(-0.10 * depth) * smoothstep(0.3, 1.2, depth);
  float mesh = max(NET_MESH * depth, NET_LEAST);
  strength *= 1.0 - smoothstep(0.10, 0.5, px / mesh);
  if (strength < 0.01) return 1.0;
  // Where the ray through this point came in at the surface.
  vec3 q = p + star * (depth / max(dot(star, up), 0.3));
  float size = clamp(log2(mesh / NET_LEAST), 0.0, NET_SIZES - 1.001);
  float blur = NET_BLUR * depth + px;
  float web = net(q, floor(size), blur);
  if (uMake.x > 0.5) web = mix(web, net(q, floor(size) + 1.0, blur), smoothstep(0.25, 0.75, fract(size)));
  return max(1.0 + strength * NET_GAIN * (web / NET_MEAN - 1.0), 0.0);
}

// One read of the net, softened, for the shafts of light it throws through the water.
float shaft(vec3 p, vec3 up, vec3 star, float depth) {
  vec3 q = p + star * (depth / max(dot(star, up), 0.3));
  return netThread(textureLod(uNoise, q / 6.0 + vec3(uDrift.w, 0.3 * uDrift.w, 0.0), 0.6).b) / NET_MEAN;
}
