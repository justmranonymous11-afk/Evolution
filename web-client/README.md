# Genesis Observatory

Live browser view of a running world: one zoom from the whole planet to a single organism.
WebGL2, TypeScript, no runtime dependencies, nothing loaded from other sites.

## Run

```
world-server --db <file> --bootstrap <world.gnsz> --checkpoints <folder> --bind 127.0.0.1:8080
npm ci
npm run dev                                          # http://127.0.0.1:5173
GENESIS_SERVER=http://127.0.0.1:8790 npm run dev     # another server
```

`npm run build` writes `dist/`. `npm run preview` serves it on port 4173 with the same proxy; a
world-server with `--static-dir web-client/dist` serves it itself.
Page options: `?world=0`, `pixels=1` (fixed pixel ratio), `texture=0` (streamed fields only), `hud=0`.

Drag to move, wheel or pinch to zoom, right-drag or shift-arrows to orbit, click a place or an
organism to fly there, Escape to let go.

## Check

```
npm run typecheck
npm test
npm run shots -- --url http://127.0.0.1:8080 --out <folder>
```

`shots` needs a served page, a world-server and a globally installed playwright. It takes seven
1600x900 pictures and fails on any console, page, request or shader error, and when the organism it
selected is not in the picture. It prints, but does not fail on, the software rasteriser's note that
reading a picture back stalls it. A close-up takes one to two minutes on a busy machine.

## Layout

| folder | holds |
| --- | --- |
| `src/wire` | strict GNS3 v2 decoder |
| `src/model` | adapter to version-free types, playback timeline, placement on the surface |
| `src/net` | streams, HTTP API, census of populated cells |
| `src/geo` | the simulation's icosphere, interpolated surface, vectors |
| `src/mesh` | body hulls, built in workers |
| `src/camera` | view maths, navigator, scale bar |
| `src/render` | WebGL2 passes and shaders |
| `src/hud`, `src/app` | panels, controls, framing, the page itself |

## What is streamed and what is illustrative

Streamed: elevation, sea level, ice, temperature, biomass, cloud optical depth, wind, current, rain,
sun direction, star temperature, dust, sulfate, haze ratio; every organism's position, body graph,
node radii, webs, tissue fractions, pigment wavelength, chromatophores, gut fill, energy, mineral and
bioluminescence. Bodies move only between streamed states.

Computed from those: the surface between cell centres is interpolated; scattering in air and water
uses fixed coefficients of clear air and clear sea water.

Illustrative, there to give scale and depth, and not simulated:

- grain, ripples and small relief of the ground, the broken shape of clouds inside a cell, waves,
  light caustics (the "Fine texture" button or `texture=0` turns these off)
- suspended particles near the camera
- the look of each tissue: hue, cell pattern, wetness. The stream gives only the fractions
- the depth of the air, drawn thick enough to see on a planet of 80 m radius
- exposure, underwater white balance, focus blur and the optional observer lamp

Clouds open up while the camera descends through them, so the ground below stays visible.
