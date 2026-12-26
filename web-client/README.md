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
Page options: `?world=0`, `opening=1` (the first minute again) or `opening=0` (never), `pixels=1`
(fixed pixel ratio), `texture=0` (streamed fields only), `hud=0` (the picture and its scale bar).

## The first minute

A browser that has not been here before sees the edge of night, a sentence every six seconds, and one
button. The button starts a single move of 14 seconds to a living body: even in the logarithm of the
distance, horizon in view, through the surface of the sea, with nothing on the page but the scale
bar. Any key, click or turn of the wheel ends the move at its end point. Beside the body the page says
which one it is, then hands over: first the three acts, then everything else. With reduced motion the
move is five stills of 1.6 seconds. When the body dies while a person is with it, the page says so and
offers "Go to another body": the next body by the same rule.

Every sentence has a source (`src/app/words.ts`, `src/app/opening.ts`), stands alone on the screen and
names what it speaks of: the button and a sentence can be read in any order. Other bodies may lie beside
the one that is meant, so that one has a ring: here, beside its card and in a watch. When the source has not
answered at the time of the sentence, the sentence is left out, and nothing takes its place. A server
without `/api/status`, `/api/looks` or `/api/line` therefore gives a shorter minute, not a wrong one.
Browsers driven by a program skip it unless `opening=1` is given; so does a prepared world.

Which body: the liveliest patch of sunlit, shallow bed, and there the body with the most parts, among equals the
last one born (`src/app/why.ts`). "Why this body?" says so on the page, and how many parts a typical body has.
A body that dies on the way is replaced by the next one of the same rule and the move bends there.

## The page

Drag to move, wheel or pinch to zoom towards the place under the hand, right-drag or shift-arrows to
orbit, click a place or an organism to fly there, Escape to let go. The first view is turned to the day
side with the most coast and life, a glint on the sea and the fewest peaks before the eye, so north need
not be up. Among bodies everything but the scale bar, the link line and
the narration fades six seconds after the last touch of the mouse; it does not while the keyboard is in
use. `?` lists the keys (single letters can be switched off there) and holds the two switches of the
picture, "Fine texture" and "Lamp". `d` describes the picture in words, also to a screen reader.

The link line describes the picture, not the socket: "Live, 13 ticks/s" while the picture is close
to the world, "Picture is 138 ticks old" when it is not. The speed is the server's own (`/api/health`).

The card follows its body. When the body dies or rests, the card stays, says so with the cause and the
tick, and the picture stays where the body was last seen.

"Watch this place at natural speed" plays back the frames this page has received of the place in
view, 32 ticks a second, one tick being 1/32 of a second of the world. It is offered only when the world runs at another
speed and enough was received, and the picture is marked as a recording while it plays. Nothing is
invented between two frames beyond the straight line between them.

A prepared world has an amber frame and a sentence that says what a person did to it.

What a person puts into the log (a watch, a kept body, a note) is stored once. When the answer is lost,
the page says that it may or may not be stored; "Retry" sends the same request with the same id again,
and the server gives its first answer. Until then the words cannot be changed. A server that has no log
or no family record leaves the rest of the page as it is: what needs them says that they do not answer.

Sheets come from the table `src/sheets/index.ts`. A sheet that is not in the table has no button, no key
and no line in the help.

## Check

```
npm run typecheck
npm test
npm run shots -- --url http://127.0.0.1:8080 --out <folder>
npm run interact -- --url http://127.0.0.1:8080 --out <folder>
npm run visit -- --url http://127.0.0.1:8080 --out <folder> [--examples]
```

`shots` needs a served page, a world-server and a globally installed playwright. It takes eight
1600x900 pictures (two of the planet, land, a sea bed, three bodies, a fourth body with its card) and fails
on any console, page, request or shader error, and when the organism it selected is not in the picture. It prints, but does not fail on, the software rasteriser's note that
reading a picture back stalls it. A close-up takes one to two minutes on a busy machine.

`interact` needs the same. It holds the clock of the page and goes through the first minute: every
sentence at its time, none without its source, one move of 14 seconds, the scale bar in every frame, a
key that ends the move, five stills with reduced motion, and a world in which nobody is awake. Then it
works the page with a real mouse and with touch (drag, wheel and pinch from the planet to the sea bed with
the hand held still, click on an organism, on a place and on land, the switches) and with the keyboard
alone (every control has a name, a ring and 24 px, focus goes into a sheet and comes back), and looks for
blocks that cover each other at 1280x720, 1920x1080, 3840x2160 and with text at 200 %.
Two parts are about the server: `old` answers 404 at every address of the observatory, and `lost` lets
the server store what a person writes and drops the first answer to each. It leaves a specimen, a note and
a watch in the log of that server.
`--parts opening,keys` runs some of it, `--plain` spares a slow machine the fine texture, `--out` leaves
pictures. Some parts answer addresses from `test/fixtures`; they test the page and show no world.

`visit` makes one whole visit with mouse and keyboard, as a person who has never been here: the first minute,
the way down, the card, the line, a watch, keeping, the question, the log, how a number was measured, and
coming back a day later. It holds the clock of the page during the first minute; the speed of the world is
then the one the server gives. It prints every sentence it reads and leaves numbered pictures and
`list.txt`. Nothing is intercepted, so with a server that lacks an address it shows what the page does then. With `--examples` such addresses
are answered from `test/`; the pictures then carry a stamp, and `list.txt` names the addresses under each.

## Layout

| folder | holds |
| --- | --- |
| `src/wire` | strict GNS3 v2 decoder |
| `src/model` | adapter to version-free types, playback timeline, placement on the surface |
| `src/net` | streams, HTTP API, census of populated cells |
| `src/geo` | the simulation's icosphere, interpolated surface, vectors |
| `src/mesh` | body hulls, built in workers |
| `src/camera` | view maths, navigator, the way down, scale bar |
| `src/render` | WebGL2 passes and shaders |
| `src/hud`, `src/app` | card, lists, sheets' frame, controls, framing, the first minute, the page itself |
| `src/sheets`, `src/draw` | the sheets and their drawings |

## What is streamed and what is illustrative

Streamed: elevation, sea level, ice, temperature, biomass, cloud optical depth, wind, current, rain,
sun direction, star temperature, dust, sulfate, haze ratio; every organism's position, body graph,
node radii, webs, tissue fractions, pigment wavelength, chromatophores, gut fill, energy, mineral and
bioluminescence. Bodies move only between streamed states.

Computed from those:

- The surface between cell centres is interpolated. It passes through every streamed elevation and is
  held to the range of the cells around it: 99% of the ground lies within 0.22 m of that range, and
  at worst, beside the steepest relief, 1.2 m outside it.
- The simulation gives a cell one level bed; the drawn bed slopes between cells. A body keeps its
  streamed height above the bed, so its height above the planet's centre can differ from the
  streamed one. Of 8,192 bodies on the reference world 5% stood more than 10 cm off, 1% more than
  50 cm and the furthest 1.6 m, all near the edge of a cell beside steep relief. A body near the bed
  is turned as a whole with the slope under it. Shapes are never changed.
- A body that grows is drawn with its shape from before, moved by its streamed nodes of now, until its new
  shape is built by a worker. Its new nodes are missing from the picture for that time.
- The tint of living carbon has the mean pigment of the organisms counted in each cell, weighted by
  their size. Before the first count there is no tint, and carbon in a cell without counted
  organisms is left untinted.
- Light scattered in air, cloud and water uses fixed coefficients: clear air, coastal sea water in
  which one sees about 8 m far, and Lacis and Hansen's reflectance for the streamed cloud optical
  depth. The horizon under water, the fog before it and the light on the bed come from the same
  absorption and scattering. One thing is set by eye: water close to the bed glows up to 37% less in
  green, 43% less in blue and 35% more in red, of which it has very little, for the light a bed takes up
  and the warmer light it gives back.
- The star sets softly over the width of the terminator, and high ground keeps some light of the sky
  after sunset. Both widths are set by eye.
- Ground above the sea stands above most of the air. Its shade gets less light from the sky, and light from
  below, which the lit sea and the streamed clouds send up.
- Shadows of the relief on ground, sea and cloud are cast by the drawn ground. Shadows of bodies are wider
  at the edge the further off the body is, by the width of the star's disc, 0.53 degrees; under water by
  more, for the waves and the scattering, which is set by eye. The star in the sky is as wide as that, and its
  disc always burns out.
- The roughness of the sea is that of Cox and Munk (1954) for the streamed wind of the place, a mean square
  slope of 0.003 + 0.00512 times the wind in m/s. It sets the glare of
  the star, how much sky the sea mirrors at a low angle, and how strong the drawn waves are: what is drawn
  as waves is taken out of the glare, so the two together keep the measured slopes.
- Lava has the colour of a black body at its streamed temperature, cooler towards the edges of a seam, and
  lights the crust beside it. How bright it is against daylight is set by eye. No snow is drawn on a seam or
  right beside it, though the stream may give snow and lava for the same cell.
- A light meter reads every picture close up, and the exposure follows it. The first picture of a place is
  read before it is shown, and so is each one in which more of its bodies appear within the first 3 s. Noon, dusk and night therefore look about equally bright; the description of the
  picture (key D) says how much longer or shorter it is exposed than land at noon would need, and
  whether the lamp is on.
- The colour of the land: pale sand where the streamed rain is low, dark soil where it is high; iron red
  where it is warm, grey brown where it is cold; darker on older crust; bright sediment on low land and
  bare rock on high land, steep faces and uplifted crust. The colours themselves are ours: the stream
  gives no rock or soil type beyond continental or oceanic.
- Bare rock follows the slope of the drawn ground, on land and on ocean crust alike, and steep faces hold
  up to 35% less snow. Ocean crust that stands out of the sea has the colours of basalt and its
  scree, not of sediment.
- Whitecaps cover the share of the sea that Monahan's formula gives for the streamed wind.

Streamed but not drawn: **anchored flora**. The stream gives an anchor, sway and local flow for each,
but no size or shape, so there is nothing true to draw. Their
carbon is part of the streamed biomass of their cell. A few channels no view uses yet (plates,
rivers, ash, humidity, props) are decoded and left aside.

Illustrative, there to give scale and depth, and not simulated:

- the ground close by: small relief, ripple marks 11.5 cm apart where sediment lies, their crests across the
  streamed wind to within 15 degrees, grains of sand
  0.85 mm wide with a coarse one here and there, and crystals of that size in bare rock
- the waves of the sea, their gusts and the single flashes of glitter. Their mean slopes and the mean
  brightness of the glitter are those of the streamed wind
- the net of light on the bed and the shafts it throws through the water. A mesh is 0.16 of the depth wide,
  so 1 m at 6 m. Its contrast falls with the depth, and it fades out in less than 1.2 m of water and on faces
  the light only grazes. It is strong where the streamed waves are higher
  than 6 cm, moves only with simulated time, and adds no light: it only moves it about
- the land between two cell centres: the course of the coast, hills, and valleys cut by rivers, in shape
  and colour alike. It stands in full from 28 m on, sinks back as one comes nearer, and is gone at 10 m;
  bodies near a coast are moved up or down with the ground under them.
  It is grown once from what is streamed: rain falls as streamed, runs down the streamed elevation to the
  sea, and the rivers it forms cut in by the stream power law, the coast frayed by noise beforehand. What this adds is balanced, so every cell keeps its streamed mean elevation: within
  0.12 m on the reference world. Within a cell the ground moves by more: the root mean square is 0.5 m in
  a typical land cell, 1.4 m or more in one of twenty and 2.6 m in the most mountainous, and single points
  lie up to 6.4 m lower and 4.7 m higher than the streamed ground there. By that 1.3% of the land is drawn
  as sea, and sea of 2.5% of the land's area is drawn as land. The streamed river channel is zero everywhere
  on that world and is not used. The land is smooth until this is worked out, once after loading: 3 to 6 s
  of processor time on the development machine
- gentle slopes shaded up to 2.6 times steeper than they are from orbit, as on a relief map
- the shape of clouds. The stream gives one optical depth per cell; the wisps, their frayed edges and
  their stretching along the streamed wind are ours. The depth is interpolated between cells, so
  neighbours with thick cloud join into one system, and every cell is balanced to keep its streamed
  mean: on the reference world 87% of the cells are within 10%, 98% between -26% and +22%, the worst
  at half and at one and a half times the streamed value, and the planet as a whole is 0.6% too high
- the ragged edge of the snow, of the sea ice and of bare rock inside a cell. Where snow lies is
  streamed as covered or not, cell by cell
- the dark band along every shore, for ground the sea has wetted: up to 38% darker within 0.35 m of
  the sea level. The stream has no tide
- the seams of glowing lava inside a cell. Where lava is, its flux and its temperature are streamed
- surf on the shore: its strength follows the streamed wave height, its shape is ours
- suspended particles near the camera. One out of focus is drawn as a dim soft disc
- the look of each tissue: hue, cell pattern, wetness, glitter of mineral. The stream gives only the
  fractions and the amount of mineral
- how energy shows: a body with full stores is dense in pigment, with amber drops under the skin close up; one with
  empty stores is pale and lets light through. The energy itself is streamed
- the depth of the air, drawn thick enough to see on a planet of 80 m radius
- exposure, underwater white balance, focus blur and the optional observer lamp. In the air the exposure
  lets the brightest tenth of the picture burn out, so that the star's path on the sea does not leave
  everything else dark; under water the brightest hundredth
- the contrast of the picture: more of it from orbit, and between 8 m and 90 m the shade is printed
  up to 1.8 stops lighter, as film for landscapes does. Highlights roll off slowly

Most bodies have the same colour because the world is that uniform: at tick 40,000 of the reference world
7,404 of the 8,192 bodies stream a pigment that absorbs at 660 nm, red, which leaves blue green. Of the rest
571 absorb between 670 and 699 nm, 180 between 626 and 647 nm, and six at 780 nm look nearly white. None glows. Age,
infection and damage are not in the stream of bodies, so no body shows them.

The "Fine texture" switch or `texture=0` turns off the first eleven; what is left of the ground, sea and
clouds is then only streamed values, smoothed between cells.

What a picture costs, in texture reads per pixel, mean over a picture of 800 by 450: first
the ground and the bodies, then air, sea and water. The passes and the draw calls are the same in both.

| view | full picture | cheaper picture |
| --- | --- | --- |
| planet, 340 m | 21 + 7 | 21 + 7 |
| coast, 45 m | 26 + 25 | 24 + 24 |
| sea, 11 m | 37 + 33 | 32 + 28 |
| under water, 6 m | 32 + 19 | 25 + 12 |
| a body, 0.2 m | 64 + 19 | 49 + 12 |

On top of that the grains of the bed take arithmetic close by, 8 turns of a small loop per pixel or 16, and no
reads. The page draws fewer pixels while it moves on a slow machine; below half of the screen's own it also
takes the cheaper picture: half as many samples of the net of light, 9 instead of 16 per shadow, no shafts,
ripples or finest waves. `pixels=0.45` asks for it.

Two cut-aways help the eye on the way down and have no effect on other views: clouds open while the
camera descends through them, and between 1 m and 20 m from the bed the water is drawn up to 70%
clearer than it is, or the flight would pass through plain blue.
