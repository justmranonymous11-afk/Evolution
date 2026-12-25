/** Page code: a point `x y` of the picture and its direction `d` on land where no organism is near, or null. */
export const LAND = `const w = app.canvas.clientWidth, h = app.canvas.clientHeight
  const near = Math.cos(6 / app.world.radiusM), lived = [...app.census?.cells.keys() ?? []].map((cell) => app.where(cell))
  for (let r = 0; r < 0.4; r += 0.02) for (let a = 0; a < 6.2; a += 0.3) {
    const x = w * 0.5 + r * h * Math.cos(a), y = h * 0.5 + r * h * Math.sin(a), d = app.groundAt(x, y)
    if (!d || app.terrain.ground(d) < app.terrain.seaLevelM + 1) continue
    // Where organisms are near, a click leads down to them instead.
    if (!lived.some((up) => up[0] * d[0] + up[1] * d[1] + up[2] * d[2] >= near)) return { x, y, d }
  }
  return null`
