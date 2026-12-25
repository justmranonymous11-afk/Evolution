// Asks a running world-server for everything the family record answers and checks each answer with
// the run-time checks of the browser client. Use: node --experimental-strip-types answers.mjs URL
import { ANSWERS, parse, pathOf, readRefusal } from '../../web-client/src/net/contract.ts'

const base = process.argv[2]
const world = Number(process.argv[3] ?? 0)
const checked = {}
const faults = []

async function ask(address, words, query = {}) {
  const path = pathOf(address, words, query)
  const response = await fetch(new URL(path, `${base}/`))
  const text = await response.text()
  if (!response.ok) {
    const refusal = readRefusal(text)
    if (refusal === null) faults.push(`${path}: ${response.status} ${text.slice(0, 200)}`)
    const key = `${address} refused: ${refusal?.text_key}`
    checked[key] = (checked[key] ?? 0) + 1
    return null
  }
  const parsed = parse(address, JSON.parse(text))
  if (!parsed.ok) {
    faults.push(`${path}: ${JSON.stringify(parsed)}`)
    return null
  }
  checked[address] = (checked[address] ?? 0) + 1
  return parsed.value
}

const wanted = ['GET /api/line/{world}/{id}', 'GET /api/fate/{world}/{id}', 'GET /api/portrait/{world}/{tick}/{id}']
for (const address of wanted) if (!(address in ANSWERS)) throw new Error(`${address} is not in the contract`)

await ask('GET /api/health')
const awake = (await ask('GET /api/organisms/{world}', { world }, { limit: 64 })).organisms.map((o) => o.id)
const newest = (await ask('GET /api/phylogeny/{world}', { world }, { limit: 4096 })).rows.map((r) => r.id)
const some = (list, n) => list.filter((_, i) => i % Math.max(1, Math.floor(list.length / n)) === 0)
const states = new Set()
for (const id of new Set([1, 2, 16, ...some(awake, 20), ...some(newest, 60)])) {
  const fate = await ask('GET /api/fate/{world}/{id}', { world, id })
  states.add(fate?.state)
  await ask('GET /api/organism/{world}/{id}', { world, id })
  for (const follow of ['first', 'second']) {
    for (let from_step = 0; from_step !== null;) {
      const page = await ask('GET /api/line/{world}/{id}', { world, id }, { follow, from_step, limit: 5 })
      for (const step of page?.steps ?? []) {
        for (const copy of step.copies) {
          await ask('GET /api/portrait/{world}/{tick}/{id}', { world, tick: copy.tick, id: step.id })
        }
      }
      from_step = page?.next_step ?? null
    }
  }
}
await ask('GET /api/fate/{world}/{id}', { world, id: 999999999 })
await ask('GET /api/portrait/{world}/{tick}/{id}', { world, tick: 1, id: 1 })
await ask('GET /api/line/{world}/{id}', { world: 998, id: 1 })
await ask('GET /api/line/{world}/{id}', { world, id: 1 }, { world_key: '0123456789abcdef' })
await ask('GET /api/organism/{world}/{id}', { world, id: 999999999 })

console.log(JSON.stringify({ checked, states: [...states] }, null, 1))
for (const f of faults) console.error(f)
process.exitCode = faults.length > 0 || wanted.some((address) => !checked[address]) ? 1 : 0
