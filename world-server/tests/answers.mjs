// Asks a running world-server for everything the observatory reads and checks each answer with the
// run-time checks of the browser client.
// Use: node --experimental-strip-types answers.mjs URL [WORLD [write OWNER_KEY]]
// `write` also adds to the people log, so give it only to a server made for a test.
import { ANSWERS, FIGURE_KEYS, parse, pathOf, readRefusal, STORED_ONCE } from '../../web-client/src/net/contract.ts'

const base = process.argv[2]
const world = Number(process.argv[3] ?? 0)
const checked = {}
const faults = []
const strange = new Set()
/** What older answers have for others than the page, as the contract says. */
const NOT_FOR_THE_PAGE = {
  'GET /api/health': ['macro_wire_version'],
  // The numbers pass 2^53, so a browser reads them wrongly.
  'GET /api/organism/{world}/{id}': ['surface_tags', 'self_tag', 'patho'],
}

const isFields = (v) => typeof v === 'object' && v !== null && !Array.isArray(v)
/** Keys that were sent and that the client leaves out, because the contract does not name them. */
const unnamed = (sent, read, at = '') => Array.isArray(sent)
  ? sent.flatMap((v, i) => unnamed(v, read?.[i], `${at}[]`))
  : isFields(sent) && isFields(read)
    ? Object.keys(sent).flatMap((k) => k in read ? unnamed(sent[k], read[k], `${at}.${k}`) : [`${at}.${k}`])
    : []

/** The answer as the browser client reads it. Every key the server sends has to be in the contract. */
async function ask(address, words, query = {}, { headers = {}, body, status, came } = {}) {
  const path = pathOf(address, words, query)
  const method = address.split(' ')[0]
  const sent = body === undefined ? { method, headers }
    : { method, headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(body) }
  const response = await fetch(new URL(path, `${base}/`), sent)
  came?.push(response.status)
  if (status != null && response.status !== status) faults.push(`${path}: status ${response.status}, not ${status}`)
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
  for (const key of new Set(unnamed(JSON.parse(text), parsed.value))) {
    if (!NOT_FOR_THE_PAGE[address]?.includes(key.split('.')[1])) strange.add(`${address}: the contract does not name ${key}`)
  }
  checked[address] = (checked[address] ?? 0) + 1
  return parsed.value
}

const wanted = [
  'GET /api/line/{world}/{id}', 'GET /api/fate/{world}/{id}', 'GET /api/portrait/{world}/{tick}/{id}',
  'GET /api/status/{world}', 'GET /api/about', 'GET /api/series/{world}', 'GET /api/since/{world}',
  'GET /api/shares/{world}', 'GET /api/prepared', 'GET /api/question/{world}', 'GET /api/looks/{world}',
  'GET /api/looks/{world}/{cell}', 'GET /api/watches/{world}', 'GET /api/log', 'GET /api/log/check', 'GET /api/specimens',
]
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

const status = await ask('GET /api/status/{world}', { world })
const { world_key, record_from_tick } = status
if ((await ask('GET /api/prepared')).open_world !== null) await ask('GET /api/status/{world}', { world: 999 })
await ask('GET /api/status/{world}', { world: 998 })
const about = await ask('GET /api/about')
for (const key of FIGURE_KEYS) if (!about.figures.some((f) => f.key === key)) faults.push(`no figure ${key}`)
for (const address of ['GET /api/series/{world}', 'GET /api/shares/{world}']) {
  await ask(address, { world })
  for (let from = 0; from !== null;) from = (await ask(address, { world }, { from, limit: 2, world_key })).next_from
}
const visits = [record_from_tick, status.newest_copy_tick, status.tick - 100, status.tick]
for (const tick of visits.filter((t) => t >= record_from_tick)) {
  const ids = some(newest, 16).slice(0, 16).join(',')
  await ask('GET /api/since/{world}', { world }, { tick, world_key, ids })
}
await ask('GET /api/since/{world}', { world }, { tick: 0, world_key })
await ask('GET /api/since/{world}', { world }, { tick: status.tick + 1e6, world_key })
await ask('GET /api/since/{world}', { world }, { tick: status.tick, world_key: '0123456789abcdef' })

await ask('GET /api/looks/{world}', { world })
await ask('GET /api/looks/{world}/{cell}', { world, cell: 7 })
await ask('GET /api/looks/{world}/{cell}', { world, cell: 2562 })
await ask('GET /api/watches/{world}', { world }, { days: 366, world_key })
await ask('GET /api/log')
await ask('GET /api/log', {}, { kind: 'song' })
await ask('GET /api/log/check')
await ask('GET /api/specimens')
await ask('GET /api/entry/{seq}', { seq: 999999 })
await ask('GET /api/specimen/{number}', { number: 999999 })
const question = await ask('GET /api/question/{world}', { world }, { world_key })
await ask('GET /api/test/{id}', { id: question.tests[0].id })
await ask('GET /api/test/{id}', { id: 'none' })
if (process.argv[4] === 'write') await write(process.argv[5])

/** Everything that people can add, by two browsers and the owner. */
async function write(owner) {
  const random = (n) => [...crypto.getRandomValues(new Uint8Array(n))].map((b) => b.toString(16).padStart(2, '0')).join('')
  const [me, other] = [random(32), random(32)].map((k) => ({ 'X-Genesis-Key': k }))
  const must = (what, holds) => { if (!holds) faults.push(what) }
  const sent = []
  /** What is stored is sent twice at once, as if no answer had come: one request is new, and both have the same answer. */
  async function add(address, words, body, status = 201, headers = me) {
    if (status >= 400 || !STORED_ONCE.includes(address)) return ask(address, words, {}, { headers, body, status })
    const [came, asked] = [[], { request_id: random(16), ...body }]
    const [one, two] = await Promise.all([1, 2].map(() => ask(address, words, {}, { headers, body: asked, came })))
    must(`${address}: sent twice at once: ${came}`, status === null && one === null || came.sort().join() === '200,201')
    must(`${address}: two answers to one request`, JSON.stringify(one) === JSON.stringify(two))
    if (one !== null) sent.push([address, words, headers, asked, one])
    return one
  }
  const here = { world, world_key }
  const now = async () => (await ask('GET /api/status/{world}', { world })).tick
  const until = async (tick) => { while (await now() < tick) await new Promise((r) => setTimeout(r, 200)) }

  // The log may already hold entries.
  const unfinished = async () => (await ask('GET /api/watches/{world}', { world }, { days: 366 })).counts.not_finished
  const total = async (kind) => {
    let n = 0
    for (let before = null; ;) {
      const page = await ask('GET /api/log', {}, { kind, before, limit: 200 })
      n += page.entries.length
      if (page.next_before === null) return n
      before = page.next_before
    }
  }
  const cardsBefore = (await ask('GET /api/specimens', {}, { limit: 1, world_key })).total
  const [leftBefore, looksBefore] = [await unfinished(), await total('look,note')]
  const visit = random(8)
  must('first look', (await add('POST /api/looks', {}, { ...here, visit, cell: 7 })).stored)
  must('second look', !(await add('POST /api/looks', {}, { ...here, visit, cell: 7 }, 200)).stored)

  // One watch to its end and one that is left. The bodies may die meanwhile, so there are some more:
  // as many as one browser may have open. The way of each is known from the tick that its answer names.
  const opened = []
  for (const cell of [null, null, null, null]) {
    opened.push(await add('POST /api/watches', {}, { ...here, cell }))
  }
  await add('POST /api/watches', {}, { ...here, cell: null }, 429)
  must('a watch begins', opened.some((w) => w.begin_from_tick !== null))
  must('it begins where the page can see it', await now() >= Math.max(...opened.map((w) => w.begin_from_tick)))
  const from = Math.max(...opened.map((w) => w.begin_from_tick ?? w.draw.tick))
  await until(from + 256 + 64)
  const measured = []
  for (const w of opened.slice(1)) {
    const fate = await ask('GET /api/fate/{world}/{id}', { world, id: w.organism })
    const died = fate.state === 'dead' && fate.death.tick <= from + 256
    if (died && fate.death.tick <= from) continue
    const said = died ? { answer: 'died', to_tick: fate.death.tick } : { answer: 'water_carried_it', to_tick: null }
    const a = await add('POST /api/watch/{seq}/answer', { seq: w.seq }, { ...said, from_tick: from, text: 'It turned twice.' }, 201)
    if (!died && fate.state === 'awake') measured.push(a.measured)
    await add('POST /api/watch/{seq}/answer', { seq: w.seq }, { ...said, from_tick: from }, 409)
  }
  must('no watch was measured', measured.length > 0 && measured.every((m) => m !== null && m.body_path_mm.length === 65))
  await add('POST /api/watch/{seq}/answer', { seq: opened[0].seq }, { answer: 'not_finished', from_tick: from, to_tick: from + 9 }, 403, other)
  await add('POST /api/watch/{seq}/answer', { seq: opened[0].seq }, { answer: 'moved', from_tick: from }, 400)
  await add('POST /api/watch/{seq}/answer', { seq: opened[0].seq }, { answer: 'not_finished', from_tick: from, to_tick: from + 9 }, 201)
  must('watches are counted', await unfinished() === leftBefore + 1)
  await add('POST /api/watch/{seq}/answer', { seq: (await add('POST /api/watches', {}, { ...here, cell: null })).seq }, { answer: 'not_finished' }, 201)

  const living = (await ask('GET /api/organisms/{world}', { world }, { limit: 8 })).organisms.map((o) => o.id)
  const kept = []
  for (const organism of living) {
    const k = await add('POST /api/specimens', {}, { ...here, organism, name: 'Grey fan', text: 'Six parts.', signed: 'J.' }, null)
    if (k !== null) kept.push(k)
  }
  must('nothing was kept', kept.length > 0)
  await add('POST /api/specimens', {}, { ...here, organism: kept[0].organism }, 409, other)
  await add('POST /api/specimens', {}, { ...here, organism: 999999999 }, 404)
  for (const k of kept) {
    const s = await ask('GET /api/specimen/{number}', { number: k.number }, {}, { headers: other })
    must('words of a specimen are given out', s.words.state === 'waiting' && s.words.text === null && s.digest === k.digest)
  }
  const cards = await ask('GET /api/specimens', {}, { limit: 1, world_key }, { headers: me })
  must('the wall', cards.items[0].words.name === 'Grey fan' && cards.total === cardsBefore + kept.length)

  const note = await add('POST /api/notes', {}, { ...here, tick: null, cell: 7, organism: living[0], about_seq: kept[0].seq, text: 'Many of them hold on.', signed: '' })
  await add('POST /api/notes', {}, { ...here, text: '  ' }, 400)
  const text = async (headers) => (await ask('GET /api/entry/{seq}', { seq: note.seq }, {}, { headers })).entry.words.text
  must('waiting words', await text(me) !== null && await text(other) === null)
  const asOwner = { 'X-Genesis-Owner': owner }
  must('the owner sees them', (await ask('GET /api/owner/waiting', {}, {}, { headers: asOwner })).items.some((i) => i.seq === note.seq))
  await ask('POST /api/owner/words', {}, {}, { headers: asOwner, body: { seq: note.seq, action: 'show' }, status: 200 })
  must('shown words', await text(other) !== null)
  for (let before = null; ;) {
    const page = await ask('GET /api/log', {}, { limit: 3, before, world_key }, { headers: me })
    if (page.next_before === null) break
    before = page.next_before
  }
  must('looks and notes', await total('look,note') === looksBefore + 2)

  // Later, also when it would be refused by now, everything still has its first answer, and nothing is new.
  const entries = await total(null)
  must('everything that is stored was sent twice', new Set(sent.map(([address]) => address)).size === 4)
  for (const [address, words, headers, asked, first] of sent) {
    const { words: written, ...rest } = await ask(address, words, {}, { headers, body: asked, status: 200 })
    must(`${address}: another answer later`, Object.entries(rest).every(([k, v]) => JSON.stringify(v) === JSON.stringify(first[k])))
    must(`${address}: its words`, written?.text === first.words?.text)
    await ask(address, words, {}, { headers, body: { ...asked, text: 'something else' }, status: 400 })
  }
  must('nothing is stored twice', await total(null) === entries)
  const mine = (await ask('GET /api/mine', {}, {}, { headers: me })).entries
  must('export', mine.length > 8 && mine.some((e) => e.kind === 'specimen'))
  must('nobody can be told from a look', mine.every((e) => e.kind !== 'look'))
  must('deleted', (await ask('POST /api/mine/delete_words', {}, {}, { headers: me, status: 200 })).deleted > 1)
  must('no words are left', await text(me) === null)
}

console.log(JSON.stringify({ checked, states: [...states] }, null, 1))
faults.push(...strange)
for (const f of faults) console.error(f)
process.exitCode = faults.length > 0 || wanted.some((address) => !checked[address]) ? 1 : 0
