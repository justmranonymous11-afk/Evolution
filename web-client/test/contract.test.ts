import { readFileSync, readdirSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import {
  ANSWERS, BIRTH_GENES, CAUSE_WORDS, CELLS, DEATH_CAUSES, EVENT_KINDS, FIGURE_KEYS, GENES_UNKNOWN, LOG_KINDS, REFUSALS, REQUESTS, STORED_ONCE,
  atCap, directionOf, fateWords, fill, fossilHash, geneWords, littleChanged, parse, parseRefusal, pathOf, readRefusal, run, verdict, watchLimit, watchesThatTell,
} from '../src/net/contract'
import type { Address, Answer, Check } from '../src/net/contract'
import { actsOffBecause, figureAttributes, figureOf, naturalSpeedOffer, ownTime, reading } from '../src/sheets/host'

type Json = null | boolean | number | string | Json[] | { [key: string]: Json }
type Fields = { [key: string]: Json }

interface Fixture {
  file: string
  address: Address | null
  status: number
  source: string
  made: string | null
  request?: Json
  answer: Json
}

const folder = new URL('./fixtures/observatory/', import.meta.url)
const load = (file: string): { _fixture: Fixture & { same_as?: string }; answer: Json } =>
  JSON.parse(readFileSync(new URL(file, folder), 'utf8'))
const fixtures: Fixture[] = readdirSync(folder).filter((f) => f.endsWith('.json')).map((file) => {
  const { _fixture: about, answer } = load(file)
  return { ...about, file, answer: about.same_as ? load(about.same_as).answer : answer }
})
const answers = fixtures.filter((f): f is Fixture & { address: Address } => f.address !== null && f.status < 400)
const refusals = fixtures.filter((f) => f.status >= 400)
const answerOf = <A extends Address>(file: string, address: A): Answer<A> => {
  const parsed = parse(address, load(file).answer)
  if (!parsed.ok) throw new Error(`${file}: ${parsed.reason}`)
  return parsed.value
}

const doc = readFileSync(new URL('../../docs/OBSERVATORY_API.md', import.meta.url), 'utf8')
/** The text under each address, up to the next heading. */
const sections = new Map(doc.split(/^#{2,3} /m).flatMap((part): [string, string][] => {
  const heading = /^`((?:GET|POST) \/api\/[^`]*)`\n/.exec(part)
  return heading ? [[heading[1], part.slice(heading[0].length)]] : []
}))

/** The table of keys that came later: address, place (`steps[].birth_genes`) and what a missing one is read as. */
const later = [...doc.matchAll(/^\| `((?:GET|POST) \/api\/[^`]*)` \| `([^`]+)` \| `([^`]+)` \|$/gm)]
  .flatMap(([, address, place, without]): { address: string; place: string; without: Json }[] => {
    const row = { address, place, without: JSON.parse(without) as Json }
    // One entry and the export have the shape of the log.
    return address !== 'GET /api/log' ? [row]
      : [row, { ...row, address: 'GET /api/mine' }, { ...row, address: 'GET /api/entry/{seq}', place: place.replace('entries[]', 'entry') }]
  })
function laterAt(f: Fixture, at: (string | number)[]) {
  const place = named(at).replace(/\[\d+\]/g, '[]')
  const key = later.find((k) => k.address === f.address && k.place === place)
  // Those of a log entry belong to the kind `watch`.
  const inData = at.indexOf('data')
  const kind = inData < 0 ? 'watch' : (at.slice(0, inData).reduce<Json>((v, k) => (v as Fields)[k], f.answer) as Fields).kind
  return kind === 'watch' ? key : undefined
}

const isFields = (v: unknown): v is Fields => typeof v === 'object' && v !== null && !Array.isArray(v)

/** Every place in `value`; of a list only the first and the last entry, which stand for the rest, unless `all` are asked for. */
function places(value: unknown, all = false, at: (string | number)[] = []): (string | number)[][] {
  const inside = Array.isArray(value)
    ? [...value.keys()].filter((i) => all || i === 0 || i === value.length - 1)
    : isFields(value) ? Object.keys(value) : []
  return inside.flatMap((k) => [[...at, k], ...places((value as Fields)[k], all, [...at, k])])
}
const named = (at: (string | number)[]): string =>
  at.reduce<string>((s, k) => typeof k === 'number' ? `${s}[${k}]` : s ? `${s}.${k}` : k, '')

/** The same value with one place replaced, or taken out. Only the way to that place is copied. */
function broken(value: Json, [k, ...rest]: (string | number)[], put: Json | undefined): Json {
  const out = (Array.isArray(value) ? [...value] : { ...value as Fields }) as Fields
  if (rest.length > 0) out[k] = broken(out[k], rest, put)
  else if (put === undefined) delete out[k]
  else out[k] = put
  return out as Json
}

/** The keys of every object in `value`, by its place without list numbers: `steps[].copies[]` has `cell,nodes,…`. */
function shapes(value: unknown, at = ''): [string, string][] {
  if (Array.isArray(value)) return value.flatMap((v) => shapes(v, `${at}[]`))
  if (!isFields(value)) return []
  return [[at, Object.keys(value).sort().join()], ...Object.entries(value).flatMap(([k, v]) => shapes(v, `${at}.${k}`))]
}

describe('fixtures', () => {
  it.each(answers.map((f) => [f.file, f] as const))('%s is an answer the types accept', (_, f) => {
    expect(parse(f.address, f.answer)).toEqual({ ok: true, value: expect.anything() })
  })

  it.each(answers.map((f) => [f.file, f] as const))('%s is refused with the place when a part is wrong', (_, f) => {
    const good = parse(f.address, f.answer)
    if (!good.ok) throw new Error(good.reason)
    // What the parsed value does not hold is a key the page ignores. Infections are passed on unread.
    for (const at of places(good.value).filter((p) => !named(p).includes('.infections['))) {
      const was = at.reduce<Json>((v, k) => (v as Fields)[k], f.answer)
      const bad = parse(f.address, broken(f.answer, at, Array.isArray(was) ? { wrong: true } : ['wrong']))
      const reason = bad.ok ? 'accepted' : bad.reason
      expect(reason.startsWith(`${named(at)}: expected `), `${named(at)}: ${reason}`).toBe(true)
    }
    for (const at of places(good.value).filter((p) => typeof p.at(-1) === 'string' && !named(p).includes('.infections['))) {
      if (laterAt(f, at)) continue
      const bad = parse(f.address, broken(f.answer, at, undefined))
      const reason = bad.ok ? 'accepted' : bad.reason
      expect(reason.startsWith(`${named(at)}: expected `) && reason.endsWith(', got nothing'), `${named(at)}: ${reason}`).toBe(true)
    }
  })

  it('without the keys that came later is still understood', () => {
    expect(later.length).toBeGreaterThan(25)
    const seen = new Set<string>()
    for (const f of answers.filter((a) => later.some((k) => k.address === a.address))) {
      const good = parse(f.address, f.answer)
      if (!good.ok) throw new Error(good.reason)
      const missing = places(good.value, true).filter((at) => laterAt(f, at))
      for (const at of missing) {
        const { place, without } = laterAt(f, at)!
        const old = parse(f.address, broken(f.answer, at, undefined))
        // A null that needs one of these keys to say why is new too.
        if (!old.ok) {
          expect([place.replace(/.*\./, ''), old.reason]).toEqual(['birth_genes', expect.stringMatching(/is null only when the genes at birth are unknown$/)])
          continue
        }
        expect(at.reduce<unknown>((v, k) => (v as Fields)[k], old.value), `${f.file} ${named(at)}`).toEqual(without)
        if (JSON.stringify(at.reduce<unknown>((v, k) => (v as Fields)[k], good.value)) !== JSON.stringify(without)) seen.add(`${f.address} ${place}`)
      }
    }
    // Every one of them has an example in which it says something else.
    const unseen = later.filter((k) => k.address !== 'GET /api/mine' && k.address !== 'GET /api/entry/{seq}' && !seen.has(`${k.address} ${k.place}`))
    expect(unseen).toEqual([])
  })

  it.each(refusals.map((f) => [f.file, f] as const))('%s is a refusal with its exact text', (_, f) => {
    const parsed = parseRefusal(f.answer)
    if (!parsed.ok) throw new Error(parsed.reason)
    const { code, text_key, text, values } = parsed.value.error
    const rule = REFUSALS[text_key]
    expect([f.status, code, text]).toEqual([rule.status, rule.code, fill(rule.text, values)])
    expect(text).not.toMatch(/[{}]/)
    expect(readRefusal(JSON.stringify(f.answer))).toEqual(parsed.value.error)
    for (const key of ['code', 'text_key', 'text', 'values']) {
      const bad = parseRefusal(broken(f.answer, ['error', key], undefined))
      expect(bad.ok ? 'accepted' : bad.reason).toMatch(new RegExp(`^error\\.${key}: expected .+, got nothing$`))
    }
  })

  it('every request in a fixture is one the page may send', () => {
    const sent = fixtures.filter((f) => f.request !== undefined)
    expect(sent.length).toBeGreaterThan(0)
    for (const f of sent) {
      const check = REQUESTS[f.address as keyof typeof REQUESTS] as Check<unknown>
      expect(run(check, f.request), f.file).toEqual({ ok: true, value: f.request })
    }
  })

  it('every fixture says where it is from and what was made', () => {
    for (const f of fixtures) {
      expect(f.source, f.file).toMatch(/\S/)
      if (!/\.(sqlite|jsonl|json)/.test(f.source)) expect(f.made, f.file).toMatch(/\S/)
    }
  })

  it('what stores an entry takes an id, and the same one has the same answer', () => {
    // The first key that is missed.
    const missed = (check: Check<unknown>) => { const got = run(check, {}); return got.ok ? '' : got.reason }
    const takes = Object.entries(REQUESTS).filter(([, check]) => missed(check as Check<unknown>).startsWith('request_id: '))
    expect(takes.map(([address]) => address).sort()).toEqual([...STORED_ONCE].sort())
    const [first, again] = ['watch.opened_in_place.json', 'watch.opened_again.json'].map((file) => fixtures.find((f) => f.file === file)!)
    expect([first.status, again.status, again.request, again.answer]).toEqual([201, 200, first.request, first.answer])
  })

  it('every state of the plan has one', () => {
    const line = 'GET /api/line/{world}/{id}'
    const question = 'GET /api/question/{world}'
    const of = <A extends Address>(address: A): Answer<A>[] => answers.filter((f) => f.address === address).map((f) => answerOf(f.file, address))
    expect(new Set(of(line).map((l) => l.end?.kind ?? 'more pages'))).toEqual(new Set(['founder', 'record_cut', 'vent_cell', 'more pages']))
    expect(of(line).some((l) => l.steps.some((s) => s.copies.some((c) => c.state === 'dormant')))).toBe(true)
    expect(new Set(of(question).map((q) => q.here.state))).toEqual(new Set(['tested', 'not_tested_yet', 'nobody_fits', 'not_testable']))
    const tests = of(question).flatMap((q) => q.tests)
    expect(tests.some((t) => (t.group_rule ?? 1) > 1 && t.bodies > 0)).toBe(true)
    expect(tests.some((t) => t.bodies === 0)).toBe(true)
    expect(new Set(of('GET /api/fate/{world}/{id}').map((f) => f.state))).toEqual(new Set(['awake', 'dormant', 'dead']))
    expect(of('GET /api/status/{world}').some((s) => s.living === 0)).toBe(true)
    expect(of('GET /api/status/{world}').some((s) => atCap(s.living, s.caps.living))).toBe(true)
    expect(new Set(of('GET /api/log').flatMap((l) => l.entries.map((e) => e.kind)))).toEqual(new Set(LOG_KINDS))
    expect(new Set(of(line).flatMap((l) => l.steps.map((s) => s.birth_genes)))).toEqual(new Set(['recorded', 'first_copy']))
    expect(new Set(of('POST /api/specimens').map((k) => [k.genes_match, k.genes_changed_since_birth, k.birth_genes].join())))
      .toEqual(new Set(['true,false,recorded', 'false,true,recorded', ',true,unknown']))
    const answered = of('POST /api/watch/{seq}/answer')
    expect(new Set(answered.map((a) => a.late))).toEqual(new Set([true, false]))
    expect(new Set(answered.map((a) => a.disagree))).toEqual(new Set([true, false, null]))
    expect(answered.every((a) => a.disagree === null === (a.measured === null))).toBe(true)
    expect(of('POST /api/watches').some((w) => w.begin_from_tick === null)).toBe(true)
    expect(new Set(of('GET /api/status/{world}').map((s) => s.record))).toEqual(new Set(['open', 'offline']))
    expect(of(question).some((q) => q.here.next_test_tick === null && q.here.every_ticks === null)).toBe(true)
    const keys = refusals.map((f) => (f.answer as { error: { text_key: string } }).error.text_key)
    expect([...new Set(keys)].sort()).toEqual(Object.keys(REFUSALS).sort())
  })
})

describe('OBSERVATORY_API.md', () => {
  it('has a section for exactly the addresses of the types', () => {
    expect([...sections.keys()].sort()).toEqual(Object.keys(ANSWERS).sort())
  })

  it('has a fixture for every address', () => {
    const covered = new Set(answers.map((f) => f.address))
    expect([...sections.keys()].filter((a) => !covered.has(a as Address))).toEqual([])
  })

  it('names every key of every answer under its address', () => {
    for (const [address, section] of sections) {
      for (const f of answers.filter((a) => a.address === address)) {
        const first = Array.isArray(f.answer) ? f.answer[0] : f.answer
        const parsed = parse(f.address, f.answer)
        if (!parsed.ok || !isFields(first)) continue
        const keys = Object.keys(Array.isArray(parsed.value) ? parsed.value[0] : parsed.value)
        expect(keys.filter((k) => !new RegExp(`["\`]${k}["\`]`).test(section)), address).toEqual([])
      }
    }
  })

  it('has examples that are JSON with the keys of the answer', () => {
    let examples = 0
    for (const [address, section] of sections) {
      const block = /```json\n([\s\S]*?)```/.exec(section)
      if (!block) continue
      examples++
      const real = new Set(answers.filter((a) => a.address === address).flatMap((f) => shapes(f.answer)).map(([at, keys]) => `${at}: ${keys}`))
      const unlike = shapes(JSON.parse(block[1])).map(([at, keys]) => `${at}: ${keys}`).filter((s) => !real.has(s))
      expect(unlike, address).toEqual([])
    }
    // Only a guard: the addresses without an example name their keys in the text.
    expect(examples).toBeGreaterThan(30)
  })

  it('lists the refusals of the types, word for word', () => {
    const rows = [...doc.matchAll(/^\| `(\w+)` \| (\d{3}) \| `(\w+)` \| (.*) \|$/gm)].map((m) => [m[1], Number(m[2]), m[3], m[4]])
    expect(rows).toEqual(Object.entries(REFUSALS).map(([k, r]) => [k, r.status, r.code, r.text]))
  })

  it('has no ice age among the events, because nothing looks for one', () => {
    const list = /^- `events` lists .*$/m.exec(doc)![0].split('`cell`')[0]
    expect([...list.matchAll(/`(\w+)`/g)].map((m) => m[1]).slice(1)).toEqual([...EVENT_KINDS])
    expect(EVENT_KINDS).not.toContain('glaciation')
    expect(doc).toContain('"No impact or great eruption is recorded in this world."')
  })

  it('names every source of genes and every kind of entry that the types have', () => {
    const table = /\| `birth_genes` \| Meaning[^]*?\n\n/.exec(doc)![0]
    expect([...table.matchAll(/^\| `(\w+)` \|/gm)].map((m) => m[1]).slice(1)).toEqual([...BIRTH_GENES])
    expect(doc).toContain(GENES_UNKNOWN)
    const kinds = /\| `kind` \| `data` \|[^]*?\n\n/.exec(doc)![0]
    expect([...kinds.matchAll(/^\| `(\w+)` \|/gm)].map((m) => m[1]).slice(1)).toEqual([...LOG_KINDS])
  })

  it('ends with the requests to an owner', () => {
    expect(doc.split(/^## /m).at(-1)).toMatch(/^Requests to an owner\n/)
  })
})

describe('checks', () => {
  it('say what was wrong, where, and with what', () => {
    const cells = load('cells.running.json').answer as Fields
    expect(parse('GET /api/cells/{world}', { ...cells, tick: 1.5 })).toEqual({ ok: false, reason: 'tick: expected a whole number of 0 or more, got 1.5' })
    expect(parse('GET /api/cells/{world}', { ...cells, organisms: [1, 2] })).toEqual({
      ok: false, reason: `organisms: expected ${CELLS} entries, got "a list of 2"` })
    expect(parse('GET /api/cells/{world}', null)).toEqual({ ok: false, reason: 'answer: expected an object, got null' })
  })

  it('leave out keys the page does not know', () => {
    const parsed = parse('POST /api/looks', { world_key: '0123456789abcdef', cell: 1, stored: true, visits: 1, later: 'x' })
    expect(parsed.ok && 'later' in parsed.value).toBe(false)
  })

  it('refuse answers that contradict themselves', () => {
    const wrong = <A extends Address>(address: A, file: string, change: (a: Answer<A>) => void): string => {
      const copy = structuredClone(answerOf(file, address))
      change(copy)
      const parsed = parse(address, copy)
      return parsed.ok ? 'accepted' : parsed.reason
    }
    expect(wrong('GET /api/result/{seq}', 'result.hint.json', (r) => { r.changed.pop() })).toMatch(/^changed: \d+ values for \d+ ticks$/)
    expect(wrong('GET /api/result/{seq}', 'result.hint.json', (r) => { r.compare!.verdict = 'clear_difference' })).toMatch(/verdict does not follow/)
    expect(wrong('GET /api/line/{world}/{id}', 'line.founder.json', (l) => { l.steps.splice(1, 1) })).toMatch(/^steps\[1\] does not follow/)
    expect(wrong('GET /api/since/{world}', 'since.from_zero.json', (s) => { s.born++ })).toBe('then + born - died is not now')
    expect(wrong('GET /api/shares/{world}', 'shares.founders.json', (s) => { s.rows[0].others += 0.1 })).toMatch(/do not add up to 1$/)
    expect(wrong('GET /api/question/{world}', 'question.passed.json', (q) => { q.counted.passed = 0 })).toMatch(/^counted.passed is 0, but 1/)
    expect(wrong('GET /api/fate/{world}/{id}', 'fate.genes_unknown.json', (f) => { f.birth_genes = 'recorded' })).toMatch(/^genome_hash is null only when/)
    expect(wrong('POST /api/specimens', 'keep.kept.json', (k) => { k.genes_match = null })).toMatch(/^genes_match is null only when/)
    expect(wrong('POST /api/watch/{seq}/answer', 'watch.answered.json', (w) => { w.measured = null })).toBe('disagree needs a measurement')
    expect(wrong('GET /api/fate/{world}/{id}', 'fate.line_ended.json', (f) => { f.line_ended = false })).toMatch(/^line_ended does not fit/)
  })

  it('take null where the program does not know its commit', () => {
    const about = load('about.server.json').answer as Fields
    expect(parse('GET /api/about', { ...about, engine_commit: null }).ok).toBe(true)
    expect(parse('GET /api/specimen/{number}', { ...load('specimen.download.json').answer as Fields, engine_commit: null }).ok).toBe(true)
  })

  it('take plain text for no refusal of this contract', () => {
    expect(readRefusal('unknown world')).toBeNull()
    expect(readRefusal('{"error":{"code":"offline"}}')).toBeNull()
  })
})

describe('small rules', () => {
  it('build paths', () => {
    expect(pathOf('GET /api/since/{world}', { world: 0 }, { tick: 8192, ids: '1,2', world_key: null })).toBe('api/since/0?tick=8192&ids=1%2C2')
    expect(() => pathOf('GET /api/line/{world}/{id}', { world: 0 })).toThrow('needs id')
  })

  it('give a headline from the number of runs alone', () => {
    expect([verdict(4, false), verdict(4, true), verdict(18, true), verdict(19, true)]).toEqual(['no_effect_seen', 'hint', 'hint', 'clear_difference'])
  })

  it('give the limit for watches that saw nothing', () => {
    expect(watchLimit(212)).toBeCloseTo(0.014, 3)
    expect(watchLimit(30)).toBeCloseTo(0.095, 3)
    expect(watchesThatTell({ moved_by_itself: 0, water_carried_it: 118, did_not_move: 61, could_not_tell: 20, died: 3, not_finished: 9 })).toBe(179)
  })

  it('call five percent about as many', () => {
    expect([directionOf(100, 105), directionOf(100, 106), directionOf(100, 94), directionOf(0, 0), directionOf(0, 1)])
      .toEqual(['about_as_many', 'more', 'fewer', 'about_as_many', 'more'])
  })

  it('say little changed only for two different rows', () => {
    const s = answerOf('since.little_changed.json', 'GET /api/since/{world}')
    expect(littleChanged(s.then, s.now)).toBe(true)
    expect(littleChanged(s.now, s.now)).toBe(false)
    expect(littleChanged({ ...s.then, living: s.then.living * 2 }, s.now)).toBe(false)
  })

  it('write the end of a body in words', () => {
    expect(fateWords(answerOf('fate.awake.json', 'GET /api/fate/{world}/{id}'))).toEqual([])
    expect(fateWords(answerOf('fate.dead.json', 'GET /api/fate/{world}/{id}'))).toEqual([
      'It died at tick 8,912: old age.', 'It left 1,863 living and 0 dormant descendants.'])
    expect(fateWords(answerOf('fate.line_ended.json', 'GET /api/fate/{world}/{id}'))[1]).toMatch(/^Its line has ended\./)
    expect(Object.keys(CAUSE_WORDS)).toEqual([...DEATH_CAUSES])
  })

  it('say of kept genes only what is known', () => {
    const words = (file: string) => geneWords(answerOf(file, 'POST /api/specimens'))
    expect(words('keep.kept.json')).toBe('Genes checked against its birth record.')
    expect(words('keep.genes_changed.json')).toMatch(/^A virus changed its genes since its birth\./)
    expect(words('keep.genes_unknown.json')).toBe(GENES_UNKNOWN)
  })

  it('read the gene hash of a fossil', () => {
    expect(fossilHash([69, 165, 149, 130, 89, 111, 131, 16])).toBe('10836f598295a545')
  })
})

describe('the seam to the picture', () => {
  it('a reading tells its followers at once and after each change', () => {
    const tick = reading(1)
    const seen: number[] = []
    const stop = tick.follow((t) => seen.push(t))
    tick.set(1)
    tick.set(2)
    stop()
    tick.set(3)
    expect([seen, tick.value]).toEqual([[1, 2], 3])
  })

  it('a number carries what its method sheet needs', () => {
    const attributes = figureAttributes('living', 'Living', '8,192', 40960)
    expect(figureOf({ figure: attributes['data-figure'], label: attributes['data-label'], value: attributes['data-value'], tick: attributes['data-tick'] }))
      .toEqual({ figure: 'living', label: 'Living', value: '8,192', tick: 40960 })
    // A number about one body names it, so that its raw answer is about the same one.
    const about = figureAttributes('organism_nodes', 'Parts', '9', 40960, { id: 88871, cell: 0 })
    expect(figureOf({ figure: 'organism_nodes', label: 'Parts', value: '9', tick: '40960', aboutId: about['data-about-id'], aboutCell: about['data-about-cell'] }))
      .toEqual({ figure: 'organism_nodes', label: 'Parts', value: '9', tick: 40960, id: 88871, cell: 0 })
    expect(figureOf({ figure: 'nothing', label: '', value: '' })).toBeNull()
    expect(new Set(FIGURE_KEYS).size).toBe(FIGURE_KEYS.length)
  })

  it('offers a recording only when it is long enough and the world is slow', () => {
    expect(naturalSpeedOffer({ from_tick: 0, to_tick: 512 }, 7.6)).toEqual({ seconds: 16 })
    expect(naturalSpeedOffer({ from_tick: 0, to_tick: 100 }, 7.6)).toBeNull()
    expect(naturalSpeedOffer({ from_tick: 0, to_tick: 512 }, 30)).toBeNull()
    expect(naturalSpeedOffer({ from_tick: 0, to_tick: 512 }, null)).toBeNull()
  })

  it('turns acts off with the text of the link', () => {
    const world = { id: 0, key: '0123456789abcdef', name: 'canonical', kind: 'main' } as const
    const lost = { live: false, late: false, text: 'Connection lost, trying again.', behind_ticks: null, paused: false }
    expect(actsOffBecause(lost, world)).toBe(lost.text)
    expect(actsOffBecause({ ...lost, live: true }, world)).toBeNull()
    // Late is not lost.
    expect(actsOffBecause({ ...lost, late: true }, world)).toBeNull()
    expect(actsOffBecause({ ...lost, live: true }, null)).toBe('Connecting')
  })

  it('counts a life in seconds of its own time', () => {
    expect(ownTime(1000, 584, 12.8)).toEqual({ alive_s: 13, one_takes_s: 2.5 })
    expect(ownTime(1000, 584, 0).one_takes_s).toBeNull()
  })
})
