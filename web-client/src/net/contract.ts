/**
 * What the world server answers, as types and as checks that run on every answer. The words for all
 * of it are in docs/OBSERVATORY_API.md; this file and that one are changed together.
 *
 * `parse('GET /api/status/{world}', json)` returns the typed answer, or one readable reason why it is
 * not one. Keys the page does not know are ignored, so the server may add some.
 *
 * Ticks and ids are whole numbers, hashes lower-case hex, and the unit is the end of the key
 * (`_mm_s`, `_k`, `_ticks`). `null` means "not known" or "does not apply", never zero. Keys that came
 * later are read with `added`, so that an answer without them is still understood.
 */

// ---------------------------------------------------------------- checks

export type Check<T> = (value: unknown, at: string) => T
export type Typed<C> = C extends Check<infer T> ? T : never
export type Parsed<T> = { ok: true; value: T } | { ok: false; reason: string }

class Mismatch extends Error {}

function shown(v: unknown): string {
  if (v === undefined) return 'nothing'
  const s = JSON.stringify(v) ?? typeof v
  return s.length > 60 ? `${s.slice(0, 57)}...` : s
}

function refuse(at: string, wanted: string, got: unknown): never {
  throw new Mismatch(`${at}: expected ${wanted}, got ${shown(got)}`)
}

export const text: Check<string> = (v, at) => typeof v === 'string' ? v : refuse(at, 'text', v)

export const flag: Check<boolean> = (v, at) => typeof v === 'boolean' ? v : refuse(at, 'true or false', v)

export const number: Check<number> = (v, at) =>
  typeof v === 'number' && Number.isFinite(v) ? v : refuse(at, 'a number', v)

export const between = (low: number, high: number): Check<number> => (v, at) => {
  const n = number(v, at)
  return n >= low && n <= high ? n : refuse(at, `a number from ${low} to ${high}`, v)
}

/** Whole numbers above 2^53 cannot arrive intact in JSON, so they are refused here. */
export const whole = (low = 0, high = Number.MAX_SAFE_INTEGER): Check<number> => (v, at) =>
  typeof v === 'number' && Number.isSafeInteger(v) && v >= low && v <= high
    ? v
    : refuse(at, high === Number.MAX_SAFE_INTEGER ? `a whole number of ${low} or more` : `a whole number from ${low} to ${high}`, v)

export const hex = (digits: number): Check<string> => (v, at) =>
  typeof v === 'string' && v.length === digits && /^[0-9a-f]*$/.test(v) ? v : refuse(at, `${digits} lower-case hex digits`, v)

export const oneOf = <const T extends readonly string[]>(...words: T): Check<T[number]> => (v, at) =>
  typeof v === 'string' && words.includes(v) ? v : refuse(at, `one of ${words.join(', ')}`, v)

export const orNull = <T>(check: Check<T>): Check<T | null> => (v, at) => v === null ? null : check(v, at)

/** A key that older servers and older entries do not have. Without it the value is `without`. */
function added<T>(check: Check<T>): Check<T | null>
function added<T, const W>(check: Check<T>, without: W): Check<T | W>
function added<T>(check: Check<T>, without: unknown = null): Check<unknown> {
  return (v, at) => v === undefined ? without : check(v, at)
}

export const list = <T>(check: Check<T>, low = 0, high = Infinity): Check<T[]> => (v, at) => {
  if (!Array.isArray(v)) return refuse(at, 'a list', v)
  if (v.length < low || v.length > high) {
    return refuse(at, low === high ? `${low} entries` : `${low} to ${high} entries`, `a list of ${v.length}`)
  }
  return v.map((e, i) => check(e, `${at}[${i}]`))
}

type Shape = Record<string, Check<unknown>>
type Shaped<S extends Shape> = { [K in keyof S]: Typed<S[K]> }

const fields = (v: unknown, at: string): Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v) ? v as Record<string, unknown> : refuse(at, 'an object', v)

export const object = <S extends Shape>(shape: S): Check<Shaped<S>> => (v, at) => {
  const from = fields(v, at)
  const out: Record<string, unknown> = {}
  for (const key in shape) out[key] = shape[key](from[key], at ? `${at}.${key}` : key)
  return out as Shaped<S>
}

/** One shape for each value of `key`. */
const byKind = <K extends string, S extends Record<string, Shape>>(key: K, shapes: S) =>
  (v: unknown, at: string): { [W in keyof S & string]: { [P in K]: W } & Shaped<S[W]> }[keyof S & string] => {
    const kind = oneOf(...Object.keys(shapes))(fields(v, at)[key], at ? `${at}.${key}` : key)
    return { [key]: kind, ...object(shapes[kind])(v, at) } as never
  }

/** `check`, and then a rule about the whole value that returns what is wrong with it. */
const ruled = <T>(check: Check<T>, rule: (value: T) => string | null): Check<T> => (v, at) => {
  const value = check(v, at)
  const wrong = rule(value)
  if (wrong) throw new Mismatch(at ? `${at}: ${wrong}` : wrong)
  return value
}

const rising = (ticks: number[]): boolean => ticks.every((t, i) => i === 0 || t > ticks[i - 1])

export function run<T>(check: Check<T>, value: unknown): Parsed<T> {
  try {
    return { ok: true, value: check(value, '') }
  } catch (e) {
    if (e instanceof Mismatch) return { ok: false, reason: e.message.replace(/^: /, 'answer: ') }
    throw e
  }
}

// ---------------------------------------------------------------- shared pieces

export const CELLS = 2562
/** The one paused prepared world, when a server has it open. */
export const PREPARED_WORLD = 999
export const SERIES_TICKS = 2048
export const COPY_TICKS = 8192
export const WATCH_TICKS = 256
export const NAME_MAX = 40
export const WORDS_MAX = 280

const tick = whole()
const id = whole(1)
const count = whole()
const cell = whole(0, CELLS - 1)
const share = between(0, 1)
const vec3 = list(number, 3, 3)
const perCell = <T>(check: Check<T>) => list(check, CELLS, CELLS)

/** Seconds are whole and the zone is always UTC: `2026-12-25T02:00:00Z`. */
export const utc: Check<string> = (v, at) =>
  typeof v === 'string' && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(v) && !Number.isNaN(Date.parse(v))
    ? v : refuse(at, 'a UTC time such as 2026-12-25T02:00:00Z', v)
export const day: Check<string> = (v, at) =>
  typeof v === 'string' && /^\d{4}-\d\d-\d\d$/.test(v) && !Number.isNaN(Date.parse(v))
    ? v : refuse(at, 'a day such as 2026-12-25', v)

/** The first keys of every new answer about one world. */
const world = { world: whole(), world_key: hex(16), tick }

/**
 * Where the gene hash "at birth" of a body comes from: the record of its birth, the first copy of a
 * world whose record began later (no virus had changed the body by then), or nowhere, because a virus had.
 */
export const BIRTH_GENES = ['recorded', 'first_copy', 'unknown'] as const
export type BirthGenes = typeof BIRTH_GENES[number]
const birthGenes = added(oneOf(...BIRTH_GENES))
const knownGenes = (b: { genome_hash: string | null; birth_genes: BirthGenes | null }): string | null =>
  b.genome_hash === null && b.birth_genes !== 'unknown' ? 'genome_hash is null only when the genes at birth are unknown' : null

export const LIFE_STATES = ['awake', 'dormant', 'dead'] as const
export type LifeState = typeof LIFE_STATES[number]

export const DEATH_CAUSES = [
  'atp_starvation', 'thermal', 'hypoxia', 'desiccation', 'mechanical', 'predation',
  'viral_lysis', 'senescence', 'toxin', 'radiation', 'autoimmune', 'not_recorded',
] as const
export type DeathCause = typeof DEATH_CAUSES[number]

/** How the page names a cause, for "It died at tick {t}: {cause}." */
export const CAUSE_WORDS: Record<DeathCause, string> = {
  atp_starvation: 'out of energy',
  thermal: 'too hot or too cold',
  hypoxia: 'too little oxygen',
  desiccation: 'dried out',
  mechanical: 'broken by force',
  predation: 'eaten',
  viral_lysis: 'burst by a virus',
  senescence: 'old age',
  toxin: 'poison',
  radiation: 'radiation',
  autoimmune: 'attacked by its own defences',
  not_recorded: 'the cause was not recorded',
}

/** A body as it grew, not as it is bent now. Origin at its first part; x and y level, z up. */
const body = object({
  length_mm: number,
  parts: ruled(list(object({
    at_mm: vec3,
    radius_mm: number,
    /** Place of the parent part in this list; null for the first part. */
    parent: orNull(whole()),
    /** Eight fractions in the order of `TISSUES` in model/types.ts. */
    tissue: list(share, 8, 8),
  }), 1), (parts) => {
    const bad = parts.findIndex((p, i) => p.parent !== null && p.parent >= parts.length || p.parent === i)
    return bad < 0 ? null : `part ${bad} has no such parent part`
  }),
})
export type Body = Typed<typeof body>

/** Awake and dormant descendants through either parent, counted at `at_tick`. */
const descendants = object({ living: count, dormant: count, at_tick: tick })

/** Null while the body lives. `tick` is null when it died before deaths were recorded. */
const death = orNull(object({ tick: orNull(tick), cause: oneOf(...DEATH_CAUSES) }))

// ---------------------------------------------------------------- refusals

export const REFUSAL_CODES = [
  'bad_request', 'owner_only', 'forbidden', 'not_found', 'conflict', 'too_large', 'limit_reached', 'offline',
] as const
export type RefusalCode = typeof REFUSAL_CODES[number]

/** Every refusal the new addresses can give. The words in braces are filled from `values`. */
export const REFUSALS = {
  bad_parameter: { status: 400, code: 'bad_request', text: 'The server does not accept {name}: {why}.' },
  tick_ahead: { status: 400, code: 'bad_request', text: 'This world has not reached tick {tick} yet. It is at tick {now}.' },
  owner_only: { status: 401, code: 'owner_only', text: 'Only the owner of this server can do that.' },
  other_origin: { status: 403, code: 'forbidden', text: 'The log takes entries only from its own page.' },
  not_your_watch: { status: 403, code: 'forbidden', text: 'This watch was opened by another browser.' },
  unknown_address: { status: 404, code: 'not_found', text: 'There is nothing at this address.' },
  unknown_world: { status: 404, code: 'not_found', text: 'This server has no such world.' },
  not_awake: { status: 404, code: 'not_found', text: 'Organism {id} is not awake.' },
  not_on_record: { status: 404, code: 'not_found', text: 'Organism {id} is not in the record of this world.' },
  not_recorded: { status: 404, code: 'not_found', text: 'This world keeps no record of that.' },
  before_record: { status: 404, code: 'not_found', text: 'The record of this world starts at tick {from_tick}.' },
  deaths_not_recorded: { status: 404, code: 'not_found', text: 'Deaths are on record only from tick {from_tick}.' },
  no_copy: { status: 404, code: 'not_found', text: 'No copy of this world was stored at tick {tick}. The nearest is tick {nearest_tick}.' },
  body_not_stored: { status: 404, code: 'not_found', text: 'Bodies were not stored before tick {from_tick}.' },
  no_such_entry: { status: 404, code: 'not_found', text: 'The log has no entry {seq}.' },
  no_such_specimen: { status: 404, code: 'not_found', text: 'The collection has no specimen {number}.' },
  no_such_test: { status: 404, code: 'not_found', text: 'There is no such swim test.' },
  paths_not_stored: { status: 404, code: 'not_found', text: 'The paths of this test were not stored.' },
  no_result_yet: { status: 404, code: 'not_found', text: 'Plan {seq} has no result yet.' },
  world_restarted: { status: 409, code: 'conflict', text: 'The world you visited has ended. This is another one, started on {date}.' },
  world_paused: { status: 409, code: 'conflict', text: 'The world is paused, so there is nothing to watch.' },
  nobody_awake: { status: 409, code: 'conflict', text: 'Nothing is awake there at tick {tick}.' },
  already_answered: { status: 409, code: 'conflict', text: 'This watch already has an answer.' },
  died_before_keep: { status: 409, code: 'conflict', text: 'Too late: it died at tick {tick} and its genes were not stored.' },
  genes_do_not_match: { status: 409, code: 'conflict', text: 'Not kept: the genes do not match the birth record. This is a fault of ours and is now in the log.' },
  already_kept: { status: 409, code: 'conflict', text: 'Organism {id} is already in the collection, as specimen {number}.' },
  already_sealed: { status: 409, code: 'conflict', text: 'You have already sealed what you expect for this.' },
  sealing_closed: { status: 409, code: 'conflict', text: 'Sealing for tick {at_tick} is closed. It opens again when that tick is reached.' },
  plan_locked: { status: 409, code: 'conflict', text: 'A locked plan cannot be changed.' },
  main_world_touched: { status: 409, code: 'conflict', text: 'The main world was touched at tick {tick}, so it cannot serve as the untouched run.' },
  too_large: { status: 413, code: 'too_large', text: 'This is more than {bytes} bytes. It was not stored.' },
  limit_watches: { status: 429, code: 'limit_reached', text: 'The log takes {limit} watches a day from one browser. This one was not stored.' },
  limit_specimens: { status: 429, code: 'limit_reached', text: 'The log takes {limit} specimens a day from one browser. This one was not stored.' },
  limit_notes: { status: 429, code: 'limit_reached', text: 'The log takes {limit} notes a day from one browser. This one was not stored.' },
  limit_predictions: { status: 429, code: 'limit_reached', text: 'The log takes {limit} predictions a day from one browser. This one was not stored.' },
  limit_plans: { status: 429, code: 'limit_reached', text: 'The log takes {limit} plans a day from one browser. This one was not stored.' },
  queue_full: { status: 429, code: 'limit_reached', text: '{limit} plans are waiting already. This one was not stored.' },
  log_busy: { status: 429, code: 'limit_reached', text: 'Too many entries arrived in the last minute. This one was not stored.' },
  try_again: { status: 429, code: 'limit_reached', text: 'The server is busy with a request of this kind. Try again in {seconds} s.' },
  log_offline: { status: 503, code: 'offline', text: 'The log does not answer. Nothing was stored.' },
  record_offline: { status: 503, code: 'offline', text: 'The family record does not answer.' },
} as const satisfies Record<string, { status: number; code: RefusalCode; text: string }>
export type RefusalKey = keyof typeof REFUSALS

const refusal = object({
  error: object({
    code: oneOf(...REFUSAL_CODES),
    text_key: oneOf(...Object.keys(REFUSALS) as RefusalKey[]),
    /** The sentence of `text_key`, filled in, ready to show. */
    text,
    values: (v, at) => {
      const out: Record<string, string | number> = {}
      for (const [k, e] of Object.entries(fields(v, at))) {
        out[k] = typeof e === 'string' || typeof e === 'number' ? e : refuse(`${at}.${k}`, 'text or a number', e)
      }
      return out
    },
  }),
})
export type Refusal = Typed<typeof refusal>['error']

/** A sentence with its {words} filled in; numbers get thousands separators. */
export const fill = (sentence: string, values: Record<string, string | number>): string =>
  sentence.replace(/\{(\w+)\}/g, (all, k: string) => {
    const v = values[k]
    return v === undefined ? all : typeof v === 'number' ? v.toLocaleString('en') : v
  })

/**
 * Why a request was refused. The addresses that existed before this contract answer in plain text, and
 * an address a server does not have yet answers with anything at all; both come back as null.
 */
export function readRefusal(body: string): Refusal | null {
  let json: unknown
  try {
    json = JSON.parse(body)
  } catch {
    return null
  }
  const parsed = run(refusal, json)
  return parsed.ok ? parsed.value.error : null
}

// ---------------------------------------------------------------- existing answers

const health = object({
  worlds: list((v, at): [number, string, number, string | null] => {
    const row = list((e) => e, 4, 4)(v, at)
    return [whole()(row[0], `${at}[0]`), text(row[1], `${at}[1]`), tick(row[2], `${at}[2]`), orNull(text)(row[3], `${at}[3]`)]
  }),
  qa: orNull(object({ world: whole(), name: text, tick, paused: flag })),
  rss_bytes: count,
  wire_version: whole(1),
  wire_formats: list(text),
  scale_tier: text,
})

const checkpoints = list(object({
  name: text, file: text, tick, seed: whole(), state_blake3: hex(64), file_blake3: hex(64), provenance: text, certified: flag,
}))

const activated = object({
  world: whole(), name: text, tick, checkpoint_tick: tick, paused: flag, state_blake3: hex(64),
  provenance: text, certified: flag, format_version: whole(1), load_notes: list(text),
})

const cells = object({
  world: whole(), tick, cells: whole(CELLS, CELLS), total_organisms: count, total_plants: count,
  organisms: perCell(count), plants: perCell(count),
})

const organisms = object({
  world: whole(), tick, cell: orNull(cell), total: count, offset: count, next_offset: orNull(count),
  organisms: list(object({
    id, cell, nodes: whole(1), position: vec3, biomass: whole(), generation: count,
    viral_load: number, strain_epitopes: list(text),
  })),
})

/** The keys after `patho` are new (S2); a server without them is refused by this check. */
const organism = object({
  world: whole(), tick, id,
  /** 0 when it has none, as in the engine. */
  parent: whole(), second_parent: whole(),
  generation: count, cell,
  /** Micromoles of carbon. */
  biomass: whole(),
  atp_uj: number, nodes: whole(1),
  /** Metres east and north of the middle of its place, and metres above the zero level. */
  position: vec3,
  heading_rad: number, pigment_nm: whole(), plan_horizon: whole(0, 3),
  phenotype: list(number, 6, 6), tissue_simplex: list(share, 11, 11), brain_mse: number,
  patho: orNull(object({ infections: list((v) => v), memory: list(number) })),
  world_key: hex(16), birth_tick: tick, genome_hash: hex(16),
  /** Level speed against the water by its own force. 0: it is not pushing. Sinking and rising are in neither speed. */
  own_speed_mm_s: between(0, Infinity),
  drift_speed_mm_s: between(0, Infinity),
  holds_bed: flag,
  /** How recently it was fed, not how much is in it: see the figure `organism_gut_fill`. */
  gut_fill: added(share),
})

const phylogeny = object({
  world: whole(), live_population: count, isolated_clades: count, max_generation: count,
  rows: list(object({ id, parent_a: whole(), parent_b: whole(), birth_tick: tick, generation: count, genome_hash: hex(16) })),
})

const globeFrame = object({
  tick,
  elevation_mm: perCell(number), temperature_centikelvin: perCell(number), ice_mm: perCell(count),
  precipitation_umol_day: perCell(count), biomass_umol: perCell(count),
  albedo_q: perCell(whole(0, 255)), cloud_q: perCell(whole(0, 255)),
  sea_level_m: number, dust_tau: number, sulfate_tau: number,
})

const site = object({
  elevation_m: number, precipitation_umol_day: number, runoff_umol_day: number, temperature_k: number,
  ice_m: number, plate: whole(0, 255), crust_age_myr: number, vent: flag, ir_umol: number,
})

const drill = object({
  world: whole(), tick, cell, site, layer_count: count, total_strata_ir_umol: number, fossil_count: count,
  /** Oldest first: the last one is the surface. */
  layers: list(object({
    age_kyr: count, deposited_tick: tick, thickness_mm: count, lithology: text, delta13c_x10: number,
    ir_umol: number, flags: whole(0, 255),
    fossil: orNull(object({
      tick,
      /** Eight bytes, lowest first; `fossilHash` turns them into the usual 16 digits. */
      genome_hash: list(whole(0, 255), 8, 8),
      nodes: whole(0, 255), mineral_q: whole(0, 255), symmetry: whole(0, 255), soft_body_preserved: flag,
      phenotype: list(number, 6, 6),
    })),
  })),
})

const history = object({
  tick, hash: hex(64),
  frame: object({
    radius_m: number, adult_m: number, ocean_depth_m: number, relief_m: number, coriolis_s: number,
    horizontal_m: number, ocean_speed_ms: number, air_speed_ms: number, gravity_ms2: number,
  }),
  time_scales: object({ division_ticks: count, generation_ticks: count, glacial_ticks: count, wilson_ticks: count }),
  life: object({ population: count, spore_count: count, births: count, deaths: count, max_nodes: count, max_generation: count }),
  patho: object({ active_strains: count, live_infected_hosts: count, dormant_infected_spores: count, prevalence: number }),
  pending: list(list(tick, 2, 2)),
  /** Eight element totals as text, because they can pass 2^53. */
  ledger: list(text, 8, 8),
})

/** One entry for each of the 2,562 places. */
const globe = object({ tick, sites: list(site, 1, CELLS) })

const slowmo = object({
  source: oneOf('qa', 'ram', 'disk'),
  sample: object({
    tick, par: number, temperature_k: number, sea_level_m: number, pose_count: whole(0, 16),
    poses: list(object({ id: whole(), cell, nodes: whole(0, 255), pos: vec3, heading: number }), 16, 16),
  }),
})

const madeWorld = object({ world: whole() })
const probed = object({ world: whole(), tick, cell, kind: oneOf('nutrient-pulse', 'acoustic-pulse', 'thermal-pulse'), applied: flag })

const confocal = object({
  world: whole(), tick, host_id: whole(), fluorescence_a: number, fluorescence_b: number, voxel_count: count,
  packet: object({
    host_id: whole(),
    voxels: list(object({
      pos_local: vec3, radius_m: number, dapi_tissue: number, cy5_immune: number,
      loads: list(list(number, 3, 3)),
    })),
  }),
})

const ancestry = object({
  historical_tick: tick, present_tick: tick, assay_ticks: count,
  source_organism_ids: list(id, 2, 2), genome_blake3: list(hex(64), 2, 2), cohort_order: list(text, 2, 2),
  initial_counts: list(count, 2, 2), end_counts: list(count, 2, 2),
  descendant_births: list(count, 2, 2), cohort_deaths: list(count, 2, 2),
  log_population_growth: list(orNull(number), 2, 2), relative_fitness_w: orNull(number), undefined_ratio_reason: orNull(text),
})

const imagination = object({
  world: whole(), tick,
  /** Compare it with the id that was asked: an unknown id is answered for another body. */
  organism_id: id,
  horizon: whole(1, 3), sandboxed: flag, best_action: list(number, 4, 4), predicted_s_hat: list(number, 16, 16),
})

const causal = object({
  world: whole(), tick, temperature_k: number, sea_level_m: number, par: number, dust_tau: number, sulfate_tau: number,
})

// ---------------------------------------------------------------- S2: line, fate, portrait

export const LINE_ENDS = ['founder', 'record_cut', 'vent_cell'] as const
export type LineEnd = typeof LINE_ENDS[number]

const step = ruled(object({
  /** 0 for the asked body, 1 for its parent. */
  step: count,
  id, birth_tick: tick, generation: count,
  /** The genes at birth; null when nobody knows them any more. */
  genome_hash: orNull(hex(16)), birth_genes: birthGenes,
  parent: orNull(id), second_parent: orNull(id),
  /** Every stored copy in which this ancestor stands for the line, newest first. */
  copies: list(object({
    tick, state: oneOf('awake', 'dormant'), cell,
    /** Null when dormant. */
    nodes: orNull(whole(1)),
    /** Whether `/api/portrait` has a body for this tick and id. */
    portrait: flag,
  })),
}), knownGenes)

const line = ruled(object({
  ...world, id, follow: oneOf('first', 'second'),
  /** The first tick of this world's record. */
  record_from_tick: tick,
  /** Steps from the asked body to the last recorded ancestor, over all pages. */
  steps_back: count,
  generation: count,
  births: object({ with_two_parents: count, total: count }),
  /** Null when no body is stored yet. */
  portraits_from_tick: orNull(tick),
  steps: list(step, 1),
  /** Give this as `from_step` for the next page; null on the last one. */
  next_step: orNull(count),
  /** Null until the last page. */
  end: orNull(object({
    kind: oneOf(...LINE_ENDS), id, tick, generation: count,
    /** How many single cells people placed; null when this is not a founder. */
    founders: orNull(whole(1)),
    /** The first ancestor that is not on record; null when the line really starts here. */
    missing_id: orNull(id),
  })),
}), (l) => {
  const gap = l.steps.findIndex((s, i) => i > 0 && s.step !== l.steps[i - 1].step + 1)
  if (gap >= 0) return `steps[${gap}] does not follow the step before it`
  const other = l.steps.findIndex((s, i) => i > 0 && s.id !== l.steps[i - 1].parent && s.id !== l.steps[i - 1].second_parent)
  if (other >= 0) return `steps[${other}] is not a parent of the step before it`
  if ((l.next_step === null) !== (l.end !== null)) return 'the last page, and only the last, has an end'
  return null
})

const fate = ruled(object({
  ...world, id, state: oneOf(...LIFE_STATES),
  birth_tick: tick, generation: count,
  /** The genes at birth; null when nobody knows them any more. */
  genome_hash: orNull(hex(16)), birth_genes: birthGenes,
  parent: orNull(id), second_parent: orNull(id),
  /** Where it is, or where it died; null when that was not recorded. */
  cell: orNull(cell),
  dormant_since_tick: orNull(tick),
  death,
  descendants,
  /** True when it is dead and no descendant is awake or dormant. */
  line_ended: flag,
}), (f) => {
  if ((f.state === 'dead') !== (f.death !== null)) return 'death must be filled for a dead body, and only then'
  if ((f.state === 'dormant') !== (f.dormant_since_tick !== null)) return 'dormant_since_tick must be filled for a dormant body, and only then'
  if (f.line_ended !== (f.state === 'dead' && f.descendants.living + f.descendants.dormant === 0)) return 'line_ended does not fit the counts'
  return knownGenes(f)
})

const portrait = ruled(object({
  ...world, id, state: oneOf('awake', 'dormant'), cell, generation: count,
  /** The genes it had in this copy, which a virus may have changed since its birth. */
  genome_hash: hex(16), birth_genes: birthGenes,
  pigment_nm: whole(), nodes: orNull(whole(1)),
  /** Null when dormant: there is no body to show. */
  body: orNull(body),
}), (p) => (p.state === 'awake') === (p.body !== null) ? null : 'a body must be there for an awake organism, and only then')

// ---------------------------------------------------------------- S3: status, about, series, since, shares, prepared

export const WORLD_STATES = ['running', 'paused', 'stopped'] as const

const status = object({
  ...world, name: text,
  kind: oneOf('main', 'copy', 'prepared'),
  state: oneOf(...WORLD_STATES),
  /** Why it stopped, in plain words; null while it runs or is paused. */
  stopped_reason: orNull(text),
  seed: whole(),
  started_utc: utc,
  /** First tick of the record. Not 0 when the world was continued from a stored state. */
  record_from_tick: tick,
  /** Single cells placed by people. Null for a prepared world. */
  founders: orNull(whole(1)),
  living: count, dormant: count,
  /** Since tick 0 of this world, also when the record starts later. */
  births: count, deaths: count, vent_cells: count,
  /** The most the computer can hold. */
  caps: object({ living: whole(1), dormant: whole(1) }),
  /** Measured over the last minute; null before the first minute, 0 when paused. */
  ticks_per_s: orNull(between(0, Infinity)),
  copy_every_ticks: whole(1), newest_copy_tick: orNull(tick), next_copy_tick: orNull(tick),
  /** Whether the people log answers. */
  log: oneOf('open', 'offline'),
  /** Whether the family record answers. */
  record: added(oneOf('open', 'offline'), 'open'),
})

/** What the page can open a method sheet for. figures.json on the server has one entry for each. */
export const FIGURE_KEYS = [
  'tick', 'ticks_per_s', 'living', 'dormant', 'births', 'deaths', 'founders', 'planet_diameter',
  'organism_nodes', 'organism_length', 'organism_birth_tick', 'organism_age', 'organism_generation',
  'organism_own_speed', 'organism_drift_speed', 'organism_depth', 'organism_biomass', 'organism_energy',
  'organism_viral_load', 'organism_tissue', 'organism_pigment', 'organism_gut_fill', 'organism_lowest_point',
  'organism_parents', 'organism_mirror_symmetry', 'organism_rotational_symmetry', 'organism_side_branches',
  'death_cause', 'descendants',
  'place_living', 'place_depth', 'place_visits', 'line_steps', 'births_two_parents',
  'temperature', 'sea_level', 'largest_family_share', 'families_left', 'survivors',
  'layer_age', 'layer_thickness', 'carbon_isotope', 'iridium', 'fossils',
  'eye_light', 'sound_level', 'prediction_error',
  'watch_own_distance', 'watch_water_distance', 'watch_rise', 'watch_counts', 'watch_limit',
  'speed_over_drift', 'steering_gain', 'positive_trials', 'bodies_tested', 'group_rule',
  'prediction_change', 'twin_range', 'twin_odds',
] as const
export type FigureKey = typeof FIGURE_KEYS[number]

const about = ruled(object({
  /** Null when the program was built where nobody could say. */
  engine_commit: orNull(hex(40)),
  /** True when the program was built from changed files. */
  engine_changed: flag,
  program_blake3: hex(64),
  engine_format: whole(1),
  physics: text,
  wire_version: whole(1),
  checks: object({
    passed: count, failed: count, open: count, gates_blake3: hex(64),
    /** The engine the checks ran on. Null when their report does not name it; then say so. */
    engine_commit: orNull(hex(40)),
    items: list(object({ gate: whole(1), name: text, standing: oneOf('pass', 'fail', 'open'), evidence: text })),
  }),
  scales: list(object({ key: text, label: text, value: number, unit: text, meaning: text })),
  limits: list(object({ key: text, label: text, value: number, unit: text, meaning: text })),
  figures: list(object({
    key: oneOf(...FIGURE_KEYS), label: text, unit: text,
    /** "What is counted." */
    counted: text,
    /** "What it does not mean." */
    not: text,
    computed: object({ file: text, function: text }),
    /** Name of an entry of `checks.items`; null: "No check covers this number yet." */
    check: orNull(text),
    /** Server address of the raw answer, with {world}, {tick}, {id} or {cell} to fill in. */
    source: text,
    limits: list(text), scales: list(text),
  })),
}), (a) => {
  const n = (s: string): number => a.checks.items.filter((c) => c.standing === s).length
  if (n('pass') !== a.checks.passed || n('fail') !== a.checks.failed || n('open') !== a.checks.open) return 'checks: the counts do not fit the items'
  for (const f of a.figures) {
    if (f.check !== null && !a.checks.items.some((c) => c.name === f.check)) return `figures: ${f.key} names a check that is not listed`
    for (const k of f.limits) if (!a.limits.some((l) => l.key === k)) return `figures: ${f.key} names an unknown limit ${k}`
    for (const k of f.scales) if (!a.scales.some((s) => s.key === k)) return `figures: ${f.key} names an unknown scale ${k}`
  }
  return null
})

const seriesRow = object({
  tick, living: count, dormant: count,
  /** In the ticks since the row before; null in the first row of a record. */
  births: orNull(count), deaths: orNull(count),
  /** Null in rows stored before the server recorded them. */
  nodes_max: orNull(whole()), nodes_median: orNull(number), largest_family_share: orNull(share),
  temperature_k: number, sea_level_m: orNull(number),
})
export type SeriesRow = Typed<typeof seriesRow>

export const EVENT_KINDS = ['impact', 'great_eruption', 'virus_released', 'less_light', 'field_probe'] as const
const event = object({ kind: oneOf(...EVENT_KINDS), tick, cell: orNull(cell), by_people: flag })

const series = ruled(object({
  ...world, record_from_tick: tick, every_ticks: whole(1), rows: list(seriesRow), next_from: orNull(tick),
  /** All events of the world, not only those of this page. */
  events: list(event),
}), (s) => rising(s.rows.map((r) => r.tick)) ? null : 'rows: ticks must rise')

const census = object({
  /** Everyone awake or dormant, exactly at that tick. */
  total: count,
  /** The three below are those of the newest series row that is not later. */
  row_tick: tick, living: count, dormant: count, nodes_median: orNull(number),
})
const since = ruled(object({
  ...world, from_tick: tick, born: count, died: count,
  /** Largest first; adds up to `died`. */
  causes: list(object({ cause: oneOf(...DEATH_CAUSES), count })),
  then: census, now: census,
  /** Of the `then.total` who were here: how many are still here or have a descendant here. Both parents count. */
  survivors: object({
    left: count,
    /** At most 256, largest first: the body, whether it is itself still here, and its descendants now. */
    lines: list(object({ id, itself: flag, now: count }), 0, 256),
  }),
  /** One for each id that was asked for, in that order. */
  followed: list(object({
    id, state: oneOf(...LIFE_STATES), changed: flag,
    /** "It woke between tick x and y": who is awake is looked at every 64 ticks. Null when it did not wake, or fell dormant again. */
    woke_between: added(orNull(ruled(list(tick, 2, 2), (t) => t[0] < t[1] ? null : 'the first tick must be the earlier one'))),
    death, descendants, line_ended: flag,
  }), 0, 16),
}), (s) => {
  if (s.causes.reduce((n, c) => n + c.count, 0) !== s.died) return 'causes: the counts do not add up to died'
  if (s.from_tick > s.tick) return 'from_tick is later than tick'
  if (s.then.total + s.born - s.died !== s.now.total) return 'then + born - died is not now'
  if (s.survivors.left > s.then.total) return 'survivors.left is more than were here'
  return null
})

const shares = ruled(object({
  ...world,
  /** The tick whose bodies are the ancestors. */
  base_tick: tick, base_count: count,
  /** Whether those are the cells people placed. */
  base_is_founders: flag,
  /** How many of them still have a living descendant, or live, by first parent. */
  base_left: count,
  /** The ancestors with the largest share over all stored ticks, largest first. */
  families: list(object({ id, founder_number: orNull(whole(1)) }), 0, 7),
  /** One share for each family, in the same order, and one for everybody else. */
  rows: list(object({ tick, living: count, shares: list(share, 0, 7), others: share })),
  next_from: orNull(tick),
}), (s) => {
  const bad = s.rows.findIndex((r) => r.shares.length !== s.families.length)
  if (bad >= 0) return `rows[${bad}]: expected ${s.families.length} shares, got ${s.rows[bad].shares.length}`
  const off = s.rows.findIndex((r) => r.living > 0 && Math.abs(r.shares.reduce((a, b) => a + b, r.others) - 1) > 0.001)
  if (off >= 0) return `rows[${off}]: the shares do not add up to 1`
  return rising(s.rows.map((r) => r.tick)) ? null : 'rows: ticks must rise'
})

const prepared = object({
  items: list(object({
    /** Also the name for `/api/qa/activate/{name}`. */
    name: text, label: text,
    /** The first sentence of the visit. */
    sentence: text,
    state: oneOf('ready', 'open', 'missing', 'old_format'),
    /** What is missing, in plain words; null when it can be opened. */
    missing: orNull(text),
    seed: orNull(whole()), tick: orNull(tick), certified: flag,
  })),
  open_world: orNull(whole()),
})

// ---------------------------------------------------------------- S4: the people log

export const LOG_KINDS = ['lot', 'look', 'watch', 'specimen', 'note', 'prediction', 'outcome', 'plan', 'result', 'test', 'correction'] as const
export type LogKind = typeof LOG_KINDS[number]

/**
 * What a person wrote. `none`: nothing. `waiting`: only the writer gets the words, others get null.
 * `hidden` and `deleted`: nobody gets them; the entry and its hash stay.
 */
const words = ruled(object({
  state: oneOf('none', 'waiting', 'shown', 'hidden', 'deleted'),
  name: orNull(text), text: orNull(text), signed: orNull(text),
}), (w) => {
  const any = w.name !== null || w.text !== null || w.signed !== null
  return any && w.state !== 'waiting' && w.state !== 'shown' ? `words cannot be there when they are ${w.state}` : null
})
export type Words = Typed<typeof words>

export const WATCH_ANSWERS = [
  'moved_by_itself', 'water_carried_it', 'did_not_move', 'could_not_tell', 'died', 'not_finished',
] as const
export type WatchAnswer = typeof WATCH_ANSWERS[number]

export const MEASURES = ['living', 'dormant', 'births', 'nodes_max', 'largest_family_share', 'swim_speed'] as const
export type Measure = typeof MEASURES[number]
export const DIRECTIONS = ['more', 'fewer', 'about_as_many'] as const
export type Direction = typeof DIRECTIONS[number]
export const CHANGES = ['less_light', 'impact', 'great_eruption', 'virus'] as const
export type Change = typeof CHANGES[number]
export const VERDICTS = ['no_effect_seen', 'hint', 'clear_difference'] as const

const looked = object({
  world_key: hex(16), cell,
  /** False when this visit had already looked here. */
  stored: flag,
  visits: count,
})
const looks = object({ ...world, log_began_utc: utc, visits: perCell(count) })
const placeLooks = object({ ...world, log_began_utc: utc, cell, visits: count, last_utc: orNull(utc) })

const watchCounts = object({
  moved_by_itself: count, water_carried_it: count, did_not_move: count, could_not_tell: count, died: count, not_finished: count,
})
export type WatchCounts = Typed<typeof watchCounts>
/** Only bodies that were drawn from all that were awake, each once. `watchLimit` holds for these and for no others. */
const countsByLot = added(watchCounts)

const watchOpened = object({
  /** Log entry, needed to send the answer. */
  seq: whole(1),
  /** "Watch {212}". */
  number: whole(1),
  world: whole(), world_key: hex(16),
  organism: id, cell, watch_ticks: whole(1),
  /** The watch must begin at or before this tick. */
  begin_by_tick: tick,
  /** The first tick whose way is measured, and so the least `from_tick`. Null when the body was not awake any more. */
  begin_from_tick: added(orNull(tick)),
  /**
   * Enough to repeat the choice once the day is over: see the document. `index` counts awake bodies by
   * rising id. The entry `secret_seq` of the log had the hash of the secret before anything was drawn.
   */
  draw: object({
    seq: whole(1), tick, value: hex(16), candidates: whole(1), index: count, cell: orNull(cell),
    secret_seq: added(whole(1)), secret_hash: added(hex(64)),
  }),
})

const watchAnswered = ruled(object({
  seq: whole(1), opened_seq: whole(1), number: whole(1), organism: id, from_tick: tick, to_tick: tick,
  answer: oneOf(...WATCH_ANSWERS),
  /** Null when it could not be measured, for example for a watch that was not finished. */
  measured: orNull(object({
    /** Length of the way by its own force, and of the way the water carried it. Both are level. */
    own_mm: between(0, Infinity), water_mm: between(0, Infinity),
    /** How much higher it ended; below zero it sank. In neither of the two above. */
    rose_mm: number,
    every_ticks: whole(1),
    /** Millimetres east, north and up from its start. */
    body_path_mm: list(vec3, 1), water_path_mm: list(vec3, 1),
  })),
  /** The person and the instrument say different things about "by itself" (1 mm is the border). Null when nothing was measured. */
  disagree: orNull(flag),
  /** It came more than 30 minutes after the watch was opened: stored, but its watch stays "not finished". */
  late: added(flag, false),
  counts: watchCounts,
  counts_by_lot: countsByLot,
}), (w) => {
  if (w.to_tick < w.from_tick) return 'to_tick is before from_tick'
  if (w.disagree === true && w.measured === null) return 'disagree needs a measurement'
  const m = w.measured
  return m && m.body_path_mm.length !== m.water_path_mm.length ? 'measured: the two paths have different lengths' : null
})

const watches = object({
  ...world, counts: watchCounts, counts_by_lot: countsByLot,
  days: list(object({ day_utc: day, counts: watchCounts, counts_by_lot: countsByLot })),
})

const kept = ruled(object({
  seq: whole(1), number: whole(1), world_key: hex(16), organism: id, tick, state: oneOf('awake', 'dormant'),
  /** The genes of now, which are the ones that were kept. */
  genome_hash: hex(16), digest: hex(64),
  /** Whether they are those of its birth. Null when nobody knows those any more. */
  genes_match: orNull(flag),
  /** A virus changed its genes at least once. */
  genes_changed_since_birth: added(flag),
  birth_genes: birthGenes, words,
}), (k) => k.genes_match === null && k.birth_genes !== 'unknown' ? 'genes_match is null only when the genes at birth are unknown' : null)

const specimenCard = object({
  number: whole(1), seq: whole(1), utc, world_key: hex(16),
  /** Whether that world still runs on this server. */
  world_runs: flag,
  tick, organism: id, cell, generation: count, genome_hash: hex(16), digest: hex(64), pigment_nm: whole(),
  words,
  body: orNull(body),
  /** Counted at the last stored copy; null before the first one after it was kept. */
  status: orNull(object({ state: oneOf(...LIFE_STATES), living: count, dormant: count, at_tick: tick, line_ended: flag })),
})
const specimens = object({ total: count, items: list(specimenCard), next_before: orNull(whole(1)) })

/** The download. Numbers that pass 2^53 are hex text. */
const specimen = object({
  format: oneOf('genesis specimen 1'),
  number: whole(1), seq: whole(1), utc, world_key: hex(16), seed: whole(),
  /** Null when the program was built where nobody could say. */
  engine_commit: orNull(hex(40)), engine_format: whole(1),
  tick, organism: id, parent: orNull(id), second_parent: orNull(id), birth_tick: tick, generation: count, cell,
  state: oneOf('awake', 'dormant'),
  genome_hash: hex(16), digest: hex(64),
  /** Null for a specimen that was kept before this was noted. */
  genes_changed_since_birth: added(flag),
  genome: object({
    pigment_nm: whole(), plan_horizon: whole(0, 3), self_tag: hex(16), surface_tags: list(hex(16), 3, 3),
    loci: list(object({
      innovation: whole(), weights: list(number, 8, 8), neural_cis: list(list(number, 8, 8), 2, 2), neural_flip_mask: whole(0, 65535),
    })),
  }),
  body: orNull(body),
  words,
})

const noted = object({ seq: whole(1), utc, words })

const entryHead = {
  seq: whole(1), utc, world_key: orNull(hex(16)), tick: orNull(tick), cell: orNull(cell), organism: orNull(id),
  /** Whether this browser wrote it. */
  mine: flag,
  words,
  text_hash: orNull(hex(64)), prev: hex(64), hash: hex(64),
}
const data = <S extends Shape>(shape: S) => ({ ...entryHead, data: object(shape) })
const entry = byKind('kind', {
  /** A new secret for the draws of a day: its hash. `ended` gives the secret of the day before, if there was one. */
  lot: data({
    day_utc: day, secret_hash: hex(64),
    ended: orNull(object({
      /** The entry that had its hash. */
      seq: whole(1), day_utc: day,
      /** Null when it was lost. Then nobody can check the draws of that day. */
      secret: orNull(hex(64)),
    })),
  }),
  look: data({}),
  /** An opened watch has null in what belongs to its answer, an answered one in what belongs to its draw. */
  watch: data({
    number: whole(1), stage: oneOf('opened', 'answered'), opened_seq: orNull(whole(1)), answer: orNull(oneOf(...WATCH_ANSWERS)),
    from_tick: orNull(tick), to_tick: orNull(tick), own_mm: orNull(number), water_mm: orNull(number), rose_mm: orNull(number),
    disagree: orNull(flag), late: added(orNull(flag)),
    /** BLAKE3 of the stored way. */
    track: added(orNull(hex(64))),
    candidates: added(orNull(whole(1))), drawn_in_cell: added(orNull(cell)), secret_seq: added(orNull(whole(1))),
    value: added(orNull(hex(16))), index: added(orNull(count)),
  }),
  specimen: data({ number: whole(1), genome_hash: hex(16), digest: hex(64) }),
  note: data({ about_seq: orNull(whole(1)) }),
  /** `direction` is null for other people until the outcome is known or the reader has sealed their own. */
  prediction: data({ measure: oneOf(...MEASURES), base_tick: tick, base_value: number, at_tick: tick, direction: orNull(oneOf(...DIRECTIONS)) }),
  outcome: data({
    measure: oneOf(...MEASURES), base_tick: tick, base_value: number, at_tick: tick, value: orNull(number),
    happened: orNull(oneOf(...DIRECTIONS)), expected_it: count, predictions: count,
    /** When the world ended first. */
    stopped_tick: orNull(tick),
  }),
  plan: data({
    change: oneOf(...CHANGES), from_tick: tick, run_ticks: whole(1), measure: oneOf(...MEASURES), direction: oneOf(...DIRECTIONS), dice_runs: count,
  }),
  result: data({ plan_seq: whole(1), verdict: orNull(oneOf(...VERDICTS)), stopped_tick: orNull(tick), stopped_reason: orNull(text) }),
  test: data({ test: text, speed_over_drift: orNull(number), steering_gain_mm: orNull(number), bodies: count, group_rule: whole(1, 4), reached_both: flag }),
  correction: data({ about_seq: orNull(whole(1)), text }),
})
export type Entry = Typed<typeof entry>

const log = object({
  log_began_utc: utc, total: count,
  /** Newest first. Looks are left out unless asked for by kind. */
  entries: list(entry),
  /** The looks of the days this page covers. */
  look_days: list(object({ day_utc: day, looks: count, places: count })),
  next_before: orNull(whole(1)),
})
const oneEntry = object({ entry })
const chain = ruled(object({
  entries: count, checked_utc: utc, holds: flag,
  first_bad_seq: orNull(whole(1)), newest_hash: hex(64),
  /** Draws of watches: repeated and right; of a day that is not over; of a day whose secret was lost. */
  draws: added(object({ checked: count, waiting: count, lost: count })),
}), (c) => c.holds === (c.first_bad_seq === null) ? null : 'first_bad_seq must be there when the chain does not hold, and only then')

const waiting = object({
  total: count, items: list(object({ seq: whole(1), utc, kind: oneOf(...LOG_KINDS), words })), next_before: orNull(whole(1)),
  /** To note down: only with an old hash can anybody show later that the end of the log was not cut off. */
  log: added(object({ entries: count, newest_hash: hex(64) })),
})
/** False: somebody read the log just then, so the words are gone from every answer but not yet from the disk. */
const cleared = added(orNull(flag))
const released = object({ seq: whole(1), state: oneOf('shown', 'hidden', 'deleted'), cleared })
const mine = object({ exported_utc: utc, entries: list(entry) })
const deletedWords = object({ deleted: count, cleared })

// ---------------------------------------------------------------- S5: the question, predictions

const swimTest = ruled(object({
  /** Name for `/api/test/{id}`. */
  id: text,
  seed: whole(), tick,
  /** Null for a world that no server here ran. */
  world_key: orNull(hex(16)),
  this_world: flag,
  /** Null when the stored score does not name it. */
  engine_commit: orNull(hex(40)),
  engine_format: orNull(whole(1)),
  /** Name of the physics settings. */
  profile: text,
  /** Chance that a newborn has a mutation, before ultraviolet light raises it. Null: the score does not name it. */
  mutation_rate: added(orNull(between(0, 1))),
  /** `own_settings` is the present way. The rest are older ones, side tests, or worlds that were changed. Never shown. */
  way: text,
  /** Null when no body could be tested. */
  speed_over_drift: orNull(between(0, Infinity)), steering_gain_mm: orNull(number),
  /** Of 8 directions, in how many the body came closer than its shuffled twin. Null when it was not tested so. */
  directions: orNull(object({ tested: whole(1), positive: count })),
  bodies: count,
  /** 1 is the strict rule. 2 to 4 are looser ones, used when fewer than 4 bodies fit. Null: the score does not name it. */
  group_rule: orNull(whole(1, 4)),
  /** Both numbers are above their bars in this one row. */
  reached_both: flag,
  /** Tested under the present physics and in the present way. Only such rows are "tested worlds" on the page. */
  counts_now: flag,
  not_counted: orNull(object({
    reason: oneOf('older_physics', 'older_way', 'variant', 'not_recorded'),
    text,
  })),
  /** The test this one repeats, if any. */
  repeat_of: orNull(text),
  has_paths: flag,
  /** The file the score was read from. */
  source: added(text),
}), (t) => {
  if (t.counts_now !== (t.not_counted === null)) return 'not_counted must say why when counts_now is false, and only then'
  if ((t.bodies === 0) !== (t.speed_over_drift === null)) return 'a value needs at least one tested body'
  if (t.directions && t.directions.positive > t.directions.tested) return 'directions: more positive than tested'
  return null
})
export type SwimTest = Typed<typeof swimTest>

const question = ruled(object({
  ...world,
  bars: object({
    speed_over_drift_above: number, steering_gain_mm_above: number, drift_mm_s: number,
    unchanged_since: day, gates_blake3: hex(64), way: text, way_changed_on: day,
  }),
  /** `not_tested_yet`: no score. `nobody_fits`: tested, and no body could take part. */
  here: object({
    state: oneOf('tested', 'not_tested_yet', 'nobody_fits', 'not_testable'),
    newest_test: orNull(text),
    /** Both null while this server does not test its own world. */
    next_test_tick: orNull(tick), every_ticks: orNull(whole(1)),
  }),
  /** Worlds, not tests: each seed counts once, by its rows with `counts_now`. */
  counted: object({
    worlds: count, passed: count,
    /** Test with the highest speed; null when none counts. */
    fastest: orNull(text),
  }),
  /** Worlds of older physics, by seed and physics, that reached both numbers in at least one test. */
  earlier_reached_both: count,
  /** Newest first. */
  tests: list(swimTest),
}), (q) => {
  const ids = new Set(q.tests.map((t) => t.id))
  for (const named of [q.here.newest_test, q.counted.fastest]) if (named !== null && !ids.has(named)) return `test ${named} is not in the list`
  const passed = new Set(q.tests.filter((t) => t.counts_now && t.reached_both && t.repeat_of === null).map((t) => t.seed)).size
  return passed === q.counted.passed ? null : `counted.passed is ${q.counted.passed}, but ${passed} counted worlds reached both`
})

const pointMm = list(number, 2, 2)
const testPaths = object({
  id: text, seed: whole(), tick, organism: id, every_ticks: whole(1),
  /** Millimetres from the start, seen from above. */
  food_mm: pointMm,
  own_senses: object({ path_mm: list(pointMm, 1), closer_mm: number }),
  shuffled: object({ path_mm: list(pointMm, 1), closer_mm: number }),
})

const others = object({ more: count, fewer: count, about_as_many: count })
const outcome = object({
  /** `cannot_be_answered`: the world stopped first. */
  state: oneOf('answered', 'cannot_be_answered'),
  seq: whole(1), value: orNull(number), happened: orNull(oneOf(...DIRECTIONS)), stopped_tick: orNull(tick),
  expected_it: count, predictions: count,
})
const predictions = object({
  ...world,
  choices: list(object({
    measure: oneOf(...MEASURES),
    /** What "than now" is compared with: the newest stored value at a copy. Null when there is none. */
    base_tick: orNull(tick), base_value: orNull(number),
    at_tick: tick, closes_at_tick: tick, open: flag,
  })),
  sealed: list(object({
    seq: whole(1), measure: oneOf(...MEASURES), base_tick: tick, base_value: number, at_tick: tick, mine: flag,
    direction: orNull(oneOf(...DIRECTIONS)),
    /** Null until this browser has sealed its own, or the tick is reached. */
    others: orNull(others),
    outcome: orNull(outcome),
  })),
  next_before: orNull(whole(1)),
})
const sealed = object({
  seq: whole(1), utc, measure: oneOf(...MEASURES), base_tick: tick, base_value: number, at_tick: tick,
  direction: oneOf(...DIRECTIONS), others,
})

// ---------------------------------------------------------------- S6: twin experiments

const planChoices = object({
  ...world,
  /** Stored copies a run can start from, newest first. `touched_tick`: a field probe after it, so no untouched run. */
  copies: list(object({ tick, touched_tick: orNull(tick) })),
  changes: list(object({ change: oneOf(...CHANGES), text, at_start: flag })),
  measures: list(oneOf(...MEASURES)),
  run_ticks: list(whole(1), 1), dice_runs: list(whole(1), 1),
  /** Speed of the last run; null before the first. */
  ticks_per_s: orNull(number),
  plans_waiting: count, queue_limit: whole(1),
  /** Why no run goes on now; null when one could. */
  held: orNull(oneOf('worlds_full', 'main_world_slow')),
})

export const PLAN_STATES = ['waiting', 'running', 'held', 'done', 'stopped'] as const
const plan = ruled(object({
  seq: whole(1), utc, mine: flag, world_key: hex(16),
  change: oneOf(...CHANGES), from_tick: tick, run_ticks: whole(1), measure: oneOf(...MEASURES), direction: oneOf(...DIRECTIONS),
  dice_runs: whole(1),
  /** Runs still to be computed; runs shared with other plans are not counted. */
  runs_needed: count,
  state: oneOf(...PLAN_STATES),
  held: orNull(oneOf('worlds_full', 'main_world_slow', 'main_world_behind')),
  /** Plans before this one; null once it runs. */
  before: orNull(count),
  ticks_done: count, ticks_total: whole(1),
  estimate_s: orNull(count),
  result_seq: orNull(whole(1)),
}), (p) => {
  if ((p.state === 'held') !== (p.held !== null)) return 'held must say why when the plan is held, and only then'
  if ((p.state === 'done' || p.state === 'stopped') !== (p.result_seq !== null)) return 'result_seq belongs to a finished plan, and only to one'
  return p.ticks_done <= p.ticks_total ? null : 'more ticks done than there are'
})
const plans = object({ total: count, items: list(plan), next_before: orNull(whole(1)) })
const onePlan = object({ plan })

const curve = list(orNull(number))
const result = ruled(object({
  seq: whole(1), plan_seq: whole(1), utc, world_key: hex(16), state: oneOf('complete', 'stopped'),
  measure: oneOf(...MEASURES), change: oneOf(...CHANGES), from_tick: tick,
  /** Every curve has one value for each of these ticks, so only equal ticks are ever compared. */
  ticks: list(tick, 1), untouched: curve, changed: curve, dice: list(curve),
  /** Null when a run was stopped. */
  compare: orNull(object({
    at_tick: tick, untouched: number, changed: number,
    /** Range of the untouched run and the runs with other dice. */
    low: number, high: number,
    /** How many runs that range is made of. The odds of luck alone are 2 in k + 1. */
    k: whole(2), outside: flag, verdict: oneOf(...VERDICTS),
    expected: oneOf(...DIRECTIONS), happened: oneOf(...DIRECTIONS),
  })),
  /** "Looked at afterwards": the other measures at the same tick. */
  afterwards: list(object({ measure: oneOf(...MEASURES), untouched: number, changed: number, low: number, high: number })),
  /** Ticks for which `/api/result/{seq}/timeline/{tick}` has both planets. */
  globe_ticks: list(tick),
  stopped: orNull(object({ run: oneOf('changed', 'dice'), tick, reason: text })),
}), (r) => {
  const curves: [string, unknown[]][] = [['untouched', r.untouched], ['changed', r.changed], ...r.dice.map((d, i): [string, unknown[]] => [`dice[${i}]`, d])]
  for (const [name, values] of curves) if (values.length !== r.ticks.length) return `${name}: ${values.length} values for ${r.ticks.length} ticks`
  if (!rising(r.ticks)) return 'ticks must rise'
  if ((r.state === 'complete') !== (r.compare !== null)) return 'compare belongs to a complete result, and only to one'
  if ((r.state === 'stopped') !== (r.stopped !== null)) return 'stopped must say why, and only then'
  if (r.compare && r.compare.verdict !== verdict(r.compare.k, r.compare.outside)) return 'compare: the verdict does not follow from k and outside'
  return null
})

/** The only rule for the headline of a result. */
export const verdict = (k: number, outside: boolean): typeof VERDICTS[number] =>
  !outside ? 'no_effect_seen' : k >= 19 ? 'clear_difference' : 'hint'

// ---------------------------------------------------------------- the table

/** Every address that answers with JSON, and the check of its answer. */
export const ANSWERS = {
  'GET /api/health': health,
  'GET /api/cells/{world}': cells,
  'GET /api/organisms/{world}': organisms,
  'GET /api/organism/{world}/{id}': organism,
  'GET /api/timeline/{world}/{tick}': globeFrame,
  'GET /api/drill/{world}/{tick}/{cell}': drill,
  'GET /api/qa/checkpoints': checkpoints,
  'POST /api/qa/activate/{name}': activated,
  'POST /api/lab/imagination': imagination,
  'POST /api/microscopy/confocal': confocal,
  'GET /api/history/{world}/{tick}': history,
  'GET /api/globe/{world}/{tick}': globe,
  'GET /api/site/{world}/{tick}/{cell}': site,
  'GET /api/phylogeny/{world}': phylogeny,
  'GET /api/slowmo/{world}/{tick}': slowmo,
  'GET /api/lab/ancestry': ancestry,
  'GET /api/lab/causal': causal,
  'POST /api/forks': madeWorld,
  'POST /api/worlds': madeWorld,
  'POST /api/probe': probed,

  'GET /api/line/{world}/{id}': line,
  'GET /api/fate/{world}/{id}': fate,
  'GET /api/portrait/{world}/{tick}/{id}': portrait,

  'GET /api/status/{world}': status,
  'GET /api/about': about,
  'GET /api/series/{world}': series,
  'GET /api/since/{world}': since,
  'GET /api/shares/{world}': shares,
  'GET /api/prepared': prepared,

  'POST /api/looks': looked,
  'GET /api/looks/{world}': looks,
  'GET /api/looks/{world}/{cell}': placeLooks,
  'POST /api/watches': watchOpened,
  'POST /api/watch/{seq}/answer': watchAnswered,
  'GET /api/watches/{world}': watches,
  'POST /api/specimens': kept,
  'GET /api/specimens': specimens,
  'GET /api/specimen/{number}': specimen,
  'POST /api/notes': noted,
  'GET /api/log': log,
  'GET /api/entry/{seq}': oneEntry,
  'GET /api/log/check': chain,
  'GET /api/mine': mine,
  'POST /api/mine/delete_words': deletedWords,
  'GET /api/owner/waiting': waiting,
  'POST /api/owner/words': released,

  'GET /api/question/{world}': question,
  'GET /api/test/{id}': testPaths,
  'GET /api/predictions/{world}': predictions,
  'POST /api/predictions': sealed,

  'GET /api/plan_choices/{world}': planChoices,
  'GET /api/plans/{world}': plans,
  'POST /api/plans': onePlan,
  'GET /api/plan/{seq}': onePlan,
  'GET /api/result/{seq}': result,
  'GET /api/result/{seq}/timeline/{tick}': globeFrame,
} as const
export type Address = keyof typeof ANSWERS
export type Answer<A extends Address> = Typed<typeof ANSWERS[A]>

/** What the page sends. Every request that writes to the log names the world twice: number and key. */
const here = { world: whole(), world_key: hex(16) }
/**
 * 32 random digits, made for one entry and kept until there is an answer. The same key and the same
 * `request_id` get the first answer again and store nothing twice.
 */
const once = { request_id: hex(32) }
const upTo = (most: number): Check<string> => (v, at) => {
  const s = text(v, at)
  return [...s].length <= most ? s : refuse(at, `at most ${most} characters`, s)
}
export const REQUESTS = {
  'POST /api/lab/imagination': object({ world: whole(), organism_id: id, action_plan: list(list(number, 4, 4), 1, 32) }),
  'POST /api/microscopy/confocal': object({ world: whole(), host_id: id, probe_a: text, probe_b: text }),
  'POST /api/qa/activate/{name}': object({ paused: flag }),
  'POST /api/probe': object({ world: whole(), cell, kind: oneOf('nutrient-pulse', 'acoustic-pulse', 'thermal-pulse'), magnitude: number }),
  /** `visit`: random, made once for each page load, never stored with the browser key. */
  'POST /api/looks': object({ ...here, visit: hex(16), cell }),
  /** `cell`: choose among the bodies of one place; null for the whole planet. */
  'POST /api/watches': object({ ...once, ...here, cell: orNull(cell) }),
  /** `to_tick` is null unless the body died or the watch was left. Both ticks are null when it was left before it began. */
  'POST /api/watch/{seq}/answer': object({ ...once, answer: oneOf(...WATCH_ANSWERS), from_tick: orNull(tick), to_tick: orNull(tick), text: upTo(WORDS_MAX) }),
  'POST /api/specimens': object({ ...once, ...here, organism: id, name: upTo(NAME_MAX), text: upTo(WORDS_MAX), signed: upTo(NAME_MAX) }),
  'POST /api/notes': object({
    ...once, ...here, tick: orNull(tick), cell: orNull(cell), organism: orNull(id), about_seq: orNull(whole(1)),
    text: upTo(WORDS_MAX), signed: upTo(NAME_MAX),
  }),
  'POST /api/owner/words': object({ seq: whole(1), action: oneOf('show', 'hide', 'delete') }),
  'POST /api/predictions': object({
    ...once, ...here, measure: oneOf(...MEASURES), at_tick: tick, direction: oneOf(...DIRECTIONS), text: upTo(WORDS_MAX), signed: upTo(NAME_MAX),
  }),
  'POST /api/plans': object({
    ...once, ...here, change: oneOf(...CHANGES), from_tick: tick, run_ticks: whole(1), measure: oneOf(...MEASURES), direction: oneOf(...DIRECTIONS),
    dice_runs: whole(1),
  }),
} as const satisfies Partial<Record<Address, Check<unknown>>>
export type Request<A extends keyof typeof REQUESTS> = Typed<typeof REQUESTS[A]>
/** Requests with a `request_id`. A look has none: its `visit` does the same, and nothing may tie it to a person. */
export const STORED_ONCE = [
  'POST /api/watches', 'POST /api/watch/{seq}/answer', 'POST /api/specimens', 'POST /api/notes', 'POST /api/predictions', 'POST /api/plans',
] as const satisfies readonly (keyof typeof REQUESTS)[]

export const parse = <A extends Address>(address: A, json: unknown): Parsed<Answer<A>> =>
  run(ANSWERS[address] as Check<Answer<A>>, json)

export const parseRefusal = (json: unknown): Parsed<{ error: Refusal }> => run(refusal, json)

/** The path of an address with its {words} filled in, relative to the page, and its query. */
export function pathOf(address: Address, words: Record<string, string | number> = {}, query: Record<string, string | number | null> = {}): string {
  const path = address.slice(address.indexOf('/') + 1).replace(/\{(\w+)\}/g, (_, k: string) => {
    const v = words[k]
    if (v === undefined) throw new Error(`${address} needs ${k}`)
    return encodeURIComponent(v)
  })
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(query)) if (v !== null) q.set(k, String(v))
  return q.size > 0 ? `${path}?${q}` : path
}

// ---------------------------------------------------------------- small rules the sheets share

/**
 * 95 % limit for the share of bodies that move by themselves when none of `n` watches saw one. It holds
 * only for bodies drawn from all that were awake, so `n` must come from `counts_by_lot`, never from `counts`.
 */
export const watchLimit = (n: number): number => 1 - 0.05 ** (1 / n)

/** For a body from before the record whose genes a virus had changed by then. */
export const GENES_UNKNOWN = 'A virus changed its genes before the record began, so the genes at birth are not known.'

/** What the page says about the genes of a body that was kept. */
export function geneWords(k: { genes_match: boolean | null; genes_changed_since_birth: boolean | null }): string {
  if (k.genes_match === null) return GENES_UNKNOWN
  if (!k.genes_match) return 'A virus changed its genes since its birth. These are the genes it has now.'
  return `Genes checked against its birth record.${k.genes_changed_since_birth ? ' A virus had changed them, and they are again those of its birth.' : ''}`
}

/** Watches that count for "In {0} of {212}": answered, and the person could tell. */
export const watchesThatTell = (c: WatchCounts): number => c.moved_by_itself + c.water_carried_it + c.did_not_move

/** Within 5 % of the base is "about as many". */
export function directionOf(base: number, value: number): Direction {
  if (Math.abs(value - base) <= 0.05 * Math.abs(base)) return 'about_as_many'
  return value > base ? 'more' : 'fewer'
}

/** "Little changed. That is a result too." Never said about one and the same row. */
export function littleChanged(then: Typed<typeof census>, now: Typed<typeof census>): boolean {
  const near = (a: number | null, b: number | null): boolean => a !== null && b !== null && Math.abs(b - a) < 0.05 * a
  return now.row_tick > then.row_tick && near(then.living, now.living) && near(then.dormant, now.dormant) && near(then.nodes_median, now.nodes_median)
}

/** Within 0.1 % of what the computer can hold. */
export const atCap = (value: number, cap: number): boolean => value >= 0.999 * cap

/** What the card and the line say about a body that is not awake; empty while it is. */
export function fateWords(f: Answer<'GET /api/fate/{world}/{id}'>): string[] {
  if (f.state === 'awake') return []
  if (f.state === 'dormant') return ['It is dormant. It has the same number and may wake.']
  const n = (v: number): string => v.toLocaleString('en')
  const d = f.descendants
  const died = f.death === null || f.death.tick === null
    ? 'It died before deaths were recorded.'
    : `It died at tick ${n(f.death.tick)}: ${CAUSE_WORDS[f.death.cause]}.`
  const left = f.line_ended
    ? `Its line has ended. No descendant, awake or dormant, was left at tick ${n(d.at_tick)}.`
    : `It left ${n(d.living)} living and ${n(d.dormant)} dormant descendants.`
  return [died, left]
}

/** The gene hash of a fossil in the form every other answer uses. */
export const fossilHash = (bytes: number[]): string =>
  bytes.toReversed().map((b) => b.toString(16).padStart(2, '0')).join('')
