/** A number that can be asked how it was measured: a button that opens the method sheet (plan, section 8). */
import { make } from '../hud/dom'
import type { FigureKey } from '../net/contract'
import { figureAttributes } from './host'

/** What each number is called in its accessible name and as the heading of its method sheet. */
export const FIGURE_LABELS: Record<FigureKey, string> = {
  tick: 'Tick',
  ticks_per_s: 'Ticks per second',
  living: 'Living',
  dormant: 'Dormant',
  births: 'Births',
  deaths: 'Deaths',
  founders: 'Single cells placed by people',
  planet_diameter: 'Planet diameter',
  organism_nodes: 'Parts',
  organism_length: 'Length',
  organism_birth_tick: 'Tick of birth',
  organism_age: 'Age',
  organism_generation: 'Generation',
  organism_own_speed: 'Own speed',
  organism_drift_speed: 'Speed with the water',
  organism_depth: 'Depth',
  organism_biomass: 'Body carbon',
  organism_energy: 'Energy',
  organism_viral_load: 'Viruses',
  organism_tissue: 'Tissue',
  organism_pigment: 'Pigment',
  death_cause: 'Cause of death',
  descendants: 'Descendants',
  place_living: 'Bodies in this place',
  place_depth: 'Depth of this place',
  place_visits: 'Visits to this place',
  line_steps: 'Steps back',
  births_two_parents: 'Births with two parents',
  temperature: 'Temperature',
  sea_level: 'Sea level',
  largest_family_share: 'Share of the largest family',
  families_left: 'Families left',
  survivors: 'Lines that remain',
  layer_age: 'Age of a layer',
  layer_thickness: 'Thickness of a layer',
  carbon_isotope: 'Carbon isotopes',
  iridium: 'Iridium',
  fossils: 'Fossils',
  eye_light: 'Light',
  sound_level: 'Sound',
  prediction_error: 'Prediction error',
  watch_own_distance: 'Way by its own force',
  watch_water_distance: 'Way with the water',
  watch_counts: 'Watches',
  watch_limit: 'Limit from the watches',
  speed_over_drift: 'Speed in multiples of drift',
  steering_gain: 'Steering gain',
  positive_trials: 'Directions that steer to food',
  bodies_tested: 'Bodies tested',
  group_rule: 'Rule for the group',
  prediction_change: 'What was predicted',
  twin_range: 'Range of the other runs',
  twin_odds: 'Odds of luck alone',
}

/** What a number is about, for the address of its raw answer. */
export interface Subject {
  id?: number
  cell?: number
}

/**
 * The sheet gets only what `figureAttributes` carries, which names no body. Until the contract does,
 * the subject is kept here by exactly those attributes.
 */
const subjects = new Map<string, Subject>()
const MOST_SUBJECTS = 2000
const keyOf = (figure: FigureKey, label: string, value: string, tick: number | null): string =>
  JSON.stringify([figure, label, value, tick])

export const subjectOf = (a: { figure: FigureKey; label: string; value: string; tick: number | null }): Subject | null =>
  subjects.get(keyOf(a.figure, a.label, a.value, a.tick)) ?? null

export interface FigureOptions {
  /** Instead of the usual name, for example "Parts of organism 41,207". */
  label?: string
  about?: Subject
}

/** `value` is the text of the button, with its unit when it has one. */
export function figure(key: FigureKey, value: string, tick: number | null, options: FigureOptions = {}): HTMLButtonElement {
  const label = options.label ?? FIGURE_LABELS[key]
  if (options.about) {
    if (subjects.size >= MOST_SUBJECTS) subjects.clear()
    subjects.set(keyOf(key, label, value, tick), options.about)
  }
  return make('button', { ...figureAttributes(key, label, value, tick), class: 'figure' }, value)
}
