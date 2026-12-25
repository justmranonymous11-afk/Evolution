/** Everything a person wrote looks the same everywhere: italic, amber, and named as a person's words. */
import { make } from '../hud/dom'
import type { Words } from '../net/contract'

export const BY = 'Note by a person'
export const WAITING = 'Waiting for the owner to read it. It is stored.'

/** What stands in place of words that nobody gets any more. */
const TAKEN: Partial<Record<Words['state'], string>> = {
  hidden: 'The words of this entry were hidden by the owner. The entry stays.',
  deleted: 'The words of this entry were deleted. The entry stays.',
}

/**
 * The words of an entry, or null when there is nothing to show: nobody wrote any, or they wait for the
 * owner and somebody else wrote them.
 */
export function personWords(w: Words, options: { name?: boolean } = {}): HTMLElement | null {
  const taken = TAKEN[w.state]
  if (taken) return make('p', { class: 'quiet' }, taken)
  const name = options.name === false ? null : w.name
  if (name === null && w.text === null && w.signed === null) return null
  return make('div', { class: 'person' },
    make('p', { class: 'person-by' }, BY, w.signed === null ? ', unsigned' : ', signed ', ...(w.signed === null ? [] : [make('i', {}, w.signed)])),
    ...(name === null ? [] : [make('p', { class: 'person-name' }, name)]),
    ...(w.text === null ? [] : [make('p', { class: 'person-text' }, w.text)]),
    ...(w.state === 'waiting' ? [make('p', { class: 'person-state' }, WAITING)] : []),
  )
}

export interface Field {
  root: HTMLElement
  input: HTMLInputElement | HTMLTextAreaElement
}

let fields = 0

/** A field for a person's words; `most` characters. Line breaks become spaces in the log, so Enter may do something else. */
export function wordField(label: string, most: number, lines: number, hint: string | null = null, enter: (() => void) | null = null): Field {
  const id = `words-${++fields}`
  const input = lines > 1 ? make('textarea', { rows: String(lines) }) : make('input', { type: 'text' })
  input.id = id
  input.maxLength = most
  input.autocomplete = 'off'
  const note = make('span', { class: 'field-note', id: `${id}-note` }, hint ?? '')
  input.setAttribute('aria-describedby', note.id)
  input.addEventListener('input', () => {
    const left = most - input.value.length
    note.textContent = left <= most / 4 ? `${left} characters left` : hint ?? ''
  })
  input.addEventListener('keydown', (e) => {
    if (!enter || !(e instanceof KeyboardEvent) || e.key !== 'Enter' || e.isComposing) return
    e.preventDefault()
    enter()
  })
  return { root: make('div', { class: 'field' }, make('label', { for: id }, label), input, note), input }
}
