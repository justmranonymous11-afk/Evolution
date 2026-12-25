/** What a sheet shows while its source has not answered, and when it does not. */
import { make } from '../hud/dom'
import { REFUSALS } from '../net/contract'
import type { Got } from '../net/records'

/** One quiet line, read out once. No spinner: nothing here says how long it takes. */
export const waiting = (text = 'Waiting for the server record'): HTMLElement =>
  make('p', { class: 'state', role: 'status' }, text)

/** A plain sentence about nothing to show. */
export const empty = (text: string): HTMLElement => make('p', { class: 'state' }, text)

/** A source that failed, with a way to ask again. `again` null: asking again would change nothing. */
export function failed(text: string, again: (() => void) | null): HTMLElement {
  const box = make('div', { class: 'state failed', role: 'status' }, make('p', {}, text))
  if (again) {
    const b = make('button', { type: 'button', class: 'act' }, 'Retry')
    b.addEventListener('click', again)
    box.append(b)
  }
  return box
}

type NoAnswer = Exclude<Got<unknown>, { state: 'answered' }>

/**
 * The sentence for a source that did not answer. A refusal has its own; for the rest the sheet gives
 * the one the plan names, which is the same whether the server is away or does not have the address.
 */
export const whyNot = (got: NoAnswer, offline: string): string =>
  got.state === 'refused' ? got.refusal.text : offline

/** After an answer that was lost on the way the server may have stored what was sent all the same. */
export const UNSURE = 'No answer came. It may or may not be stored.'
/** Only a refusal, or a server without the address, says that nothing was stored. */
export const maybeStored = (got: NoAnswer): boolean => got.state === 'offline' || got.state === 'unreadable'
/** The sentence for something that a person sent. */
export const whyNotStored = (got: NoAnswer): string => maybeStored(got) ? UNSURE : whyNot(got, REFUSALS.log_offline.text)

/** Some refusals stay the same however often one asks, such as a body that is not in the record. */
export const mayChange = (got: NoAnswer): boolean =>
  got.state !== 'refused' || got.refusal.code === 'offline' || got.refusal.text_key === 'try_again'

/** The state of a sheet whose source did not answer. */
export const noAnswer = (got: NoAnswer, offline: string, again: () => void): HTMLElement =>
  failed(whyNot(got, offline), mayChange(got) ? again : null)

export const LOG_AWAY = 'The log does not answer.'
/** Nobody wanted to store anything here, so nothing is said about it. */
export const whyUnread = (got: NoAnswer): string => got.state === 'refused' && got.refusal.text_key !== 'log_offline' ? got.refusal.text : LOG_AWAY
/** The log, when it is only read. */
export const unread = (got: NoAnswer, again: () => void): HTMLElement => failed(whyUnread(got), mayChange(got) ? again : null)
