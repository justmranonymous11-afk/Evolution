/** One sentence at a time over the picture, also read out by screen readers. */
import { find, setText } from './dom'

const IN_MS = 400
const OUT_MS = 250

/** Long enough to read: 2.2 s and 0.28 s for each word. */
export const readingMs = (sentence: string): number => 2200 + 280 * sentence.trim().split(/\s+/).length

export class Narration {
  private readonly box = find('narration')
  private readonly line = find('sentence')
  private readonly spoken = find('spoken')
  private timers: number[] = []
  /** The sentence on screen, or null. */
  now: string | null = null
  /** A sentence is waiting for the one before to fade. */
  waiting = false

  /** Show `sentence` after the one before has faded. It leaves after its reading time unless `stay`. */
  say(sentence: string, stay = false): void {
    this.stop()
    const show = (): void => {
      this.now = sentence
      this.waiting = false
      setText(this.line, sentence)
      this.box.classList.add('shown')
      // The same words again would not be read out, so the region is emptied first.
      if (this.spoken.textContent === sentence) this.spoken.textContent = ''
      setText(this.spoken, sentence)
      if (!stay) this.after(IN_MS + readingMs(sentence), () => this.hide())
    }
    if (this.now === null) show()
    else {
      this.hide()
      this.waiting = true
      this.after(OUT_MS, show)
    }
  }

  /** Read out without showing, for what the picture already shows. */
  speak(sentence: string): void {
    setText(this.spoken, sentence)
  }

  clear(): void {
    this.stop()
    this.hide()
    setText(this.spoken, '')
  }

  private hide(): void {
    this.now = null
    this.box.classList.remove('shown')
  }

  private stop(): void {
    for (const t of this.timers) clearTimeout(t)
    this.timers = []
    this.waiting = false
  }

  private after(ms: number, run: () => void): void {
    this.timers.push(window.setTimeout(run, ms))
  }
}
