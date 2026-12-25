/** Takes the interface away while nobody uses it, and brings it back at the first sign of a person. */
const AWAY_MS = 6000

export class Fade {
  private readonly root: HTMLElement
  /** Whether it may go now. */
  private readonly may: () => boolean
  private lastInput = performance.now()
  private byKeyboard = false
  private gone = false

  constructor(root: HTMLElement, may: () => boolean) {
    this.root = root
    this.may = may
    const seen = (byKeyboard: boolean) => (): void => {
      this.byKeyboard = byKeyboard
      this.touch()
    }
    for (const kind of ['pointermove', 'pointerdown', 'wheel', 'touchstart']) {
      addEventListener(kind, seen(false), { capture: true, passive: true })
    }
    addEventListener('keydown', seen(true), true)
    addEventListener('focusin', () => this.touch(), true)
  }

  touch(): void {
    this.lastInput = performance.now()
    this.set(false)
  }

  /** Call a few times a second. */
  update(now: number): void {
    if (!this.may() || this.byKeyboard) this.set(false)
    else if (now - this.lastInput > AWAY_MS) this.set(true)
  }

  private set(gone: boolean): void {
    if (gone === this.gone) return
    this.gone = gone
    this.root.classList.toggle('away', gone)
  }
}
