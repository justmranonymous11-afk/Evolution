/** The newest tick that the server really gave. It never goes back while the world stays the same. */
export class NewestTick {
  value = 0
  private key: string | null = null
  /** The last tick of each source: each of them only goes up while it speaks of the same world. */
  private readonly last = new Map<string, number>()

  /**
   * `source` gave this tick, with the key of its world when it knows it. True when it is another world
   * than before: everything that the sources said until then was about the old one.
   */
  take(source: string, tick: number, key: string | null = null): boolean {
    const another = tick < (this.last.get(source) ?? 0) || (key !== null && this.key !== null && key !== this.key)
    if (another) {
      this.last.clear()
      this.value = 0
      this.key = null
    }
    if (key !== null) this.key = key
    this.last.set(source, tick)
    this.value = Math.max(this.value, Math.floor(tick))
    return another
  }
}
