/** Bounds-checked little-endian reader. Every overrun, non-finite float or leftover byte throws. */
export class WireError extends Error {}

export class Reader {
  private p: number
  private readonly view: DataView
  private readonly end: number

  constructor(view: DataView, start = 0) {
    this.view = view
    this.p = start
    this.end = view.byteLength
  }

  private take(n: number): number {
    const at = this.p
    if (at + n > this.end) throw new WireError('truncated')
    this.p = at + n
    return at
  }

  u8(): number { return this.view.getUint8(this.take(1)) }
  i8(): number { return this.view.getInt8(this.take(1)) }
  u16(): number { return this.view.getUint16(this.take(2), true) }
  i16(): number { return this.view.getInt16(this.take(2), true) }
  u32(): number { return this.view.getUint32(this.take(4), true) }
  i32(): number { return this.view.getInt32(this.take(4), true) }
  u64(): bigint { return this.view.getBigUint64(this.take(8), true) }

  f32(): number {
    const v = this.view.getFloat32(this.take(4), true)
    if (!Number.isFinite(v)) throw new WireError('nonfinite f32')
    return v
  }

  f64(): number {
    const v = this.view.getFloat64(this.take(8), true)
    if (!Number.isFinite(v)) throw new WireError('nonfinite f64')
    return v
  }

  many<T>(n: number, read: () => T): T[] {
    const out: T[] = []
    for (let i = 0; i < n; i++) out.push(read())
    return out
  }

  finish(): void {
    if (this.p !== this.end) throw new WireError('trailing bytes')
  }
}
