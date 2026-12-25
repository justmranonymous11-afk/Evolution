import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

// ---------- GNS2 v1 (scalar frames) ----------
type Frame = { channel: number; world: number; tick: bigint; samples: [number, number][] }
function decodeGns2(b: Buffer): Frame {
  if (b.length < 24 || b.toString('ascii', 0, 4) !== 'GNS2' || b[4] !== 1 || b[5] < 1 || b[5] > 7 || b.readUInt16LE(6) !== 0) {
    throw Error('gns2 header')
  }
  const count = b.readUInt32LE(20)
  if (count > 4096 || b.length !== 24 + 12 * count) throw Error('gns2 size')
  const samples: [number, number][] = []
  for (let p = 24; p < b.length; p += 12) {
    const value = b.readDoubleLE(p + 4)
    if (!Number.isFinite(value)) throw Error('gns2 value')
    samples.push([b.readUInt32LE(p), value])
  }
  return { channel: b[5], world: b.readUInt32LE(8), tick: b.readBigUInt64LE(12), samples }
}
function encodeGns2(f: Frame): Buffer {
  const b = Buffer.alloc(24 + 12 * f.samples.length)
  b.write('GNS2')
  b[4] = 1
  b[5] = f.channel
  b.writeUInt32LE(f.world, 8)
  b.writeBigUInt64LE(f.tick, 12)
  b.writeUInt32LE(f.samples.length, 20)
  f.samples.forEach(([id, v], i) => {
    b.writeUInt32LE(id, 24 + 12 * i)
    b.writeDoubleLE(v, 28 + 12 * i)
  })
  return b
}

for (const name of ['orbital', 'empty']) {
  const b = readFileSync(new URL(name + '.bin', import.meta.url))
  const f = decodeGns2(b)
  assert.equal(f.tick, name === 'orbital' ? 2n ** 54n + 3n : 0n)
  assert.deepEqual(encodeGns2(f), b)
  assert.throws(() => decodeGns2(Buffer.concat([b, Buffer.alloc(1)])))
}

// ---------- GNS3 v2, and v3 of the macro channel (structured packets, all 7 channels) ----------
class BinReader {
  p = 0
  b: Buffer
  constructor(b: Buffer) {
    this.b = b
  }
  take(n: number): number {
    if (this.p + n > this.b.length) throw Error('truncated')
    const cur = this.p
    this.p += n
    return cur
  }
  u8() { return this.b[this.take(1)] }
  i8() { return this.b.readInt8(this.take(1)) }
  u16() { return this.b.readUInt16LE(this.take(2)) }
  i16() { return this.b.readInt16LE(this.take(2)) }
  u32() { return this.b.readUInt32LE(this.take(4)) }
  i32() { return this.b.readInt32LE(this.take(4)) }
  u64() { return this.b.readBigUInt64LE(this.take(8)) }
  f32() { const v = this.b.readFloatLE(this.take(4)); if (!Number.isFinite(v)) throw Error('nan f32'); return v }
  f64() { const v = this.b.readDoubleLE(this.take(8)); if (!Number.isFinite(v)) throw Error('nan f64'); return v }
  finish() { if (this.p !== this.b.length) throw Error('trailing bytes') }
}

class BinWriter {
  parts: Buffer[] = []
  u8(v: number) { const b = Buffer.alloc(1); b[0] = v; this.parts.push(b) }
  i8(v: number) { const b = Buffer.alloc(1); b.writeInt8(v, 0); this.parts.push(b) }
  u16(v: number) { const b = Buffer.alloc(2); b.writeUInt16LE(v, 0); this.parts.push(b) }
  i16(v: number) { const b = Buffer.alloc(2); b.writeInt16LE(v, 0); this.parts.push(b) }
  u32(v: number) { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); this.parts.push(b) }
  i32(v: number) { const b = Buffer.alloc(4); b.writeInt32LE(v, 0); this.parts.push(b) }
  u64(v: bigint) { const b = Buffer.alloc(8); b.writeBigUInt64LE(v, 0); this.parts.push(b) }
  f32(v: number) { if (!Number.isFinite(v)) throw Error('nan f32'); const b = Buffer.alloc(4); b.writeFloatLE(v, 0); this.parts.push(b) }
  f64(v: number) { if (!Number.isFinite(v)) throw Error('nan f64'); const b = Buffer.alloc(8); b.writeDoubleLE(v, 0); this.parts.push(b) }
  bytes(): Buffer { return Buffer.concat(this.parts) }
}

function roundtripGns3(raw: Buffer): { channel: number; world: number; tick: bigint; reencoded: Buffer } {
  const version = raw[4], channel = raw[5]
  if (raw.length < 24 || raw.toString('ascii', 0, 4) !== 'GNS3' || raw.readUInt16LE(6) !== 0) {
    throw Error('gns3 header')
  }
  if (version !== 2 && !(version === 3 && channel === 2)) throw Error('gns3 version')
  const world = raw.readUInt32LE(8)
  const tick = raw.readBigUInt64LE(12)
  const payloadLen = raw.readUInt32LE(20)
  if (raw.length !== 24 + payloadLen) throw Error('gns3 payload len')
  const r = new BinReader(raw.subarray(24))
  const w = new BinWriter()

  if (channel === 1) {
    for (let i = 0; i < 9; i++) w.f32(r.f32())
    const flags = r.u8(); w.u8(flags)
    if (flags & 1) for (let i = 0; i < 9; i++) w.f64(r.f64())
    if (flags & 2) {
      for (let i = 0; i < 4; i++) w.u64(r.u64())
      for (let i = 0; i < 4; i++) w.f64(r.f64())
      for (let i = 0; i < 5; i++) w.u32(r.u32())
    }
    const n = r.u32(); w.u32(n)
    for (let i = 0; i < n; i++) {
      w.u16(r.u16()); w.i16(r.i16()); w.i32(r.i32()); w.u16(r.u16()); w.u16(r.u16())
      w.u8(r.u8()); w.u8(r.u8()); w.u16(r.u16())
      w.i8(r.i8()); w.i8(r.i8()); w.i8(r.i8()); w.i8(r.i8())
    }
  } else if (channel === 2) {
    const nOrg = r.u16(), nFlora = r.u16(), nProps = r.u16()
    w.u16(nOrg); w.u16(nFlora); w.u16(nProps)
    for (let i = 0; i < nOrg; i++) {
      w.u64(r.u64()); w.u64(r.u64()); w.u16(r.u16()); w.u16(r.u16())
      for (let k = 0; k < 9; k++) w.u8(r.u8())
      const nn = r.u8(), nw = r.u8(); w.u8(nn); w.u8(nw)
      for (let j = 0; j < nn; j++) {
        for (let d = 0; d < 4; d++) w.f32(r.f32())
        w.u8(r.u8()); w.i8(r.i8()); w.u8(r.u8())
        for (let t = 0; t < 8; t++) w.u8(r.u8())
      }
      for (let j = 0; j < nw; j++) for (let c = 0; c < 3; c++) w.u8(r.u8())
    }
    for (let i = 0; i < nFlora; i++) {
      w.u32(r.u32()); w.u16(r.u16())
      for (let d = 0; d < 10; d++) w.f32(r.f32())
      if (version < 3) continue
      w.u64(r.u64()); w.f32(r.f32())
      const nn = r.u8(), ns = r.u8(); w.u8(nn); w.u8(ns)
      if (nn > 32 || ns > 32) throw Error('flora node limit')
      for (let j = 0; j < nn; j++) { for (let d = 0; d < 4; d++) w.f32(r.f32()); w.u8(r.u8()) }
      for (let j = 0; j < 3 * ns; j++) w.i8(r.i8())
    }
    for (let i = 0; i < nProps; i++) {
      w.u32(r.u32()); w.u8(r.u8())
      for (let d = 0; d < 7; d++) w.f32(r.f32())
      w.u64(r.u64())
    }
  } else if (channel === 3) {
    w.u8(r.u8()); w.u16(r.u16()); w.f32(r.f32()); w.f32(r.f32()); w.f32(r.f32())
    const n = r.u32(); w.u32(n)
    for (let i = 0; i < n; i++) {
      w.u16(r.u16()); w.i32(r.i32()); w.u8(r.u8()); w.u8(r.u8()); w.u32(r.u32())
      w.u16(r.u16()); w.f32(r.f32()); w.f32(r.f32()); w.f32(r.f32()); w.u16(r.u16())
    }
  } else if (channel === 4) {
    const n = r.u32(); w.u32(n)
    for (let i = 0; i < n; i++) {
      w.u16(r.u16()); w.f32(r.f32()); w.u8(r.u8()); w.u8(r.u8())
      w.f32(r.f32()); w.f32(r.f32()); w.f32(r.f32()); w.f32(r.f32())
    }
  } else if (channel === 5) {
    w.u64(r.u64()); w.u64(r.u64()); w.u64(r.u64()); w.u64(r.u64())
    for (let i = 0; i < 8; i++) w.u64(r.u64())
    const nv = r.u16(); w.u16(nv)
    for (let i = 0; i < nv; i++) {
      for (let d = 0; d < 6; d++) w.f32(r.f32())
      const nl = r.u8(); w.u8(nl)
      for (let j = 0; j < nl; j++) { w.u32(r.u32()); w.u64(r.u64()); w.f32(r.f32()) }
    }
  } else if (channel === 6) {
    w.u64(r.u64())
    for (let i = 0; i < 16 + 9; i++) w.f32(r.f32())
    const ne = r.u16(); w.u16(ne)
    for (let i = 0; i < ne; i++) for (let d = 0; d < 12; d++) w.f32(r.f32())
  } else if (channel === 7) {
    w.u64(r.u64())
    for (let i = 0; i < 5 + 16; i++) w.f32(r.f32())
    const n = r.u8(); w.u8(n)
    for (let i = 0; i < n * 3; i++) w.f32(r.f32())
  } else {
    throw Error('unknown channel')
  }
  r.finish()
  const payload = w.bytes()
  const hdr = Buffer.alloc(24)
  hdr.write('GNS3')
  hdr[4] = version; hdr[5] = channel
  hdr.writeUInt32LE(world, 8)
  hdr.writeBigUInt64LE(tick, 12)
  hdr.writeUInt32LE(payload.length, 20)
  return { channel, world, tick, reencoded: Buffer.concat([hdr, payload]) }
}

const gns3Names = [
  ['gns3_orbital.bin', 1, 2n ** 54n + 7n],
  ['gns3_macro.bin', 2, 200000n],
  ['gns3_macro_v3.bin', 2, 200000n],
  ['gns3_geology.bin', 3, 200000n],
  ['gns3_weather.bin', 4, 200000n],
  ['gns3_microscopy.bin', 5, 210000n],
  ['gns3_acoustic.bin', 6, 200000n],
  ['gns3_predictive.bin', 7, 200000n],
] as const

for (const [name, ch, expectedTick] of gns3Names) {
  const b = readFileSync(new URL(name, import.meta.url))
  const res = roundtripGns3(b)
  assert.equal(res.channel, ch)
  assert.equal(res.tick, expectedTick)
  assert.deepEqual(res.reencoded, b)
  assert.throws(() => roundtripGns3(b.subarray(0, b.length - 1)))
  assert.throws(() => roundtripGns3(Buffer.concat([b, Buffer.alloc(1)])))
}
console.log('Verified GNS2 (2 vectors) + GNS3 (7 channels) byte-identically!')
console.log('GNS3 macro packets: versions 2 and 3')
