import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { describe, expect, it } from 'vitest'
import { Channel, decodePacket, type PacketBody } from '../src/wire/gns3'
import { encodePacket } from './encode'

const vectors = new URL('../../protocol/golden_vectors/', import.meta.url)
const load = (name: string): Uint8Array => new Uint8Array(readFileSync(new URL(name, vectors)))
const golden = [
  ['gns3_orbital.bin', Channel.Orbital, 2n ** 54n + 7n],
  ['gns3_macro.bin', Channel.Macro, 200_000n],
  ['gns3_macro_v3.bin', Channel.Macro, 200_000n],
  ['gns3_geology.bin', Channel.Geology, 200_000n],
  ['gns3_weather.bin', Channel.Weather, 200_000n],
  ['gns3_microscopy.bin', Channel.Microscopy, 210_000n],
  ['gns3_acoustic.bin', Channel.Acoustic, 200_000n],
  ['gns3_predictive.bin', Channel.Predictive, 200_000n],
] as const

const body = <C extends Channel>(name: string, channel: C): Extract<PacketBody, { channel: C }> => {
  const b = decodePacket(load(name)).body
  if (b.channel !== channel) throw new Error('unexpected channel')
  return b as Extract<PacketBody, { channel: C }>
}

describe('GNS3 golden vectors', () => {
  it.each(golden)('%s decodes and re-encodes byte for byte', (name, channel, tick) => {
    const raw = load(name)
    const p = decodePacket(raw)
    expect(p.body.channel).toBe(channel)
    expect(p.tick).toBe(tick)
    expect(encodePacket(p)).toEqual(raw)
  })

  it.each(golden)('%s rejects every truncation and any trailing byte', (name) => {
    const raw = load(name)
    for (let n = 0; n < raw.length; n++) {
      expect(() => decodePacket(raw.subarray(0, n))).toThrow()
      const patched = raw.slice(0, n)
      if (n >= 24) {
        new DataView(patched.buffer).setUint32(20, n - 24, true)
        expect(() => decodePacket(patched)).toThrow()
      }
    }
    expect(() => decodePacket(Uint8Array.of(...raw, 0))).toThrow()
    const padded = Uint8Array.of(...raw, 0)
    new DataView(padded.buffer).setUint32(20, raw.length - 23, true)
    expect(() => decodePacket(padded)).toThrow(/trailing|truncated/)
  })

  it('decodes at an unaligned offset inside a larger buffer', () => {
    const raw = load('gns3_macro.bin')
    const shifted = new Uint8Array(raw.length + 3)
    shifted.set(raw, 3)
    expect(decodePacket(shifted.subarray(3))).toEqual(decodePacket(raw))
  })
})

describe('limits of protocol/src/wire.rs', () => {
  const raw = load('gns3_macro.bin')
  const macro = body('gns3_macro.bin', Channel.Macro)
  const repeat = <T>(v: T, n: number): T[] => Array.from({ length: n }, () => v)
  const again = (b: PacketBody): unknown => decodePacket(encodePacket({ ...decodePacket(raw), body: b }))

  it.each([
    ['organisms', 512, macro.organisms[0]],
    ['flora', 1024, macro.flora[0]],
    ['props', 512, macro.props[0]],
  ] as const)('takes no more %s than the server may send', (list, most, one) => {
    expect(() => again({ ...macro, [list]: repeat(one, most) })).not.toThrow()
    expect(() => again({ ...macro, [list]: repeat(one, most + 1) })).toThrow('macro limit')
  })

  it.each([
    ['gns3_orbital.bin', Channel.Orbital],
    ['gns3_geology.bin', Channel.Geology],
    ['gns3_weather.bin', Channel.Weather],
  ] as const)('takes no more than 4,096 cells in %s', (name, channel) => {
    const b = body(name, channel)
    const cells = (n: number): PacketBody => ({ ...b, cells: repeat(b.cells[0], n) }) as PacketBody
    expect(() => again(cells(4096))).not.toThrow()
    expect(() => again(cells(4097))).toThrow('cell limit')
  })
})

describe('field values written by protocol/examples/emit_gns3_vectors.rs', () => {
  it('orbital', () => {
    const o = body('gns3_orbital.bin', Channel.Orbital)
    expect(o.sea_level_m).toBe(-0.25)
    expect(o.frame?.radius_m).toBe(80)
    expect(o.clocks?.glacial_ticks).toBeTypeOf('bigint')
    expect(o.cells[0]).toMatchObject({ cell: 17, temp_ck: 28550, elev_mm: -4200, flow_uv: [12, -5], wind_uv: [-18, 4] })
  })

  it('macro keeps 64-bit identifiers exact', () => {
    const m = body('gns3_macro.bin', Channel.Macro)
    expect(m.organisms[0].genome_hash).toBe(0xdead_beef_cafe_baben)
    expect(m.organisms[0].nodes[0]).toMatchObject({ parent: 255, v_mem_q: -70, mineral_q: 45, tissue: [80, 10, 30, 40, 25, 35, 20, 15] })
    expect(m.flora[0].id).toBe(7)
    expect(m.props[0].holder_id).toBe(42n)
  })

  it('macro v2 flora does not name an organism', () => {
    const [f] = body('gns3_macro.bin', Channel.Macro).flora
    expect(f).toMatchObject({ organism_id: 0n, nodes: [], sway_q: [] })
  })

  it('macro v3 flora is the sway of an organism or a plant with its own nodes', () => {
    const [sway, plant] = body('gns3_macro_v3.bin', Channel.Macro).flora
    expect(sway).toMatchObject({ id: 7, organism_id: 42n, nodes: [], sway_q: [[90, 0, -3], [127, 0, -5]] })
    expect(sway.sway_max_m).toBeCloseTo(0.0004, 9)
    expect(plant).toMatchObject({ id: 8, organism_id: 0n, sway_q: [[40, 0, 0], [127, 0, -20]] })
    expect(plant.nodes.map((n) => n.parent)).toEqual([255, 0])
  })

  it('microscopy', () => {
    const m = body('gns3_microscopy.bin', Channel.Microscopy)
    expect(m.probe_a).toBe(0x1122_3344_5566_7788n)
    expect(m.memory_slots).toEqual([1n, 2n, 3n, 4n, 5n, 6n, 7n, 8n])
    expect(m.voxels[0].loads).toEqual([{ strain: 3, epitope: 0x0f0f_f0f0_1234_5678n, load: 12.5 }])
  })
})

describe('header and value checks', () => {
  const mutate = (at: number, v: number[]): Uint8Array => {
    const b = load('gns3_weather.bin').slice()
    b.set(v, at)
    return b
  }
  it.each([
    ['magic', 0, [0x58]],
    ['GNS2 magic', 3, [0x32]],
    ['version', 4, [4]],
    ['macro version on another channel', 4, [3]],
    ['channel 0', 5, [0]],
    ['channel 8', 5, [8]],
    ['reserved bytes', 6, [1]],
    ['payload length', 20, [1]],
    ['NaN float', 24 + 4 + 2, [0, 0, 0xc0, 0x7f]],
    ['infinite float', 24 + 4 + 2, [0, 0, 0x80, 0x7f]],
  ])('rejects bad %s', (_name, at, v) => {
    expect(() => decodePacket(mutate(at, v))).toThrow()
  })
})

it('accepts and rejects the same mutated packets as protocol/golden_vectors/verify.ts', async () => {
  // verify.ts is a script without exports, so a temporary copy exposes its decoder.
  const dir = mkdtempSync(join(tmpdir(), 'gns3-'))
  const source = readFileSync(new URL('verify.ts', vectors), 'utf8')
    .replaceAll('import.meta.url', JSON.stringify(vectors.href))
  writeFileSync(join(dir, 'verify.ts'), `${source}\nexport { roundtripGns3 }\n`)
  const { roundtripGns3 } = await import(/* @vite-ignore */ pathToFileURL(join(dir, 'verify.ts')).href) as {
    roundtripGns3: (b: Buffer) => { reencoded: Buffer }
  }
  let seed = 0x9e3779b9
  const rnd = (n: number): number => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5
    return (seed >>> 0) % n
  }
  const tally = { accepted: 0, rejected: 0 }
  for (const [name] of golden) {
    const raw = load(name)
    for (let k = 0; k < 600; k++) {
      const b = raw.slice(0, k % 5 === 0 ? 24 + rnd(raw.length - 23) : raw.length)
      if (k % 2 === 0) new DataView(b.buffer).setUint32(20, b.length - 24, true)
      for (let m = rnd(4); m > 0; m--) b[rnd(b.length)] = rnd(256)
      let expected: Uint8Array | null = null
      try { expected = new Uint8Array(roundtripGns3(Buffer.from(b)).reencoded) } catch { /* rejected */ }
      if (expected) {
        tally.accepted++
        const p = decodePacket(b)
        // Unknown flag bits survive in `flags`, so the bytes still match.
        expect(encodePacket(p)).toEqual(expected)
      } else {
        tally.rejected++
        expect(() => decodePacket(b)).toThrow()
      }
    }
  }
  expect(tally.accepted).toBeGreaterThan(500)
  expect(tally.rejected).toBeGreaterThan(500)
}, 30_000)
