import { describe, expect, it } from 'vitest'
import { type Cue, Script } from '../src/app/script'

/** What is said, and when, if the page looks every 50 ms. */
function run(cues: Cue[], until: number): [number, string][] {
  const script = new Script(cues)
  const said: [number, string][] = []
  for (let t = 0; t <= until; t += 50) script.step(t, (s) => said.push([t, s]))
  return said
}

describe('sentences with a time and a source', () => {
  it('says each once, at its time', () => {
    expect(run([{ at: 7000, text: () => 'b' }, { at: 1500, text: () => 'a' }], 20_000)).toEqual([[1500, 'a'], [7000, 'b']])
  })

  it('leaves out a sentence whose source is silent, for good', () => {
    let source: string | null = null
    const script = new Script([{ at: 1000, text: () => source }, { at: 2000, text: () => 'later' }])
    const said: string[] = []
    script.step(1000, (s) => said.push(s))
    source = 'too late'
    script.step(1500, (s) => said.push(s))
    script.step(2000, (s) => said.push(s))
    expect(said).toEqual(['later'])
  })

  it('after a pause says only the newest, and leaves out nothing else', () => {
    const done: string[] = []
    const script = new Script([{ at: 1000, text: () => 'a', with: () => done.push('a') }, { at: 2000, text: () => 'b' }, { at: 9000, text: () => 'c' }])
    const said: string[] = []
    script.step(5000, (s) => said.push(s))
    expect(said).toEqual(['b'])
    expect(done).toEqual(['a'])
    expect(script.done).toBe(false)
  })

  it('knows when nothing more will be said', () => {
    const script = new Script([{ at: 1000, text: () => 'a' }, { at: 2000, text: () => null }])
    expect(script.silent).toBe(false)
    script.step(1000, () => {})
    expect(script.silent).toBe(true)
  })
})
