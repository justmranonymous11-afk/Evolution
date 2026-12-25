/** Self-healing packet streams over the server's `/ws` endpoint. */
import { decodePacket, type Packet } from '../wire/gns3'
import type { Channel } from '../wire/gns3'

export type LinkState = 'connecting' | 'live' | 'lost' | 'refused'

export interface StreamRequest {
  world: number
  channel: Channel
  start: number
  count: number
  /** Put the window around this cell, `start` counting from there. Older servers ignore it. */
  aoiCell?: number
  /** Whose signals to send, on the acoustic and predictive channels. */
  organism?: number
}

export function socketUrl(q: StreamRequest, base: string = location.href): string {
  const url = new URL('ws', base)
  url.hash = ''
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  url.search = new URLSearchParams({
    format: 'gns3',
    world: String(q.world),
    channel: String(q.channel),
    start: String(q.start),
    count: String(q.count),
    ...(q.aoiCell === undefined ? {} : { aoi_cell: String(q.aoiCell) }),
    ...(q.organism === undefined ? {} : { organism: String(q.organism) }),
  }).toString()
  return url.href
}

const RETRY_MS = [500, 1000, 2000, 5000]

export class PacketStream {
  state: LinkState = 'connecting'
  /** Reason for `refused`: the packet that could not be decoded or used. */
  fault: string | null = null
  private socket: WebSocket | null = null
  private request: StreamRequest
  private failures = 0
  private retry = 0
  private closed = false
  private readonly onPacket: (p: Packet) => void
  private readonly onState: () => void

  constructor(request: StreamRequest, onPacket: (p: Packet) => void, onState: () => void) {
    this.request = request
    this.onPacket = onPacket
    this.onState = onState
    this.open()
  }

  /** Move the window. The old window keeps showing until the new one answers. */
  retarget(request: StreamRequest): void {
    this.request = request
    this.failures = 0
    this.open()
  }

  close(): void {
    this.closed = true
    clearTimeout(this.retry)
    this.drop()
  }

  private drop(): void {
    const s = this.socket
    this.socket = null
    if (!s) return
    s.onmessage = s.onclose = s.onerror = null
    closeSocket(s)
  }

  private open(): void {
    clearTimeout(this.retry)
    this.drop()
    const s = new WebSocket(socketUrl(this.request))
    s.binaryType = 'arraybuffer'
    this.socket = s
    s.onmessage = (e: MessageEvent) => {
      try {
        this.onPacket(decodePacket(e.data as ArrayBuffer))
      } catch (err) {
        // A malformed frame is a protocol fault: stop instead of drawing something else.
        this.fault = err instanceof Error ? err.message : String(err)
        this.closed = true
        this.drop()
        this.set('refused')
        console.error(`channel ${this.request.channel}: ${this.fault}`)
        return
      }
      this.failures = 0
      this.set('live')
    }
    s.onclose = () => {
      if (this.closed) return
      this.set(this.state === 'connecting' && this.failures === 0 ? 'connecting' : 'lost')
      this.retry = window.setTimeout(() => this.open(), RETRY_MS[Math.min(this.failures++, RETRY_MS.length - 1)])
    }
  }

  private set(state: LinkState): void {
    if (state === this.state) return
    this.state = state
    this.onState()
  }
}

/** Browsers report a socket closed before it opened as a fault, so let it open first. */
function closeSocket(s: WebSocket): void {
  if (s.readyState === WebSocket.CONNECTING) s.onopen = () => s.close()
  else s.close()
}

/** One frame from a fresh connection. */
export function fetchPacket(request: StreamRequest, timeoutMs = 60_000): Promise<Packet> {
  return new Promise((resolve, reject) => {
    const s = new WebSocket(socketUrl(request))
    s.binaryType = 'arraybuffer'
    const settle = (done: () => void): void => {
      clearTimeout(timer)
      s.onmessage = s.onclose = null
      closeSocket(s)
      done()
    }
    const timer = window.setTimeout(() => settle(() => reject(new Error('no frame before the timeout'))), timeoutMs)
    s.onmessage = (e: MessageEvent) => settle(() => {
      try {
        resolve(decodePacket(e.data as ArrayBuffer))
      } catch (err) {
        reject(err)
      }
    })
    s.onclose = () => settle(() => reject(new Error('connection closed before the first frame')))
  })
}
