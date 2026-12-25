/// <reference lib="webworker" />
import { type BodyJob, type BodyPixels, drawBody } from './body'

self.onmessage = (e: MessageEvent<{ job: number; order: BodyJob }>): void => {
  const pixels: BodyPixels = drawBody(e.data.order)
  self.postMessage({ job: e.data.job, pixels }, { transfer: [pixels.data.buffer] })
}
