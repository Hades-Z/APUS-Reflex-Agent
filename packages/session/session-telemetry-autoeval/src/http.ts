/** Approved AutoEval HTTP delivery and receipt reads. */
import type { NativeReceiptQuery } from './index.ts'
import type { MonitorEnvelope } from './outbox.ts'

/** Deployment-controlled endpoint and response limits. */
export interface AutoEvalHttpOptions {
  readonly endpoint: string
  readonly approvedEndpoints: readonly string[]
  readonly token: string
  readonly timeoutMs: number
  readonly maxResponseBytes: number
}

function eventEndpoint(value: string): URL {
  const url = new URL(value)
  if ((url.protocol !== 'http:' && url.protocol !== 'https:') || url.username || url.password
    || url.search || url.hash || url.pathname !== '/v1/events') {
    throw new Error('AutoEval requires an absolute events endpoint without credentials, query or fragment')
  }
  return url
}

/** One configured receiver; requests never follow redirects. */
export class AutoEvalHttpSink {
  private readonly endpoint: URL
  private readonly authorization: string
  private readonly timeoutMs: number
  private readonly maxResponseBytes: number

  constructor(options: AutoEvalHttpOptions) {
    this.endpoint = eventEndpoint(options.endpoint)
    if (!options.approvedEndpoints.some(value => eventEndpoint(value).href === this.endpoint.href)) {
      throw new Error('AutoEval events endpoint is not approved')
    }
    if (!/^[\x21-\x7e]+$/.test(options.token)) throw new Error('AutoEval events token is required and must not contain whitespace')
    if (!Number.isSafeInteger(options.timeoutMs) || options.timeoutMs < 1 || options.timeoutMs > 0x7fffffff
      || !Number.isSafeInteger(options.maxResponseBytes) || options.maxResponseBytes < 1) {
      throw new TypeError('AutoEval HTTP limits must be positive integers')
    }
    this.authorization = `Bearer ${options.token}`
    this.timeoutMs = options.timeoutMs
    this.maxResponseBytes = options.maxResponseBytes
  }

  /**
   * Submit one ordered batch. The outbox determines whether the reply confirms durable intake.
   * @param batch - persisted batch with stable delivery sequences.
   * @param signal - producer's cancellation for this send.
   * @returns the receiver's JSON response.
   */
  send = (batch: readonly MonitorEnvelope[], signal: AbortSignal): Promise<unknown> =>
    this.request(this.endpoint, 'POST', signal, JSON.stringify(batch))

  /**
   * Read a receipt without resending events.
   * @param query - exact delivery position and ordinary-run or case identity.
   * @param signal - caller's cancellation.
   * @returns the receiver's JSON response.
   */
  lookup = (query: NativeReceiptQuery, signal: AbortSignal): Promise<unknown> => {
    const url = new URL(this.endpoint)
    for (const [name, value] of Object.entries(query)) url.searchParams.set(name, String(value))
    return this.request(url, 'GET', signal)
  }

  private async request(url: URL, method: 'POST' | 'GET', signal: AbortSignal, body?: string): Promise<unknown> {
    const response = await fetch(url, {
      method, redirect: 'error', signal: AbortSignal.any([signal, AbortSignal.timeout(this.timeoutMs)]),
      headers: { authorization: this.authorization, accept: 'application/json',
        ...(body === undefined ? {} : { 'content-type': 'application/json' }),
      },
      ...(body === undefined ? {} : { body }),
    })
    if (!response.ok) {
      await response.body?.cancel()
      throw new Error(`AutoEval events endpoint returned HTTP ${response.status}`)
    }
    const reader = response.body?.getReader()
    if (reader === undefined) throw new Error('AutoEval events response has no JSON body')
    const parts: Uint8Array[] = []
    let remaining = this.maxResponseBytes
    try {
      for (;;) {
        const item = await reader.read()
        if (item.done) break
        remaining -= item.value.byteLength
        if (remaining < 0) {
          await reader.cancel()
          throw new Error('AutoEval events response exceeds the byte limit')
        }
        parts.push(item.value)
      }
    } finally {
      reader.releaseLock()
    }
    return JSON.parse(Buffer.concat(parts).toString('utf8'))
  }
}
