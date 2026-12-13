import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { MemoryId } from '@deepseek-ai/dsh-continuum'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import type { Agent } from '@deepseek-ai/dsh-agent'
import ContinuumJevPlugin, { type ContinuumJev, type ContinuumJevConfig } from '../src/index.ts'
import type { JevRequest } from '@deepseek-ai/dsh-experimental-apus-dsh-jev-plugin'

const candidates = [
  { id: MemoryId('a'), label: 'A', excerpt: 'alpha', score: 0.8, tags: [] },
  { id: MemoryId('b'), label: 'B', excerpt: 'beta', score: 0.4, tags: [] },
] as const
const input = { isCurrent: () => true, query: 'which memory?', candidates }
const config = {
  mode: 'active', selection: 'threshold', timeoutMs: 2000, maxRequestBytes: 131_072, sessionDataClasses: ['workspace'],
  privacyPolicy: { mode: 'controlled', approvedRemoteIds: ['fake'], approvedRemoteDataClasses: ['workspace'] },
} satisfies ContinuumJevConfig
const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())) })

function provider(): ContinuumJev & { calls: JevRequest[] } {
  const calls: JevRequest[] = []
  return {
    calls,
    resolve: request => ({ ...request, providerId: 'fake', model: 'fake-model', effort: 'high' }),
    providerInfo: () => undefined,
    decide: async (request) => {
      calls.push(request)
      return { kind: 'ok', spec: { ...request, providerId: 'fake', model: 'fake-model' }, response: {
        model: 'fake-model', answers: Object.fromEntries(Object.keys(request.questions).map((key, index) =>
          [key, { type: 'noul', noul: index === 0 ? 0.1 : 0.9 }])),
      } }
    },
  }
}

function reverseKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(reverseKeys)
  if (typeof value !== 'object' || value === null) return value
  return Object.fromEntries(Object.entries(value).reverse().map(([key, item]) => [key, reverseKeys(item)]))
}

describe('prepared-receipt durability checkpoint', () => {
  it('accepts a receipt that becomes visible only after the first read', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const jev = provider()
    ctx.provide('jev', jev as never)
    const session = ctx.sessions.create(SessionId('checkpoint-retry'))
    let reads = 0
    ctx.provide('sessionPersistence', {
      open: async () => ({
        read: async (offset: number, length: number) => {
          reads += 1
          if (reads === 1) return { events: [] }
          return { events: session.snapshotEvents().slice(offset, offset + length) }
        },
        close: async () => {},
        [Symbol.asyncDispose]: async () => {},
      }),
    } as never)
    await ctx.plugin(ContinuumJevPlugin, config)

    const result = await ctx.get('continuumMemorySelector')!.select({ session } as Agent, input, new AbortController().signal)

    expect(result.outcome).toBe('jev')
    expect(jev.calls).toHaveLength(1)
    expect(reads).toBeGreaterThan(1)
  })

  it('accepts the same receipt identity when the durable copy has a different field order', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const jev = provider()
    ctx.provide('jev', jev as never)
    const session = ctx.sessions.create(SessionId('checkpoint-field-order'))
    ctx.provide('sessionPersistence', {
      open: async () => ({
        read: async (offset: number, length: number) => ({
          events: session.snapshotEvents().slice(offset, offset + length).map(event => reverseKeys(event)),
        }),
        close: async () => {},
        [Symbol.asyncDispose]: async () => {},
      }),
    } as never)
    await ctx.plugin(ContinuumJevPlugin, config)

    const result = await ctx.get('continuumMemorySelector')!.select({ session } as Agent, input, new AbortController().signal)

    expect(result.outcome).toBe('jev')
    expect(jev.calls).toHaveLength(1)
  })

  it('still refuses to dispatch when the durable event has a different identity', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const jev = provider()
    ctx.provide('jev', jev as never)
    const session = ctx.sessions.create(SessionId('checkpoint-mismatch'))
    ctx.provide('sessionPersistence', {
      open: async () => ({
        read: async (offset: number, length: number) => ({
          events: session.snapshotEvents().slice(offset, offset + length).map(event => ({
            ...event,
            data: { ...event.data, phase: 'settled', evaluation: { ...(event.data as { evaluation?: object }).evaluation, phase: 'settled' } },
          })),
        }),
        close: async () => {},
        [Symbol.asyncDispose]: async () => {},
      }),
    } as never)
    await ctx.plugin(ContinuumJevPlugin, config)

    const result = await ctx.get('continuumMemorySelector')!.select({ session } as Agent, input, new AbortController().signal)

    expect(result).toMatchObject({ outcome: 'unknown', failure: 'persistence-unavailable' })
    expect(jev.calls).toEqual([])
  })
})
