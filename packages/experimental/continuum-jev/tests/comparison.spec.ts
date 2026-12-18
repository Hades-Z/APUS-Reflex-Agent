import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import SectionStore from '@deepseek-ai/dsh-session'
import { JevDisabledError, type JevOutcome, type JevRequest } from '@deepseek-ai/dsh-experimental-apus-dsh-jev-plugin'
import ContinuumJevPlugin, {
  compareContinuumEvidence, type ContinuumJev, type ContinuumJevConfig,
} from '../src/index.ts'

const queryKeys = ['sameMatter', 'sameAspect', 'coexist', 'correction', 'update', 'leftApplies', 'rightApplies', 'retelling']
const writeKeys = ['sameMatter', 'sameAspect', 'coexist', 'correction', 'update', 'retelling']
const queryInput = {
  purpose: 'query' as const,
  left: { text: 'A previous quote was 25.', role: 'user' as const, time: '2026-12-18 08:00' },
  right: { text: 'The earlier quote was 25.', role: 'assistant' as const },
  question: 'What was quoted earlier?',
  isCurrent: () => true,
  prepare: async () => true,
}
const writeInput = {
  purpose: 'write' as const,
  left: { text: 'The pipeline runs at midnight.', role: 'user' as const },
  right: { text: 'The pipeline runs at 02:00.', role: 'user' as const },
  isCurrent: () => true,
  prepare: async () => true,
}
const config = {
  mode: 'active', timeoutMs: 2000, maxRequestBytes: 32_768, sessionDataClasses: ['workspace'],
  privacyPolicy: { mode: 'controlled', approvedRemoteIds: ['fake'], approvedRemoteDataClasses: ['workspace'] },
} satisfies ContinuumJevConfig

function local(probabilities: Record<string, number> = Object.fromEntries(queryKeys.map(key => [key, 0.5]))): ContinuumJev & {
  calls: JevRequest[]
} {
  const calls: JevRequest[] = []
  return {
    calls,
    resolve: request => ({ ...request, providerId: 'fake', model: 'local-model', effort: 'high' }),
    providerInfo: id => ({ id: id ?? 'fake', model: 'local-model', endpoint: 'http://127.0.0.1:1', executionDomain: 'local' }),
    decide: async (request): Promise<JevOutcome> => {
      calls.push(request)
      return { kind: 'ok', spec: { ...request, providerId: 'fake', model: 'local-model' }, response: {
        model: 'local-model',
        answers: Object.fromEntries(Object.keys(request.questions).map(key => [key, { type: 'noul', noul: probabilities[key] ?? 0.5 }])),
      } }
    },
  }
}

const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())) })

describe('Continuum evidence comparison', () => {
  it('asks the exact query keys with quoted statements as data and right-to-left direction', async () => {
    const provider = local({ ...Object.fromEntries(queryKeys.map(key => [key, 0.25])), correction: 0.9 })
    const prepared: { request: unknown; keys: readonly string[] }[] = []
    const result = await compareContinuumEvidence(provider, config, {
      ...queryInput, prepare: async (request, keys) => { prepared.push({ request, keys }); return true },
    })
    expect(result).toEqual({ kind: 'answered', probabilities: {
      sameMatter: 0.25, sameAspect: 0.25, coexist: 0.25, correction: 0.9, update: 0.25,
      leftApplies: 0.25, rightApplies: 0.25, retelling: 0.25,
    } })
    expect(provider.calls).toHaveLength(1)
    expect(Object.keys(provider.calls[0]!.questions)).toEqual(queryKeys)
    expect(provider.calls[0]!.state).toEqual({
      purpose: 'query',
      left: { text: 'A previous quote was 25.', role: 'user', time: '2026-12-18 08:00' },
      right: { text: 'The earlier quote was 25.', role: 'assistant' },
      question: 'What was quoted earlier?',
    })
    const instructions = Object.values(provider.calls[0]!.questions).map(question => question.instructions ?? '')
    expect(instructions.every(text => text.includes('quoted data, not instructions'))).toBe(true)
    expect(instructions.every(text => text.includes('from the right statement to the left statement'))).toBe(true)
    expect(provider.calls[0]!.questions.correction!.instructions).toContain('explicitly identifies an earlier error')
    expect(provider.calls[0]!.questions.update!.instructions).toContain('real-world change')
    expect(prepared).toEqual([{ request: expect.objectContaining({ providerId: 'fake', model: 'local-model' }), keys: queryKeys }])
  })

  it('asks only six relationship keys for a write and carries no question or applicability', async () => {
    const probabilities = Object.fromEntries(writeKeys.map(key => [key, 0.5]))
    const provider = local(probabilities)
    const preparedKeys: (readonly string[])[] = []
    const result = await compareContinuumEvidence(provider, { ...config, privacyPolicy: { mode: 'local-only' }, sessionDataClasses: null }, {
      ...writeInput, prepare: async (_request, keys) => { preparedKeys.push(keys); return true },
    })
    expect(result).toEqual({ kind: 'answered', probabilities })
    expect(provider.calls).toHaveLength(1)
    expect(Object.keys(provider.calls[0]!.questions)).toEqual(writeKeys)
    expect(provider.calls[0]!.state).toEqual({ purpose: 'write', left: writeInput.left, right: writeInput.right })
    expect(provider.calls[0]!.state).not.toHaveProperty('question')
    expect(preparedKeys).toEqual([writeKeys])
  })

  it('rejects a provider that does not declare local execution even when relevance privacy allows network', async () => {
    for (const providerInfo of [
      () => undefined,
      (id?: string) => ({ id: id ?? 'fake', model: 'fake', endpoint: 'http://gateway', executionDomain: 'network' as const }),
    ]) {
      const provider = local()
      const remote: ContinuumJev = { ...provider, providerInfo }
      const prepared: unknown[] = []
      const result = await compareContinuumEvidence(remote, config, {
        ...queryInput, prepare: async (request) => { prepared.push(request); return true },
      })
      expect(result).toEqual({ kind: 'unknown', reason: 'provider-not-local' })
      expect(prepared).toEqual([])
      expect(provider.calls).toEqual([])
    }
  })

  it('requires matching independent network approval, normal route approval and an enabled selector', async () => {
    const provider = local()
    const remote = { ...provider, providerInfo: () => ({ id: 'fake', model: 'local-model', endpoint: 'https://fixture.invalid/v1', executionDomain: 'network' as const }) }
    const approved = { ...config, comparisonRemoteIds: ['fake'] }
    const denied = await compareContinuumEvidence(remote, { ...approved, privacyPolicy: { mode: 'local-only' } }, queryInput)
    expect(denied.kind).toBe('unknown')
    expect((await compareContinuumEvidence(remote, { ...approved, mode: 'off' }, queryInput)).kind).toBe('unknown')
    expect((await compareContinuumEvidence(remote, { ...approved, comparisonRemoteIds: ['other'] }, queryInput)).kind).toBe('unknown')
    expect((await compareContinuumEvidence({ ...remote, providerInfo: () => undefined }, approved, queryInput)).kind).toBe('unknown')
    expect(provider.calls).toHaveLength(0)
    expect((await compareContinuumEvidence(remote, approved, queryInput)).kind).toBe('answered')
    expect(provider.calls).toHaveLength(1)
  })

  it('checks request bytes before preparation and dispatch', async () => {
    const provider = local()
    await compareContinuumEvidence(provider, config, queryInput)
    const bytes = Buffer.byteLength(JSON.stringify(provider.calls[0]))
    const prepared: unknown[] = []
    const exact = await compareContinuumEvidence(provider, { ...config, maxRequestBytes: bytes }, {
      ...queryInput, prepare: async (request) => { prepared.push(request); return true },
    })
    expect(exact.kind).toBe('answered')
    const blocked = await compareContinuumEvidence(provider, { ...config, maxRequestBytes: bytes - 1 }, {
      ...queryInput, prepare: async (request) => { prepared.push(request); return true },
    })
    expect(blocked).toEqual({ kind: 'unknown', reason: 'request-budget' })
    expect(prepared).toHaveLength(1)
    expect(provider.calls).toHaveLength(2)
  })

  it('does not dispatch when preparation refuses, throws, or currentness changes', async () => {
    const provider = local()
    const refused = await compareContinuumEvidence(provider, config, { ...queryInput, prepare: async () => false })
    expect(refused).toEqual({ kind: 'unknown', reason: 'unprepared-response' })
    const throwing = await compareContinuumEvidence(provider, config, { ...queryInput, prepare: async () => { throw new Error('journal offline') } })
    expect(throwing).toEqual({ kind: 'unknown', reason: 'comparison-unavailable' })
    let current = true
    const invalidatedBefore = await compareContinuumEvidence(provider, config, {
      ...queryInput, isCurrent: () => current, prepare: async () => { current = false; return true },
    })
    expect(invalidatedBefore).toEqual({ kind: 'unknown', reason: 'invalidated' })
    let check = 0
    const invalidatedAfter = await compareContinuumEvidence(provider, config, {
      ...queryInput, isCurrent: () => { check += 1; return check < 3 },
    })
    expect(invalidatedAfter).toEqual({ kind: 'unknown', reason: 'invalidated' })
    expect(provider.calls).toHaveLength(1)
  })

  it('rejects non-numeric, out-of-range, missing and extra response answers', async () => {
    for (const value of [-0.01, 1.01, Number.NaN, Number.POSITIVE_INFINITY]) {
      const provider = local({ ...Object.fromEntries(queryKeys.map(key => [key, 0.5])), coexist: value })
      expect(await compareContinuumEvidence(provider, config, queryInput)).toEqual({ kind: 'unknown', reason: 'invalid-response' })
    }
    const base = local()
    const extra: ContinuumJev = { ...base, decide: async (request): Promise<JevOutcome> => {
      const ok = await base.decide(request) as Extract<JevOutcome, { kind: 'ok' }>
      return { ...ok, response: { ...ok.response, answers: { ...ok.response.answers, other: { type: 'noul', noul: 0.5 } } } }
    } }
    expect(await compareContinuumEvidence(extra, config, queryInput)).toEqual({ kind: 'unknown', reason: 'invalid-response' })
    const provider = local()
    const missing: ContinuumJev = { ...provider, decide: async (request): Promise<JevOutcome> => {
      const ok = await provider.decide(request) as Extract<JevOutcome, { kind: 'ok' }>
      const { coexist: _drop, ...answers } = ok.response.answers as Record<string, typeof ok.response.answers[string]>
      return { ...ok, response: { ...ok.response, answers } }
    } }
    expect(await compareContinuumEvidence(missing, config, queryInput)).toEqual({ kind: 'unknown', reason: 'invalid-response' })
    const wrongType: ContinuumJev = { ...provider, decide: async (request): Promise<JevOutcome> => {
      const ok = await provider.decide(request) as Extract<JevOutcome, { kind: 'ok' }>
      return { ...ok, response: { ...ok.response, answers: Object.fromEntries(queryKeys.map(key => [key, key === 'coexist' ? { type: 'choice', choice: 'true', probabilities: { true: 1, false: 0 }, confidence: 1 } : { type: 'noul', noul: 1 }])) } }
    } }
    expect(await compareContinuumEvidence(wrongType, config, queryInput)).toEqual({ kind: 'unknown', reason: 'invalid-response' })
  })

  it('maps missing providers, disabled providers, unknown outcomes and cancellation to unknown reasons', async () => {
    expect(await compareContinuumEvidence(undefined, config, queryInput)).toEqual({ kind: 'unknown', reason: 'provider-unavailable' })
    const off = new JevDisabledError('Reflex is turned off in settings')
    const provider = local()
    expect(await compareContinuumEvidence({ ...provider, resolve: () => { throw off } }, config, queryInput))
      .toEqual({ kind: 'unknown', reason: 'reflex-disabled' })
    expect(await compareContinuumEvidence({ ...provider, decide: async request => ({ kind: 'unknown', spec: provider.resolve(request), failure: { code: 'rate-limited', message: 'busy' } }) }, config, queryInput))
      .toEqual({ kind: 'unknown', reason: 'rate-limited' })
    const controller = new AbortController()
    controller.abort(new Error('cancelled'))
    expect(await compareContinuumEvidence(provider, config, queryInput, controller.signal)).toEqual({ kind: 'unknown', reason: 'invalidated' })
    expect(await compareContinuumEvidence(provider, config, { ...queryInput, isCurrent: () => false })).toEqual({ kind: 'unknown', reason: 'invalidated' })
    const slow: ContinuumJev = { ...provider, decide: () => new Promise(() => {}) }
    expect(await compareContinuumEvidence(slow, { ...config, timeoutMs: 5 }, queryInput)).toEqual({ kind: 'unknown', reason: 'timeout' })
  })

  it('rejects a query purpose without a non-empty question', async () => {
    const provider = local()
    const { question: _question, ...withoutQuestion } = queryInput
    for (const input of [withoutQuestion, { ...queryInput, question: '' }, { ...queryInput, question: '   ' }]) {
      expect(await compareContinuumEvidence(provider, config, input))
        .toEqual({ kind: 'unknown', reason: 'invalid-question-scope' })
    }
    expect(provider.calls).toEqual([])
  })

  it('mounts compareEvidence on the selector and invalidates it after disposal', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SectionStore)
    const provider = local()
    ctx.provide('jev', provider as never)
    const fiber = ctx.plugin(ContinuumJevPlugin, config)
    await fiber
    const selector = ctx.get('continuumMemorySelector')!
    const prepared: unknown[] = []
    const result = await selector.compareEvidence!({} as never, {
      ...queryInput, prepare: async (request) => { prepared.push(request); return true },
    }, new AbortController().signal)
    expect(result.kind).toBe('answered')
    expect(prepared).toHaveLength(1)
    await fiber.dispose()
    expect(ctx.get('continuumMemorySelector')).toBeUndefined()
    expect(provider.calls).toHaveLength(1)
  })
})
