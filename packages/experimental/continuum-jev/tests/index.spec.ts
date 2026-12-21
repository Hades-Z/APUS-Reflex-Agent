import { afterEach, describe, expect, it } from 'vitest'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { ContinuumMemoryController, MemoryId, MemoryRecordStore, installContinuumMemoryControllerContext } from '@deepseek-ai/dsh-continuum'
import SessionStore, { SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import ContinuumJevPlugin, {
  selectContinuumMemory, recordContinuumMemoryDecision, latestContinuumMemoryDecision, admitContinuumMemory,
  type ContinuumJev, type ContinuumJevConfig,
} from '../src/index.ts'
import { JevConfigurationError, JevDisabledError, JevProtocolError, type JevRequest } from '@deepseek-ai/dsh-experimental-apus-dsh-jev-plugin'
import { Context } from '@deepseek-ai/cordis'
import { agentEvents, type Agent } from '@deepseek-ai/dsh-agent'

const first = { id: MemoryId('a'), label: 'A', excerpt: 'alpha', score: 0.8, tags: [] } as const
const second = { id: MemoryId('b'), label: 'B', excerpt: 'beta', score: 0.4, tags: [] } as const
const input = { isCurrent: () => true, query: 'which memory?', candidates: [first, second] } as const
const config = {
  mode: 'shadow', timeoutMs: 2000, maxRequestBytes: 32_768, sessionDataClasses: ['workspace'],
  privacyPolicy: { mode: 'controlled', approvedRemoteIds: ['fake'], approvedRemoteDataClasses: ['workspace'] },
} satisfies ContinuumJevConfig
const activeConfig = { ...config, mode: 'active', selection: 'threshold' } satisfies ContinuumJevConfig
const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())) })

function fake(probabilities = [0.1, 0.9]): ContinuumJev & { calls: JevRequest[] } {
  const calls: JevRequest[] = []
  return {
    calls,
    resolve: request => ({ ...request, providerId: 'fake', model: 'fake-model', effort: 'high' }),
    providerInfo: () => undefined,
    decide: async (request) => {
      calls.push(request)
      return { kind: 'ok', spec: { ...request, providerId: 'fake', model: 'fake-model' }, response: {
        model: 'fake-model', answers: Object.fromEntries(Object.keys(request.questions).map((key, index) =>
          [key, { type: 'noul', noul: probabilities[index] ?? 0.5 }])),
      } }
    },
  }
}

describe('Continuum coverage-preserving relevance', () => {
  it('retains the entire baseline and makes no provider call when off', async () => {
    const provider = fake()
    const result = await selectContinuumMemory(provider, { ...config, mode: 'off', privacyPolicy: { mode: 'local-only' } }, input)
    expect(result).toMatchObject({ outcome: 'off', selectedIds: ['a', 'b'], baselineIds: ['a', 'b'] })
    expect(provider.calls).toEqual([])
  })

  it('scores both candidates in one shadow request without dropping zero-relevance candidates', async () => {
    const provider = fake([0, 1])
    const result = await selectContinuumMemory(provider, config, input)
    expect(result.selectedIds).toEqual(['a', 'b'])
    expect(result.baselineIds).toEqual(['a', 'b'])
    expect(result.evaluation).toMatchObject({ phase: 'settled', reason: 'ranked', rankedIds: ['b', 'a'], unscoredIds: [] })
    expect(provider.calls).toHaveLength(1)
    expect(provider.calls[0]).toMatchObject({ providerId: 'fake', model: 'fake-model', effort: 'high' })
    expect(Object.values(provider.calls[0]!.questions).map(question => question.type)).toEqual(['noul', 'noul'])
    expect(result).not.toHaveProperty('confidence')
  })

  it('records advice in shadow mode while preserving baseline order', async () => {
    const result = await selectContinuumMemory(fake(), { ...config, mode: 'shadow' }, input)
    expect(result.selectedIds).toEqual(['a', 'b'])
    expect(result.evaluation.rankedIds).toEqual(['b', 'a'])
  })

  it.each([0, 1, 16, 17])('retains all %i candidates with at most one batch', async (count) => {
    const provider = fake(Array.from({ length: count }, (_, index) => index / Math.max(1, count)))
    const candidates = Array.from({ length: count }, (_, index) => ({ ...first, id: MemoryId(`m-${index}`) }))
    const result = await selectContinuumMemory(provider, { ...config, routeAbove: 17 }, { ...input, candidates })
    expect(result.selectedIds).toEqual(candidates.map(candidate => candidate.id))
    expect(new Set(result.evaluation.rankedIds)).toEqual(new Set(candidates.map(candidate => candidate.id)))
    expect(provider.calls).toHaveLength(count === 0 ? 0 : 1)
    if (count > 0) expect(Object.keys(provider.calls[0]!.questions)).toHaveLength(Math.min(count, 16))
    expect(result.evaluation.unscoredIds).toEqual(candidates.slice(16).map(candidate => candidate.id))
    if (count === 17) expect(result.evaluation.rankedIds[16]).toBe('m-16')
  })

  it('keeps baseline positions in the advice when relevance scores tie', async () => {
    expect((await selectContinuumMemory(fake([0.5, 0.5]), config, input)).evaluation.rankedIds).toEqual(['a', 'b'])
  })

  it('does not backfill unscored lexical matches in threshold mode', async () => {
    const provider = fake([0.9, ...Array.from({ length: 15 }, () => 0.1)])
    const candidates = Array.from({ length: 17 }, (_, index) => ({ ...first, id: MemoryId(`m-${index}`) }))
    const result = await selectContinuumMemory(provider, { ...activeConfig, routeAbove: 17 }, { ...input, candidates })
    expect(result.selectedIds).toEqual(['m-0'])
    expect(result.evaluation.unscoredIds).toEqual(['m-16'])
    expect(provider.calls).toHaveLength(1)
  })

  it.each([
    { mode: 'local-only' as const },
    { mode: 'controlled' as const, approvedRemoteIds: ['other'], approvedRemoteDataClasses: ['workspace' as const] },
    { mode: 'controlled' as const, approvedRemoteIds: ['fake'], approvedRemoteDataClasses: ['public' as const] },
    { mode: 'cloud-approved' as const, approvedRemoteIds: ['fake'], approvedRemoteDataClasses: ['workspace' as const], cloudApproval: false },
  ])('refuses outbound requests under policy %j', async (privacyPolicy) => {
    const provider = fake()
    const result = await selectContinuumMemory(provider, { ...config, privacyPolicy }, input)
    expect(result).toMatchObject({ failure: 'privacy-denied', selectedIds: ['a', 'b'], evaluation: { request: null } })
    expect(provider.calls).toEqual([])
  })

  it('admits a provider that declares local execution under a local-only policy', async () => {
    const provider = fake([0, 1])
    const local: ContinuumJev = { ...provider,
      providerInfo: id => ({ id: id ?? 'fake', model: 'fake-model', endpoint: 'http://127.0.0.1:1', executionDomain: 'local' }) }
    const result = await selectContinuumMemory(local, { ...activeConfig, privacyPolicy: { mode: 'local-only' } }, input)
    expect(result).toMatchObject({ selectedIds: ['b'], evaluation: { reason: 'ranked' } })
    expect(provider.calls).toHaveLength(1)
    const network: ContinuumJev = { ...provider,
      providerInfo: id => ({ id: id ?? 'fake', model: 'fake-model', endpoint: 'http://gateway', executionDomain: 'network' }) }
    expect(await selectContinuumMemory(network, { ...config, privacyPolicy: { mode: 'local-only' } }, input)).toMatchObject({ failure: 'privacy-denied' })
    expect(provider.calls).toHaveLength(1)
  })

  it.each([null, [], ['secret']] as const)('denies unknown or unapproved session classification %j', async (sessionDataClasses) => {
    const provider = fake()
    expect(await selectContinuumMemory(provider, { ...config, sessionDataClasses }, input)).toMatchObject({ failure: 'privacy-denied' })
    expect(provider.calls).toEqual([])
  })

  it('propagates cancellation promptly even when the provider never settles', async () => {
    const abort = new AbortController()
    const provider: ContinuumJev = { ...fake(), decide: () => {
      abort.abort(new Error('stop now'))
      return new Promise(() => {})
    } }
    await expect(selectContinuumMemory(provider, activeConfig, input, abort.signal)).rejects.toThrow('stop now')
  })

  it('does not dispatch a prepared request invalidated at its durable checkpoint', async () => {
    const provider = fake()
    let current = true
    const result = await selectContinuumMemory(provider, config, { ...input, isCurrent: () => current }, undefined, async () => {
      current = false
      return SessionSeq(3)
    })
    expect(result).toMatchObject({ failure: 'invalidated', selectedIds: ['a', 'b'], evaluation: { preparedSeq: 3 } })
    expect(provider.calls).toEqual([])
  })

  it('counts the complete resolved request at its exact byte limit', async () => {
    const provider = fake()
    await selectContinuumMemory(provider, config, input)
    const bytes = Buffer.byteLength(JSON.stringify(provider.calls[0]))
    const exact = await selectContinuumMemory(provider, { ...config, maxRequestBytes: bytes }, input)
    expect(exact.outcome).toBe('jev')
    const blocked = await selectContinuumMemory(provider, { ...config, maxRequestBytes: bytes - 1 }, input)
    expect(blocked).toMatchObject({ failure: 'request-budget', selectedIds: ['a', 'b'], evaluation: { request: null } })
    expect(provider.calls).toHaveLength(2)
  })

  it('keeps all candidates on provider failure or a missing question answer', async () => {
    const provider = fake()
    const unknown: ContinuumJev = { ...provider, decide: async request => ({ kind: 'unknown', spec: provider.resolve(request), failure: { code: 'rate-limited', message: 'busy' } }) }
    expect(await selectContinuumMemory(unknown, config, input)).toMatchObject({ failure: 'rate-limited', selectedIds: ['a', 'b'] })
    const throwing: ContinuumJev = { ...provider, decide: async () => { throw new Error('provider failed') } }
    expect(await selectContinuumMemory(throwing, config, input)).toMatchObject({ failure: 'provider-error', selectedIds: ['a', 'b'] })
    const incomplete: ContinuumJev = { ...provider, decide: async request => ({ kind: 'ok', spec: provider.resolve(request), response: { model: 'fake', answers: {} } }) }
    expect(await selectContinuumMemory(incomplete, config, input)).toMatchObject({ failure: 'invalid-response', selectedIds: ['a', 'b'] })
  })

  it('distinguishes transient resolution failure from configuration or protocol errors', async () => {
    const provider = fake()
    const failing: ContinuumJev = { ...provider, resolve: () => { throw new Error('resolver unavailable') } }
    expect(await selectContinuumMemory(failing, config, input)).toMatchObject({ failure: 'resolve-error', selectedIds: ['a', 'b'] })
    for (const error of [new JevConfigurationError('missing endpoint'), new JevProtocolError('invalid request')]) {
      await expect(selectContinuumMemory({ ...provider, resolve: () => { throw error } }, config, input)).rejects.toBe(error)
    }
  })

  it('selects nothing in active mode when Reflex is turned off in settings', async () => {
    const provider = fake()
    const off = new JevDisabledError('Reflex is turned off in settings')
    for (const disabled of [{ ...provider, resolve: () => { throw off } }, { ...provider, decide: () => Promise.reject(off) }]) {
      expect(await selectContinuumMemory(disabled, activeConfig, input))
        .toMatchObject({ outcome: 'baseline', selectedIds: [], evaluation: { reason: 'provider-unavailable' } })
      expect(await selectContinuumMemory(disabled, config, input))
        .toMatchObject({ outcome: 'baseline', selectedIds: ['a', 'b'], evaluation: { reason: 'provider-unavailable' } })
    }
  })

  it('returns the full baseline after the batch deadline', async () => {
    const provider: ContinuumJev = { ...fake(), decide: () => new Promise(() => {}) }
    expect(await selectContinuumMemory(provider, { ...config, timeoutMs: 5 }, input)).toMatchObject({ failure: 'timeout', selectedIds: ['a', 'b'] })
  })

  it('propagates cancellation before dispatch and after a provider ignores cancellation', async () => {
    const controller = new AbortController()
    controller.abort(new Error('cancelled before'))
    await expect(selectContinuumMemory(fake(), config, input, controller.signal)).rejects.toThrow('cancelled before')
    const late = new AbortController()
    const provider = fake()
    const ignoring: ContinuumJev = { ...provider, decide: async (request) => {
      late.abort(new Error('cancelled during'))
      return provider.decide(request)
    } }
    await expect(selectContinuumMemory(ignoring, config, input, late.signal)).rejects.toThrow('cancelled during')
  })

  it('waits for the prepared receipt checkpoint and links the settled receipt to it', async () => {
    const provider = fake()
    let prepared = false
    const wrapped: ContinuumJev = { ...provider, decide: async (request, signal) => {
      expect(prepared).toBe(true)
      return provider.decide(request, signal)
    } }
    const result = await selectContinuumMemory(wrapped, config, input, undefined, async (receipt) => {
      expect(provider.calls).toEqual([])
      expect(receipt).toMatchObject({ outcome: 'unknown', evaluation: { phase: 'prepared', reason: 'prepared' } })
      expect(receipt.evaluation.request).toMatchObject({ providerId: 'fake', effort: 'high' })
      prepared = true
      return SessionSeq(12)
    })
    expect(result.evaluation.preparedSeq).toBe(12)
  })

  it('does not dispatch without checkpoint durability or when cancelled during preparation', async () => {
    const provider = fake()
    const unavailable = await selectContinuumMemory(provider, config, input, undefined, async () => undefined)
    expect(unavailable).toMatchObject({ failure: 'persistence-unavailable', selectedIds: ['a', 'b'] })
    const abort = new AbortController()
    await expect(selectContinuumMemory(provider, config, input, abort.signal, async () => {
      abort.abort(new Error('cancelled preparing'))
      return SessionSeq(1)
    })).rejects.toThrow('cancelled preparing')
    expect(provider.calls).toEqual([])
  })

  it('returns an empty active selection and preserves shadow fallback when Jev is not mounted', async () => {
    expect(await selectContinuumMemory(undefined, activeConfig, input)).toMatchObject({
      outcome: 'baseline', failure: 'provider-unavailable', selectedIds: [], evaluation: { reason: 'provider-unavailable' },
    })
    expect(await selectContinuumMemory(undefined, config, input)).toMatchObject({ outcome: 'baseline', selectedIds: ['a', 'b'] })
  })

  it.each([{ minConfidence: 0.8 }, { maxSelections: 1 }])('rejects legacy single-choice config %j', async (legacy) => {
    await expect(selectContinuumMemory(fake(), { ...config, ...legacy }, input)).rejects.toThrow('remove legacy')
  })

  it.each([{ timeoutMs: 0 }, { timeoutMs: 2 ** 31 }, { maxRequestBytes: 0 }])('rejects invalid limits %j', async (limits) => {
    await expect(selectContinuumMemory(fake(), { ...config, ...limits }, input)).rejects.toThrow('must be a positive')
  })

  it('reads historical receipts and records new evaluations without invoking Jev during replay', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const session = ctx.sessions.create(SessionId('continuum-receipt'))
    expect(latestContinuumMemoryDecision(session.snapshotEvents())).toBeUndefined()
    session.append('continuum/memory-decision', { version: 1, mode: 'active', selectedIds: [first.id], baselineIds: [first.id], outcome: 'jev', confidence: 0.95 })
    expect(latestContinuumMemoryDecision(session.snapshotEvents())?.confidence).toBe(0.95)
    session.append('user/message', createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'next user input' }] }), { surfaceOp: 'append' })
    expect(latestContinuumMemoryDecision(session.snapshotEvents())?.confidence).toBe(0.95)
    const provider = fake()
    const result = await selectContinuumMemory(provider, config, input)
    const event = recordContinuumMemoryDecision(session, result)
    expect(latestContinuumMemoryDecision(session.snapshotEvents())).toEqual(event.data)
    expect(event.data.evaluation?.response).toEqual(result.evaluation.response)
    expect(provider.calls).toHaveLength(1)
  })

  it('mounts an off profile without outbound approval and removes its selector on disposal', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const fiber = ctx.plugin(ContinuumJevPlugin, { mode: 'off' })
    await fiber
    const session = ctx.sessions.create(SessionId('continuum-off'))
    const selector = ctx.get('continuumMemorySelector')!
    const result = await selector.select({ session } as Agent, input, new AbortController().signal)
    expect(result.selectedIds).toEqual(['a', 'b'])
    expect(latestContinuumMemoryDecision(session.snapshotEvents())?.evaluation?.phase).toBe('settled')
    await fiber.dispose()
    expect(ctx.get('continuumMemorySelector')).toBeUndefined()
  })

  it('records an unknown prepared evaluation but makes no network call without a persistence backend', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const provider = fake()
    ctx.provide('jev', provider as never)
    await ctx.plugin(ContinuumJevPlugin, config)
    const session = ctx.sessions.create(SessionId('continuum-no-backend'))
    const result = await ctx.get('continuumMemorySelector')!.select({ session } as Agent, input, new AbortController().signal)
    expect(result).toMatchObject({ failure: 'persistence-unavailable', selectedIds: ['a', 'b'] })
    expect(provider.calls).toEqual([])
    const phases = session.snapshotEvents().flatMap(event => event.type === 'continuum/memory-decision' ? [event.data.evaluation?.phase] : [])
    expect(phases).toEqual(['prepared', 'settled'])
  })
})

describe('Continuum evidence decisions', () => {
  it('tells the judge when the user spoke, not when the event occurred, without changing the quote', async () => {
    const provider = fake()
    const candidates = [{ ...first, date: '2026-05-01', role: 'user' as const, excerpt: 'I paid last winter.' }, second]
    await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { ...input, candidates })
    const questions = provider.calls[0]!.questions
    expect(questions.m0?.instructions).toContain('User statement: 2026-05-01 (not the event date)')
    expect(questions.m0?.instructions).toContain('Candidate m0: «I paid last winter.»')
    expect(questions.m1?.instructions).not.toContain('2026-05-01')
    const plain = fake()
    await selectContinuumMemory(plain, activeConfig, { ...input, candidates })
    expect(plain.calls[0]!.questions.m0?.instructions).not.toContain('2026-05-01')
  })

  it('distinguishes a personal recommendation from a completed action or a request for a prior answer', async () => {
    const candidates = [
      { ...first, role: 'user' as const, excerpt: 'I have a balcony and plan to add shade. I prefer fragrant herbs.' },
      { ...second, role: 'assistant' as const, date: '2026-02-10', excerpt: 'Consider planting vegetables.' },
    ]
    const provider = fake([0.7, 0.69])
    const policy = { ...activeConfig, evidenceSelection: true }
    const query = 'Current Date: 2026/02/11\nQuestion: I am planning a garden. Any tips?\nAnswer:'
    const result = await selectContinuumMemory(provider, policy, { query, candidates })
    const questions = provider.calls[0]!.questions
    expect(questions.m0).toHaveProperty('criteria.true', expect.stringContaining('personalize'))
    expect(questions.m0?.instructions).toContain(candidates[0]!.excerpt)
    expect(questions.m1?.instructions).toContain('Assistant statement: 2026-02-10')
    expect(questions.m1).toHaveProperty('criteria.false', expect.stringContaining('assistant suggestion'))
    expect(result.selectedIds).toEqual(['a'])
    expect(provider.calls).toHaveLength(1)
    for (const question of ['What did you recommend last year?', 'What budget should I plan for seeds?']) {
      const old = fake()
      await selectContinuumMemory(old, policy, { query: question, candidates })
      expect(old.calls[0]?.questions.m0).toHaveProperty('criteria.true', expect.stringContaining('requested subject'))
    }
  })

  it('asks for one contribution to a spending total without changing the score gate or raw excerpt', async () => {
    const provider = fake([0.73, 0.69])
    const query = 'Current Date: 2026/01/15\nQuestion: How much total money have I spent on pottery this year?\nAnswer:'
    const candidates = [{ ...first, excerpt: 'I bought clay for $17.' }, { ...second, excerpt: 'I might buy a $50 kiln.' }]
    const result = await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { query, candidates })
    const question = provider.calls[0]?.questions.m0
    expect(question).toHaveProperty('criteria.true', expect.stringContaining('one completed purchase with an amount'))
    expect(question?.instructions).toContain('Candidate m0: «I bought clay for $17.»')
    expect(result.selectedIds).toEqual(['a'])
    expect(result.evaluation.policy?.minRelevance).toBe(0.7)
    expect(provider.calls).toHaveLength(1)
  })

  it.each([
    ['How many concerts have I attended?', 'one distinct occurrence'],
    ['这个月参加过几次展览？', 'one distinct occurrence'],
    ['How many days since I adopted my cat?', 'event date'],
    ['Which trip happened first?', 'event date'],
    ['What did my address change to?', 'earlier or later'],
    ['Compare the weight of my two bags.', 'one side'],
    ['今年在园艺上一共花了多少钱？', 'one completed purchase'],
    ['How much time did I spend painting?', 'duration'],
    ['How much exercise have I been averaging per day?', 'observed rate'],
    ['What was my average walking distance?', 'observed rate'],
    ['过去两周我平均每天走多远？', 'observed rate'],
    ['What average should I aim for?', 'requested subject'],
    ['Would you recommend a backpack for me?', 'personalize'],
    ['Should I choose a folding bike for my commute?', 'personalize'],
    ['How many minutes should I spend practicing?', 'duration'],
    ['What average should I aim for each week?', 'requested subject'],
    ['我想布置阳台，有什么建议？', 'personalize'],
    ['How many suggestions did I receive?', 'one distinct occurrence'],
    ['What advice did you give me yesterday?', 'requested subject'],
    ['你之前给我的建议是什么？', 'requested subject'],
    ['How much should I spend on lessons?', 'requested subject'],
    ['What was my last name?', 'requested subject'],
  ])('uses the requested unit of evidence for %s', async (query, rule) => {
    const provider = fake()
    await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { ...input, query })
    expect(provider.calls[0]?.questions.m0).toHaveProperty('criteria.true', expect.stringContaining(rule))
  })

  it('spends each relevance slot on a distinct excerpt before repeating one, without inventing a score', async () => {
    const provider = fake([0.99, 0.88])
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true,
      maxRerankCandidates: 2, maxCandidates: 2 } satisfies ContinuumJevConfig
    const duplicate = { ...second, excerpt: first.excerpt }
    const independent = { ...first, id: MemoryId('c'), excerpt: 'another observation' }
    const offered = { ...input, candidates: [first, duplicate, independent] }
    const result = await selectContinuumMemory(provider, policy, offered)
    expect(result.selectedIds).toEqual(['a', 'c'])
    expect(result.evaluation.questionBindings?.map(row => row.candidateId)).toEqual(['a', 'c'])
    expect(result.evaluation.unscoredIds).toEqual(['b'])
    expect(result.baselineIds).toEqual(['a', 'b', 'c'])
    expect(provider.calls[0]?.questions.m1?.instructions).toContain(independent.excerpt)
    expect(provider.calls).toHaveLength(1)
    const both = await selectContinuumMemory(provider, policy, { ...input, candidates: [first, duplicate] })
    expect(both.selectedIds).toEqual(['a', 'b'])
  })

  it('offers independent evidence before a restatement when all eight Web scoring slots are also selection slots', async () => {
    const statements = [
      'I paid $15 for the shuttle ticket on Monday.',
      'As I mentioned, I paid $15 for the shuttle ticket on Monday.',
      'I paid $15 for the shuttle ticket on Tuesday.',
      'I paid $19 for the shuttle ticket on Monday.',
      'I did not pay $15 for the shuttle ticket on Monday.',
      'Correction: I paid $15 for the shuttle ticket on Monday.',
      'Ari paid $15 for the shuttle ticket on Monday.',
      'I paid $15 for the shuttle ticket on Monday with a coupon.',
      'I paid $23 for lunch on Tuesday.',
    ]
    const candidates = statements.map((excerpt, i) => ({ ...first, id: MemoryId(`r${i}`), excerpt }))
    const offered = { query: 'What did I pay for the shuttle and lunch?', candidates,
      limits: { candidatePool: 'lexical', maxPool: 200, maxCandidates: 8, maxRerankCandidates: 8,
        admission: 'user-message', maxExcerptBytes: 2048, maxTotalBytes: 8192 } } as const
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true } satisfies ContinuumJevConfig
    const provider = fake([0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92])
    const result = await selectContinuumMemory(provider, policy, offered)
    const expected = ['r0', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8']
    expect(result.evaluation.questionBindings?.map(row => row.candidateId)).toEqual(expected)
    expect(result.selectedIds).toEqual(expected)
    expect(result.evaluation.unscoredIds).toEqual(['r1'])
    expect(result.baselineIds).toEqual(candidates.map(item => item.id))
    expect(provider.calls).toHaveLength(1)
    expect(Object.keys(provider.calls[0]!.questions)).toHaveLength(8)
    expect(provider.calls[0]?.questions.m7?.instructions).toContain('I paid $23 for lunch on Tuesday.')
    expect(JSON.stringify(provider.calls[0])).not.toContain('As I mentioned')
    const disabled = await selectContinuumMemory(provider, { ...policy, evidenceSelection: false }, offered)
    expect(disabled.selectedIds).toEqual(['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'])
    const shadow = await selectContinuumMemory(provider, { ...policy, mode: 'shadow' }, offered)
    expect(shadow.selectedIds).toEqual(candidates.map(item => item.id))
  })

  it('uses a freed slot for a missing topic before background with no query overlap, preserving both sources', async () => {
    const offered = { query: 'How much did I spend on the shuttle and lunch?', candidates: [
      { ...first, excerpt: 'I paid €15 for the shuttle.' },
      { ...first, id: MemoryId('b'), excerpt: 'I spent €15 on the shuttle.' },
      { ...first, id: MemoryId('c'), excerpt: 'I had a nice break at noon.' },
      { ...first, id: MemoryId('d'), excerpt: 'My lunch cost €23.' },
    ] }
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true,
      maxRerankCandidates: 2, maxCandidates: 2 } satisfies ContinuumJevConfig
    const provider = fake([0.95, 0.85])
    const small = await selectContinuumMemory(provider, policy, offered)
    expect(small.selectedIds).toEqual(['a', 'd'])
    expect(small.evaluation.questionBindings?.map(row => row.candidateId)).toEqual(['a', 'd'])
    expect(small.evaluation.unscoredIds?.toSorted()).toEqual(['b', 'c'])
    const roomy = await selectContinuumMemory(fake([0.95, 0.85, 0.1, 0.83]),
      { ...policy, maxRerankCandidates: 4, maxCandidates: 4 }, offered)
    expect(roomy.evaluation.questionBindings?.map(row => row.candidateId)).toEqual(['a', 'b', 'c', 'd'])
    expect(roomy.selectedIds).toEqual(['a', 'b', 'd'])
  })

  it('does not spend a freed slot on a matching date header and keeps reversible roles distinct', async () => {
    const candidates = [
      'Kira taught Lee a drum rhythm.',
      'Lee taught Kira a drum rhythm.',
      'As we said: Lee taught Kira a drum rhythm!',
      'Session Date: 2024/11/18 (Mon) 12:00\nI bought an umbrella.',
      'Lee took piano lessons from Morgan.',
    ].map((excerpt, i) => ({ ...first, id: MemoryId(`topic${i}`), excerpt }))
    const result = await selectContinuumMemory(fake([0.98, 0.93, 0.77]), {
      ...activeConfig, selection: 'rank', evidenceSelection: true, maxCandidates: 3, maxRerankCandidates: 3,
    }, { query: 'Current Date: 2024/11/18 (Mon) 12:00\nQuestion: Who taught Lee drum and piano?\nAnswer:', candidates })
    expect(result.selectedIds).toEqual(['topic0', 'topic1', 'topic4'])
    expect(result.evaluation.unscoredIds?.toSorted()).toEqual(['topic2', 'topic3'])
  })

  it('prefers a different purchase to a repeated clause but never loses the other scored receipt', async () => {
    const candidates = [
      'I paid $15 for entry. I also got a new set of seat covers installed, which were $40.',
      'Speaking of cars, I recently got a new set of seat covers installed, which were $40. They are bright.',
      'I bought car mats for $40.',
    ].map((excerpt, i) => ({ ...first, id: MemoryId(`item${i}`), excerpt }))
    const result = await selectContinuumMemory(fake([0.99, 0.98, 0.73]), {
      ...activeConfig, evidenceSelection: true, maxRerankCandidates: 3, maxCandidates: 2,
    }, { query: 'How much did I spend on my car?', candidates })
    expect(result.selectedIds).toEqual(['item0', 'item2'])
    expect(result.evaluation.rankedIds).toEqual(['item0', 'item1', 'item2'])
  })

  it('uses a limited selection for complementary costs rather than another copy of the same expense', async () => {
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true, minRelevance: 0.6,
      maxRerankCandidates: 4, maxCandidates: 2 } satisfies ContinuumJevConfig
    const costs = { query: 'How much did I spend on the fare and lunch?', candidates: [
      { ...first, excerpt: 'I paid 15 euros for the fare to town.' },
      { ...second, excerpt: 'I paid 15 euros for the fare to town yesterday.' },
      { ...first, id: MemoryId('c'), excerpt: 'Lunch cost 8 euros.' },
      { ...first, id: MemoryId('d'), excerpt: 'A new museum opened.' },
    ] }
    const provider = fake([0.99, 0.98, 0.72, 0.08])
    const combined = await selectContinuumMemory(provider, policy, costs)
    expect(combined.selectedIds).toEqual(['a', 'c'])
    expect(combined.evaluation.rankedIds).toEqual(['a', 'b', 'c', 'd'])
    expect(combined.evaluation.questionBindings?.map(row => row.candidateId)).toEqual(['a', 'b', 'c', 'd'])
    expect(provider.calls).toHaveLength(1)
    const roomy = await selectContinuumMemory(provider, { ...policy, maxCandidates: 4 }, costs)
    expect(roomy.selectedIds).toEqual(['a', 'b', 'c'])
    const legacy = await selectContinuumMemory(provider, { ...policy, evidenceSelection: false }, costs)
    expect(legacy.selectedIds).toEqual(['a', 'b'])
  })

  it('protects a strong direct hit from draft order and never bypasses a failed category request', async () => {
    const policy = { ...activeConfig, evidenceSelection: true, protectLexicalRecall: true } satisfies ContinuumJevConfig
    const provider = fake()
    const direct = { ...input, candidates: [{ ...first, score: 1 }, { ...second, score: 10 }],
      limits: { candidatePool: 'hybrid', maxCandidates: 1, maxRerankCandidates: 1, maxPool: 2, admission: 'user-message',
        maxTotalBytes: 512, maxExcerptBytes: 128 },
      expandL1: async () => { throw new Error('No L1 categories to expand') },
    } satisfies Parameters<typeof selectContinuumMemory>[2]
    const result = await selectContinuumMemory({ ...provider, decide: async (request) => {
      if (request.questions.r0) return fake(Array.from({ length: 16 }, () => 0)).decide(request)
      return fake([0.95]).decide(request)
    } }, policy, direct)
    expect(result.selectedIds).toEqual(['b'])
    expect(result.evaluation.unscoredIds).toEqual(['a'])
    const failed = await selectContinuumMemory({ ...provider, decide: async request => request.questions.r0
      ? { kind: 'unknown', spec: provider.resolve(request), failure: { code: 'http', status: 502, message: 'bad gateway' } }
      : provider.decide(request) }, policy, direct)
    expect(failed).toMatchObject({ failure: 'http', selectedIds: [], evaluation: { failureStage: 'routing', httpStatus: 502 } })
    expect(provider.calls).toEqual([])
  })

  it('scores direct hits after a successful empty route but never treats failure as an empty category', async () => {
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true, protectLexicalRecall: true,
      routeAbove: 1, tags: [{ id: 'office', label: 'Office', description: 'Office documents' }] } satisfies ContinuumJevConfig
    const provider = fake()
    const routed: ContinuumJev = { ...provider, decide: async (request) => {
      provider.calls.push(request)
      return fake([request.questions.r0 ? 0.01 : 0.95]).decide(request)
    } }
    const offered = { ...input, candidates: [first, { ...second, score: 0 }] }
    const result = await selectContinuumMemory(routed, policy, offered)
    expect(result.selectedIds).toEqual(['a'])
    expect(result.evaluation).toMatchObject({
      l1Gate: { outcome: 'empty-categories', excludedIds: ['b'] }, questionBindings: [{ key: 'm0', candidateId: 'a' }],
    })
    expect(provider.calls.map(request => Object.keys(request.questions))).toEqual([['r0'], ['m0']])
    const empty = await selectContinuumMemory(routed, policy, {
      ...input, candidates: offered.candidates.map(item => ({ ...item, score: 0 })),
    })
    expect(empty).toMatchObject({ selectedIds: [], evaluation: { emptyReason: 'empty-categories', request: null } })
    expect(provider.calls).toHaveLength(3)
    const absent = await selectContinuumMemory(routed, policy, { ...input, candidates: [] })
    expect(absent.evaluation).toMatchObject({ reason: 'empty', emptyReason: 'no-candidates' })
    const unavailable = await selectContinuumMemory({ ...provider, decide: async () => { throw new Error('not available') } }, policy, offered)
    expect(unavailable).toMatchObject({ selectedIds: [], evaluation: { reason: 'provider-error', failureStage: 'routing' } })
    expect(unavailable.evaluation).not.toHaveProperty('emptyReason')
  })

  it('keeps the relevance floor in evidence selection and never substitutes an unscored candidate', async () => {
    const policy = { ...activeConfig, selection: 'rank', evidenceSelection: true, minRelevance: 0.4,
      maxRerankCandidates: 2, maxCandidates: 2 } satisfies ContinuumJevConfig
    const offered = { ...input, candidates: [...input.candidates, { ...first, id: MemoryId('unscored') }] }
    const weak = await selectContinuumMemory(fake([0.003, 0.01]), policy, offered)
    expect(weak.selectedIds).toEqual([])
    expect(weak.evaluation).toMatchObject({
      reason: 'ranked', emptyReason: 'below-min-relevance', unscoredIds: ['unscored'], policy: { evidenceSelection: true },
    })
    const settled = await selectContinuumMemory(fake([0.4, 0.39]), policy, offered)
    expect(settled.selectedIds).toEqual(['a'])
    expect(settled.evaluation).not.toHaveProperty('emptyReason')
    const shadow = await selectContinuumMemory(fake([0.1, 0.3]), { ...policy, mode: 'shadow' }, offered)
    expect(shadow.selectedIds).toEqual(['a', 'b', 'unscored'])
  })

  it.each([
    ['How many new members joined my club?', 'We plan a party for Kai, who joined last spring.', 'reported event'],
    ['How long have I kept fish?', 'I have kept fish for a year. Can you suggest a larger tank?', 'stated elapsed time'],
  ])('asks for a single supporting clause rather than the full answer to %s', async (query, excerpt, rule) => {
    const provider = fake([0.71, 0.21])
    const candidates = [{ ...first, excerpt }, { ...second, excerpt: 'I might arrange something next year.' }]
    const result = await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { query, candidates })
    expect(provider.calls[0]?.questions.m0).toHaveProperty('criteria.true', expect.stringContaining(rule))
    expect(provider.calls[0]?.questions.m0?.instructions).toContain(`Candidate m0: «${excerpt}»`)
    expect(result.selectedIds).toEqual(['a'])
    expect(provider.calls).toHaveLength(1)
  })

  it('requests partial duration evidence for a total without transferring a missing value', async () => {
    const provider = fake([0.02, 0.9])
    const query = 'How many days in total did I spend in Bergen and Oslo?'
    const candidates = [{ ...first, excerpt: 'I visited Bergen with family.' }, { ...second, excerpt: 'Our trip lasted six days.' }]
    const result = await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { query, candidates })
    expect(provider.calls).toHaveLength(1)
    expect(provider.calls[0]?.questions.m0?.instructions).toContain('one part of the total')
    expect(provider.calls[0]?.questions.m1?.instructions).toContain('Do not transfer values')
    expect(result.selectedIds).toEqual(['b'])
  })

  it('requires a link to the requested entity instead of borrowing a missing place from the question', async () => {
    const query = 'How long did I rent my studio in Brighton?'
    const candidates = [
      { ...first, excerpt: 'I rented a studio in Leeds for two years.' },
      { ...second, excerpt: 'I moved to a new studio in April.' },
    ]
    const provider = fake([0.2, 0.6])
    const result = await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, { query, candidates })
    for (const question of Object.values(provider.calls[0]!.questions)) {
      expect(question.instructions).toContain('Do not transfer values between similar subjects')
      expect(question).toHaveProperty('criteria.false', expect.stringContaining('missing location'))
    }
    expect(result.selectedIds).toEqual([])
    expect(result.evaluation.questionBindings).toHaveLength(2)
  })

  it('keeps asserted facts inside a request separate from the action being considered', async () => {
    const provider = fake([0.91, 0.04])
    const candidates = [
      { ...first, role: 'user' as const, excerpt: 'Which case should I buy for my walnut viola?' },
      { ...second, role: 'assistant' as const, date: '2026-01-12', excerpt: 'You could try a maple case.' },
    ]
    const result = await selectContinuumMemory(provider, { ...activeConfig, evidenceSelection: true }, {
      query: 'What wood is my viola made of?', candidates,
    })
    const questions = provider.calls[0]!.questions
    expect(questions.m0?.instructions).toContain('User statement')
    expect(questions.m0?.instructions).toContain('facts embedded in a question')
    expect(questions.m0).toHaveProperty('criteria.true', expect.stringContaining('attribute'))
    expect(questions.m1?.instructions).toContain('Assistant statement: 2026-01-12 (not the event date)')
    expect(questions.m1?.instructions).toContain('does not establish a user action')
    expect(result.selectedIds).toEqual(['a'])
    expect(provider.calls).toHaveLength(1)
  })

  it('asks for matching subjects and factual status in the same request without excluding partial evidence or corrections', async () => {
    const candidates = [
      'I kept a violin for six years.',
      'A fiddle arrived from my aunt in June.',
      'I plan to buy a viola next year.',
      'You could consider renting a viola for two years.',
      'Correction: the viola was a gift, not a rental.',
      'My viola came from a local workshop.',
    ].map((excerpt, index) => ({ ...first, id: MemoryId(`f${index}`), excerpt }))
    const offered = { query: 'How long have I owned a viola?', candidates }
    const provider = fake([0.08, 0.1, 0.2, 0.21, 0.9, 0.82])
    const policy = { ...activeConfig, evidenceSelection: true }
    const result = await selectContinuumMemory(provider, policy, offered)
    expect(provider.calls).toHaveLength(1)
    const questions = provider.calls[0]!.questions
    expect(Object.keys(questions)).toHaveLength(6)
    for (const [index, candidate] of candidates.entries()) {
      const instructions = questions[`m${index}`]?.instructions
      expect(instructions).toContain(`Query: «${offered.query}»`)
      expect(instructions).toContain(`Candidate m${index}: «${candidate.excerpt}»`)
      expect(instructions).toContain('same person, object or event')
      expect(instructions).toContain('partial evidence')
      expect(instructions).toContain('synonyms')
      expect(instructions).toContain('corrections')
      expect(instructions).toContain('plans or suggestions')
      expect(instructions).toContain('completed actions')
    }
    expect(result.selectedIds).toEqual(['f4', 'f5'])
    const legacy = fake()
    await selectContinuumMemory(legacy, activeConfig, offered)
    expect(legacy.calls[0]?.questions.m0?.instructions).toContain('It need not answer the query alone')
  })

  it('attributes an HTTP failure to the actual stage without retaining the provider message', async () => {
    const provider = fake()
    const failing: ContinuumJev = { ...provider, decide: async request => ({
      kind: 'unknown', spec: provider.resolve(request), failure: { code: 'http', status: 503, message: 'private upstream detail' },
    }) }
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const session = ctx.sessions.create(SessionId('failed-decision'))
    for (const [routeAbove, failureStage] of [[1, 'routing'], [2, 'relevance']] as const) {
      const result = await selectContinuumMemory(failing, { ...activeConfig, routeAbove }, input)
      recordContinuumMemoryDecision(session, result)
      const receipt = latestContinuumMemoryDecision(session.snapshotEvents())
      expect(receipt).toMatchObject({
        failure: 'http', selectedIds: [], evaluation: { phase: 'settled', reason: 'provider-error', failureStage, httpStatus: 503 },
      })
      expect(JSON.stringify(receipt)).not.toContain('private upstream detail')
    }
    const admission = await admitContinuumMemory(failing, activeConfig, { candidates: [{ id: first.id, content: first.excerpt }] })
    expect(admission).toMatchObject({ failure: 'http', failureStage: 'admission', httpStatus: 503 })
    expect(JSON.stringify(admission)).not.toContain('private upstream detail')
  })
})

describe('Active Continuum selection modes', () => {
  it.each([{}, { selection: 'rank' }, { selection: 'threshold' }] as const)('accepts an active call with selection %j', async (selection) => {
    const provider = fake([0.2, 0.9])
    const result = await selectContinuumMemory(provider, { ...config, mode: 'active', ...selection }, input)
    expect(result).toMatchObject({ mode: 'active', outcome: 'jev' })
    expect(provider.calls).toHaveLength(1)
  })

  it('keeps every scored candidate in rank mode regardless of score', async () => {
    const result = await selectContinuumMemory(fake([0.2, 0.9]), { ...config, mode: 'active' }, input)
    expect(result.selectedIds).toEqual(['b', 'a'])
    expect(result.evaluation.policy).toMatchObject({ selection: 'rank' })
  })

  it.each<[string, string, (provider: ContinuumJev) => ContinuumJev]>([
    ['provider-error', 'provider-error', provider => ({ ...provider, decide: async () => { throw new Error('provider failed') } })],
    ['rate-limited', 'provider-error', provider => ({ ...provider, decide: async request => ({
      kind: 'unknown', spec: provider.resolve(request), failure: { code: 'rate-limited', message: 'busy' },
    }) })],
    ['timeout', 'provider-error', provider => ({ ...provider, decide: () => new Promise(() => {}) })],
    ['invalid-response', 'provider-error', provider => ({ ...provider, decide: async request => ({
      kind: 'ok', spec: provider.resolve(request), response: { model: 'fake', answers: {} },
    }) })],
    ['resolve-error', 'provider-error', provider => ({ ...provider, resolve: () => { throw new Error('provider could not resolve') } })],
  ])('selects nothing when an active relevance batch settles with %s', async (failure, reason, provider) => {
    const active = { ...activeConfig, ...(failure === 'timeout' ? { timeoutMs: 5 } : {}) }
    const result = await selectContinuumMemory(provider(fake()), active, input)
    expect(result).toMatchObject({ outcome: 'unknown', failure, baselineIds: ['a', 'b'], evaluation: { phase: 'settled', reason } })
    expect(result.selectedIds).toEqual([])
  })

  it.each([
    ['privacy-denied', { privacyPolicy: { mode: 'local-only' } }],
    ['request-budget', { maxRequestBytes: 1 }],
  ] as const)('selects nothing when %s prevents the active relevance call', async (reason, overrides) => {
    const provider = fake()
    const result = await selectContinuumMemory(provider, { ...activeConfig, ...overrides }, input)
    expect(provider.calls).toEqual([])
    expect(result).toMatchObject({ outcome: 'unknown', failure: reason, evaluation: { phase: 'settled', reason, request: null } })
    expect(result.selectedIds).toEqual([])
  })

  it('selects nothing when a durable checkpoint invalidates the active relevance request', async () => {
    const provider = fake()
    let current = true
    const result = await selectContinuumMemory(provider, activeConfig, { ...input, isCurrent: () => current }, undefined, async () => {
      current = false
      return SessionSeq(3)
    })
    expect(provider.calls).toEqual([])
    expect(result).toMatchObject({ outcome: 'unknown', failure: 'invalidated', evaluation: { reason: 'invalidated', preparedSeq: 3 } })
    expect(result.selectedIds).toEqual([])
  })

  it('keeps a historical single-choice receipt readable but does not let it inject context', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const session = ctx.sessions.create(SessionId('legacy-recall-receipt'))
    const receipt = session.append('continuum/memory-decision', {
      version: 1, mode: 'active', selectedIds: [first.id], baselineIds: [first.id], outcome: 'jev', confidence: 0.95,
    })
    const store = new MemoryRecordStore()
    store.create({ id: first.id, kind: 'fact', scope: 'workspace', content: 'Migration is scheduled Friday.',
      sourceRefs: [{ sessionId: SessionId('legacy-recall-source'), eventSeq: SessionSeq(0) }] })
    const controller = new ContinuumMemoryController(store, { enabled: true, mode: 'active', reflexMounted: true })
    const consumed: (typeof receipt.data)[] = []
    installContinuumMemoryControllerContext(ctx, () => controller, () => ({ scopes: ['workspace'] }),
      { maxCandidates: 2, maxExcerptBytes: 100, maxTotalBytes: 512 },
      () => ({ select: async () => {
        const decision = latestContinuumMemoryDecision(session.snapshotEvents())!
        consumed.push(decision)
        return decision
      } }))
    const user = createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'When is migration scheduled?' }] })
    const result = await agentEvents(ctx, { session } as Agent).waterfall('agent/pre-step', {
      messages: [user], turn: 1, step: 1, signal: new AbortController().signal,
    }, async () => ({ kind: 'enter' as const, messages: [user] }))
    expect(consumed).toEqual([receipt.data])
    expect(session.snapshotEvents().filter(event => event.type === 'continuum/memory-decision')).toEqual([receipt])
    expect(result).toMatchObject({ kind: 'enter', messages: [user] })
  })
})

describe('Continuum decision receipt recall attribution', () => {
  it('records the pre-step recall id on both the prepared and settled receipt', async () => {
    const provider = fake([0.9])
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const session = ctx.sessions.create(SessionId('decision-recall'))
    let prepared: ReturnType<typeof recordContinuumMemoryDecision>['data'] | undefined
    const result = await selectContinuumMemory(provider, config, {
      query: 'migration', recallId: 'recall-7',
      candidates: [{ ...first, id: MemoryId('a') }],
    }, undefined, async (receipt) => {
      const appended = recordContinuumMemoryDecision(session, receipt)
      prepared = appended.data
      return appended.seq
    })
    const settled = recordContinuumMemoryDecision(session, result).data
    expect(prepared).toMatchObject({ recallId: 'recall-7', evaluation: { recallId: 'recall-7', phase: 'prepared' } })
    expect(settled).toMatchObject({ recallId: 'recall-7', evaluation: { recallId: 'recall-7', phase: 'settled' } })
    expect(latestContinuumMemoryDecision(session.snapshotEvents())?.recallId).toBe('recall-7')
  })

  it('omits the recall id for a caller outside a pre-step recall instead of inventing one', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(SessionStore)
    const session = ctx.sessions.create(SessionId('decision-no-recall'))
    const result = await selectContinuumMemory(fake([0.9]), config, { query: 'migration', candidates: [first] })
    const data = recordContinuumMemoryDecision(session, result).data
    expect(data.recallId).toBeUndefined()
    expect(data.evaluation?.recallId).toBeUndefined()
  })
})
