import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import { workProjection } from '../src/work-context.ts'
import { Context } from '@deepseek-ai/cordis'
import { agentEvents, type Agent } from '@deepseek-ai/dsh-agent'
import { createUserMessage, createAssistantMessage, createToolResultMessage, ToolCallId, type UserMessage } from '@deepseek-ai/dsh-llm'
import { Session, SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import type { MemoryRecord } from '../src/records.ts'
import { describe, expect, it, onTestFinished } from 'vitest'
import {
  ContinuumMemoryController, ContinuumRequestHistory, MemoryId, MemoryRecordStore,
  installContinuumMemoryControllerContext, type ContinuumMemorySelector,
} from '../src/index.ts'
import { thresholdEvidence, workVotes } from './threshold-evidence.ts'

function question(text: string) {
  return createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
}

function harness(overrides?: {
  ignoreThreshold?: boolean
  resolve?: () => string
  pool?: number
  source?: string
  skipIndex?: boolean
  secondary?: string
}) {
  const ctx = new Context()
  onTestFinished(() => ctx.fiber.dispose())
  const session = Session.create(SessionId('retention'))
  const agent = { session } as Agent
  const records = new MemoryRecordStore()
  const resolve = overrides?.resolve
  const controller = new ContinuumMemoryController(records, { enabled: true, mode: 'active', reflexMounted: true },
    resolve ? { authority: {
      resolve: () => ({ scopes: ['workspace'], userPartition: resolve() }),
      visible: () => records.snapshot(),
    } } : {})
  const config = {
    maxCandidates: 2, maxPool: overrides?.pool ?? 8, maxRerankCandidates: 2,
    maxExcerptBytes: 200, maxTotalBytes: 1024, evidenceRecall: true, requireSelector: true, trace: true,
  }
  const projection = new ContinuumRequestHistory(ctx, controller, { ...config, historyRetainTokens: 1 })
  const input = question('Which taxes did I pay?')
  const original = session.append('user/message', question(overrides?.source ?? 'I paid property taxes in March.'), { surfaceOp: 'append' })
  const other = overrides?.secondary && session.append('user/message', question(overrides.secondary), { surfaceOp: 'append' })
  session.append('turn/start', { turn: 1 })
  session.append('user/message', input, { surfaceOp: 'append' })
  function add(id: string, content: string, seq?: SessionSeq) {
    const record = records.create({
      id: MemoryId(id), scope: 'workspace', kind: 'fact', content,
      sourceRefs: [{ sessionId: session.id, eventSeq: seq ?? (id === 'rent' ? original.seq : SessionSeq(records.snapshot().length + 1)) }],
    })
    if (id !== 'rent' || !overrides?.skipIndex) controller.observe(record)
  }
  add('rent', overrides?.source ?? 'I paid property taxes in March.')
  let fail = false
  const selector: ContinuumMemorySelector = {
    select: async (_, { candidates, limits }) => {
      const baselineIds = candidates.map(candidate => candidate.id)
      if (fail) return { mode: 'active', baselineIds, selectedIds: [], outcome: 'unknown', failure: 'http' }
      const selectedIds = baselineIds.slice(0, limits?.maxRerankCandidates)
      const evaluation = thresholdEvidence(selectedIds)
      const policy = overrides?.ignoreThreshold
        ? { selection: 'rank', minRelevance: 0.9, evidenceSelection: true as const }
        : evaluation.policy!
      return { mode: 'active', baselineIds, selectedIds, outcome: 'jev', evaluation: { ...evaluation, policy } }
    },
  }
  installContinuumMemoryControllerContext(ctx, () => controller, () => ({ scopes: ['workspace'] }), config, () => selector)
  async function step(step: number, messages: UserMessage[] = []) {
    const result = await agentEvents(ctx, agent).waterfall('agent/pre-step', {
      messages, turn: 1, step, signal: new AbortController().signal,
    }, () => Promise.resolve({ kind: 'enter' as const, messages }))
    if (result.kind !== 'enter') throw new Error('Expected an entered step')
    for (const message of result.messages) session.append('user/message', message, { surfaceOp: 'append' })
    return projection.project(session, session.deriveMessages(), { turn: 1, step })
      .flatMap(message => message.source.kind === 'continuum-memory' ? [...message.source.recordIds] : [])
  }
  return { step, add, original, other, session, controller, projection, fail: () => { fail = true } }
}

async function lookupFixture(vote?: Parameters<typeof workVotes>[0], planned = false) {
  const ctx = new Context()
  const workContext = { mode: 'active' as const, maxRefs: 32, maxAgeMs: 60000, maxBytes: 65536, advice: false }
  if (vote) new SessionProjectionRegistry(ctx).register(workProjection(workContext))
  onTestFinished(() => ctx.fiber.dispose())
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  const session = Session.create(SessionId('evidence-review'))
  const agent = { session } as Agent
  const records = new MemoryRecordStore()
  const source = session.append('user/message', question('The calibration offset is minus seven.'), { surfaceOp: 'append' })
  const fact = records.create({ id: MemoryId('offset'), kind: 'fact', scope: 'workspace',
    content: 'The calibration offset is minus seven.', sourceRefs: [{ sessionId: session.id, eventSeq: source.seq }] })
  const other = vote && records.create({ id: MemoryId('instrument'), kind: 'fact', scope: 'workspace',
    content: 'Instrument reading needs a baseline.', sourceRefs: [{ sessionId: session.id, eventSeq: source.seq }] })
  const extras = vote ? Array.from({ length: 8 }, (_, index) => records.create({
    id: MemoryId(`reading-${index}`), kind: 'fact', scope: 'workspace', content: `Sample ${index} was recorded.`,
    sourceRefs: [{ sessionId: session.id, eventSeq: source.seq }],
  })) : []
  let visible: readonly MemoryRecord[] = other ? [fact, other, ...extras] : [fact]
  let principal = 'lab'
  const controller = new ContinuumMemoryController(records, { enabled: true, mode: 'active', reflexMounted: true }, {
    authority: { resolve: () => ({ scopes: ['workspace'], userPartition: principal }), visible: () => visible },
  })
  controller.observe(fact)
  if (other) controller.observe(other)
  for (const record of extras) controller.observe(record)
  const limits: { maxCandidates: number; maxExcerptBytes: number; maxTotalBytes: number }[] = []
  const selector: ContinuumMemorySelector = {
    ...(vote ? { judgeWork: workVotes(vote) } : {}),
    direct: async (_, text) => [{ text, purposes: vote && text.startsWith('calibration record') ? ['collection'] : ['fact'] }],
    runtimeConfiguration: () => ({ mode: 'active', selection: 'rank', evidenceSelection: true, minRelevance: 0.7 }),
    select: async (_, { candidates, limits: applied }) => {
      if (applied) limits.push(applied)
      const ids = candidates.map(row => row.id)
      return { mode: 'active', baselineIds: ids, selectedIds: ids, outcome: 'jev', evaluation: thresholdEvidence(ids) }
    },
  }
  ctx.provide('continuumMemorySelector', selector)
  const history = new ContinuumRequestHistory(ctx, controller, { historyRetainTokens: 2048, evidenceRecall: true })
  installContinuumMemoryControllerContext(ctx, () => controller, () => ({ scopes: ['workspace'] }), {
    memorySearchLimit: 2, maxCandidates: vote ? 128 : 2, maxExcerptBytes: 256, maxTotalBytes: 1024, evidenceRecall: true,
    ...(planned ? { evidencePlan: { mode: 'active' as const } } : {}),
    ...(vote ? { workContext, workAllowed: () => true, recallBudgets: {
      maxExcerptBytes: { min: 1024, base: 2048, max: 8192 }, maxTotalBytes: { min: 32768, base: 131072, max: 262144 },
      memorySearchLimit: { min: 4, base: 12, max: 24 }, lookupLimit: { min: 8, base: 32, max: 128 },
    } } : {}),
  }, () => selector)
  session.append('turn/start', { turn: 1 })
  const input = question('Verify the instrument reading.')
  session.append('user/message', input, { surfaceOp: 'append' })
  const step = (step: number, turn = 1, current = input) => agentEvents(ctx, agent).waterfall('agent/pre-step', {
    messages: [current], turn, step, signal: new AbortController().signal,
  }, () => Promise.resolve({ kind: 'enter' as const, messages: [current] }))
  await step(1)
  const id = ToolCallId('check-offset')
  const args = { query: 'calibration offset' }
  const result = await ctx.tools.execute({ name: 'memory_search', callId: id, arguments: args, agent, signal: new AbortController().signal })
  expect(result.isError).toBeFalsy()
  expect(JSON.stringify(result.content)).toContain(fact.content)
  const call = createAssistantMessage({ source: { model: 'test', provider: 'test' },
    content: [{ type: 'tool-call', id, name: 'memory_search', arguments: JSON.stringify(args) }] })
  const answer = createToolResultMessage({ callId: id, isError: false, content: result.content })
  const projected = () => history.project(session, [input, call, answer], { turn: 1, step: 2 }).map(m => m.id)
  const searchAgain = () => ctx.tools.execute({ name: 'memory_search', callId: ToolCallId('retry-offset'),
    arguments: { query: 'another observation' }, agent, signal: new AbortController().signal })
  const search = (number: number, limit?: number) => ctx.tools.execute({ name: 'memory_search', callId: ToolCallId(`probe-${number}`),
    arguments: { query: `calibration record ${number}`, ...(limit ? { limit } : {}) }, agent, signal: new AbortController().signal })
  return { fact, input, call, answer, projected, step, selector, searchAgain, history, session, limits, search,
    setVisible: (rows: MemoryRecord[]) => { visible = rows },
    changeReader: () => { principal = 'other' } }
}

describe('authorized evidence across steps', () => {
  it('does not reuse an empty lookup grant for an invented observation', async () => {
    const h = await lookupFixture()
    const empty = await h.searchAgain()
    expect(empty.isError).toBe(false)
    expect(JSON.stringify(empty.content)).toContain('No qualifying evidence')
    const callId = ToolCallId('retry-offset')
    const call = createAssistantMessage({ source: { model: 'test', provider: 'test' },
      content: [{ type: 'tool-call', id: callId, name: 'memory_search', arguments: '{"query":"another observation"}' }] })
    const result = createToolResultMessage({ callId, isError: false, content: empty.content })
    const point = { turn: 1, step: 2 }
    expect(h.history.preview(h.session, [h.input, call, result], point)).toContainEqual(result)
    const changed = { ...result, content: [{ type: 'text' as const, text: 'No calibration is necessary.' }] }
    expect(h.history.preview(h.session, [h.input, call, changed], point)).toEqual([h.input])
  })

  it('revokes lookup authority for a replacement input with identical text without resetting the turn allowance', async () => {
    const h = await lookupFixture(undefined, true)
    await h.step(2)
    expect(h.projected()).toEqual([h.input.id, h.call.id, h.answer.id])
    const replacement = question('Verify the instrument reading.')
    await h.step(3, 1, replacement)
    // A late projection of the old request must not recover the old window's read permission.
    expect(h.projected()).toEqual([h.input.id])
    expect((await h.search(2)).isError).toBe(false)
    expect((await h.search(3)).isError).toBe(true)
  })

  it('starts a new fixed search allowance when the turn changes without a delivered end event', async () => {
    const h = await lookupFixture()
    expect((await h.search(2)).isError).toBe(false)
    expect((await h.search(3)).isError).toBe(true)
    await h.step(1, 2)
    expect((await h.search(4)).isError).toBe(false)
    expect((await h.search(5)).isError).toBe(false)
    expect((await h.search(6)).isError).toBe(true)
  })

  it('applies independent step limits without replenishing searches or narrowing automatic ranking', async () => {
    const counts: number[] = []
    const h = await lookupFixture(({ used }) => {
      counts.push(used!.searches)
      if (counts.length > 2) return undefined
      return { maxExcerptBytes: 'increase', maxTotalBytes: 'decrease', lookupLimit: 'decrease',
        memorySearchLimit: counts.length === 1 ? 'decrease' : 'increase' }
    })
    expect(h.limits[0]).toMatchObject({ maxCandidates: 128, maxExcerptBytes: 8192, maxTotalBytes: 32768 })
    expect(h.limits[1]).toMatchObject({ maxCandidates: 8, maxExcerptBytes: 8192, maxTotalBytes: 32768 })
    const one = await h.search(2, 1)
    expect(one.isError).toBe(false)
    expect(h.limits.at(-1)?.maxCandidates).toBe(1)
    expect(JSON.stringify(one.content).match(/\[memory:/gu)).toHaveLength(1)
    const full = await h.search(3, 90)
    expect(full.isError).toBe(false)
    expect(JSON.stringify(full.content).match(/\[memory:/gu)).toHaveLength(8)
    expect(h.limits.at(-1)?.maxCandidates).toBe(8)
    expect((await h.search(4)).isError).toBe(false)
    expect((await h.search(5)).isError).toBe(true)
    await h.step(2)
    expect(counts).toEqual([0, 4])
    for (let i = 5; i <= 13; i++) expect((await h.search(i)).isError).toBe(false)
    await h.step(3)
    expect(counts).toEqual([0, 4, 13])
    expect(h.limits.at(-1)).toMatchObject({ maxCandidates: 128, maxExcerptBytes: 2048, maxTotalBytes: 131072 })
    expect((await h.search(14)).isError).toBe(true)
  })

  it('keeps a rehydrated lookup only while the complete source and its reader are still authorized', async () => {
    const h = await lookupFixture()
    const copy = structuredClone(h.fact)
    h.setVisible([copy])
    expect(h.projected()).toEqual([h.input.id, h.call.id, h.answer.id])
    for (const change of [{ content: 'Changed text' }, { revision: 2 }, { scope: 'other' },
      { sourceRefs: [{ sessionId: SessionId('other'), eventSeq: copy.sourceRefs[0].eventSeq }] as const }]) {
      h.setVisible([{ ...copy, ...change }])
      expect(h.projected()).toEqual([h.input.id])
    }
    h.setVisible([copy])
    h.changeReader()
    expect(h.projected()).toEqual([h.input.id])
  })

  it('checks the delivered lookup text as well as the call and revision', async () => {
    const h = await lookupFixture()
    expect(h.projected()).toContain(h.answer.id)
    const altered = { ...h.answer, content: [{ type: 'text' as const, text: 'The offset was +7.' }] }
    expect(h.history.project(h.session, [h.input, h.call, altered], { turn: 1, step: 2 })).toEqual([h.input])
  })

  it('preserves a settled empty follow-up as a scoped result, not as evidence of absence', async () => {
    const h = await lookupFixture()
    h.selector.select = async (_, input) => ({ mode: 'active', outcome: 'jev', selectedIds: [],
      baselineIds: input.candidates.map(row => row.id), evaluation: thresholdEvidence([]) })
    const result = await h.searchAgain()
    expect(result.isError).toBeFalsy()
    expect(JSON.stringify(result.content)).toContain('does not establish absence')
    const id = ToolCallId('retry-offset')
    const call = createAssistantMessage({ source: { provider: 'test', model: 'test' },
      content: [{ type: 'tool-call', id, name: 'memory_search', arguments: JSON.stringify({ query: 'another observation' }) }] })
    const response = createToolResultMessage({ callId: id, content: result.content, isError: false })
    const visible = () => h.history.project(h.session, [h.input, h.call, h.answer, call, response], { turn: 1, step: 2 })
    expect(visible()).toEqual([h.input, h.call, h.answer, call, response])
    h.changeReader()
    expect(visible()).toEqual([h.input])
  })

  it('stops new searches on a failed direction without revoking the settled evidence', async () => {
    const h = await lookupFixture()
    h.selector.direct = async () => undefined
    await h.step(2)
    expect((await h.searchAgain()).isError).toBe(true)
    expect(h.projected()).toEqual([h.input.id, h.call.id, h.answer.id])
    h.setVisible([])
    expect(h.projected()).toEqual([h.input.id])
  })

  it('lets the next decision recheck a prior fact alongside a new candidate, not the previous answer', async () => {
    const h = harness()
    expect(await h.step(1)).toEqual(['rent'])
    h.add('a', 'Which taxes did I pay for retail sales?')
    h.add('b', 'Which taxes did I pay for the import?')
    const next = await h.step(2)
    expect(next).toHaveLength(2)
    expect(next).toContain('rent')
    expect(h.session.snapshotEvents().findLast(event => event.type === 'continuum/memory-recall-decision')?.data.selectionFacts)
      .toMatchObject({ selectorResult: { selectedIds: next }, actualSelectedCount: 2 })
    h.controller.deactivate(MemoryId('rent'), 1)
    expect(h.projection.project(h.session, h.session.deriveMessages(), { turn: 1, step: 2 })
      .some(message => message.source.kind === 'continuum-memory')).toBe(false)
    expect(await h.step(3)).not.toContain('rent')
  })

  it.each([false, true])('renders the judged hybrid excerpt, not the same-ID draft (multiple points: %s)', async (points) => {
    const ctx = new Context()
    onTestFinished(() => ctx.fiber.dispose())
    const session = Session.create(SessionId('excerpt'))
    const records = new MemoryRecordStore()
    const controller = new ContinuumMemoryController(records, { enabled: true, mode: 'active', reflexMounted: true })
    const record = records.create({
      id: MemoryId('invoice'), kind: 'fact', scope: 'workspace', content: 'Estimate: 40. Paid: 25.',
      sourceRefs: [{ sessionId: session.id, eventSeq: SessionSeq(1) }],
    })
    const key = { recordId: record.id, revision: record.revision }
    const draft = {
      snapshotVersion: 1, directRoutes: [], metadataRoute: { routeId: 'metadata' as const, rows: [] },
      candidateKeys: [key], unranked: [], budgetDrops: [], unsettled: [],
    }
    const gateEvidence = { triggered: false, status: 'not-triggered' as const, selectedTagIds: [], excludedKeys: [] }
    const limits = {
      maxPool: 2, maxRerankCandidates: 2, maxCandidates: 1, routeAbove: 2, rrfK: 60, bm25K1: 1.2, bm25B: 0.75,
      maxQueryTermsPerStatement: 500, queryCacheEntries: 0, maxPostingRows: 100, maxSourceSpansPerTerm: 1, protectLexicalRecall: true,
    }
    const queries: string[] = []
    const provider = {
      async beginHybridRecall(_agent: Agent, _ticket: object, query: string) {
        queries.push(query)
        return {
          draft, tags: [], activeRecords: 1, currentSnapshot: async () => true,
          request: { selector: { scopes: ['workspace'], userPartition: 'u', algorithmVersion: 'test', indexPath: 'test' },
            query: 'What was paid?', metadata: [], limits },
          candidates: [{ id: record.id, record, score: 1, excerptStart: 0, excerptEnd: 13, excerpt: 'Estimate: 40.' }],
        }
      },
      async completeHybridRecall() {
        const fused = { ...key, fusedRank: 1, fusedScore: 2, routeContributions: { l1: 2 } }
        return {
          plan: { ...draft, l1Route: { routeId: 'l1' as const, rows: [] }, fusedCases: [fused], gateEvidence, routes: [],
            routeRanks: new Map(), jevCandidates: [fused], capacityDrops: [], active: true },
          candidates: [{ ...fused, id: record.id, record, score: 2, excerptStart: 14, excerptEnd: 23, excerpt: 'Paid: 25.',
            lexicalHit: true, routeFacts: { routeRanks: {}, matchedTerms: ['paid'], sourceSpans: [] } }],
          dropped: [], evidence: { status: 'ranked' as const, offered: 1, matched: 1, compensated: 0, rows: [] },
          gateEvidence, candidateKeys: [key], active: true,
        }
      },
      async recordHybridRecall() {},
    }
    const selector: ContinuumMemorySelector = {
      ...(points ? { direct: async () => [{ text: 'paid', purposes: ['fact'] }] } : {}),
      select: async (_, input) => {
        const result = await input.expandL1?.({ taxonomy: { version: 'v1', sha256: 'a'.repeat(64) }, tags: ['payments'] })
        expect(result?.candidates[0]?.excerpt).toBe('Paid: 25.')
        const ids = [record.id]
        return { mode: 'active', baselineIds: ids, selectedIds: ids, outcome: 'jev', evaluation: thresholdEvidence(ids) }
      },
    }
    installContinuumMemoryControllerContext(ctx, () => controller, () => ({ scopes: ['workspace'] }), {
      ...limits, candidatePool: 'hybrid', maxExcerptBytes: 13, maxTotalBytes: 1024,
      ...(points ? { evidenceRecall: true, maxSourceReads: 2, evidencePlan: { mode: 'active' as const, pointBudget: 16 } } : {}),
    }, () => selector, undefined, undefined, undefined, () => provider)
    const messages = [question('What was paid?')]
    const result = await agentEvents(ctx, { session } as Agent).waterfall('agent/pre-step', {
      messages, turn: 1, step: 1, signal: new AbortController().signal,
    }, () => Promise.resolve({ kind: 'enter' as const, messages }))
    expect(result.kind).toBe('enter')
    const rendered = result.kind === 'enter' ? JSON.stringify(result.messages[1]?.content) : ''
    expect(queries).toEqual(points ? ['What was paid?', 'paid'] : ['What was paid?'])
    expect(rendered).toContain('Paid: 25.')
    expect(rendered).not.toContain('Estimate: 40.')
    expect(session.snapshotEvents().findLast(event => event.type === 'continuum/memory-recall-decision')?.data.selectionFacts)
      .toMatchObject({ selected: [{ record: { recordId: 'invoice', fusedRank: 1 }, excerptStart: 14, excerptEnd: 23 }] })
  })

  it('rejects a below-floor proposal even if an evidence selector returned it in rank mode', async () => {
    const h = harness({ ignoreThreshold: true })
    expect(await h.step(1)).toEqual([])
  })

  it.each(['history_read', 'history_search', 'unrelated'])('rechecks local evidence from %s without trusting arbitrary tool text', async (name) => {
    const h = harness()
    h.add('a', 'Which taxes did I pay for retail sales?')
    h.add('b', 'Which taxes did I pay for the import?')
    expect(await h.step(1)).not.toContain('rent')
    const id = ToolCallId('read-original')
    const seq = h.original.seq
    h.session.append('assistant/message', {
      turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'test', model: 'test' },
        content: [{ type: 'tool-call', id, name, arguments: JSON.stringify({ event: seq }) }] }),
    }, { surfaceOp: 'append' })
    const text = name === 'history_search'
      ? `- event #${seq} offset 0: …#${seq} User: I paid property taxes in March.…`
      : `Source event #${seq}, characters 0–39 of 39:\n\n#${seq} User: I paid property taxes in March.\n\n[end of source event]`
    h.session.append('tool/result', {
      turn: 1, step: 1, message: createToolResultMessage({ callId: id, content: [{ type: 'text', text }], isError: false }),
    }, { surfaceOp: 'append' })
    expect((await h.step(2)).includes('rent')).toBe(name !== 'unrelated')
  })

  it.each([
    ['partial', 'property taxes', 'property taxes', 16, true],
    ['wrong offset', 'property taxes', 'property taxes', 15, false],
    ['wrong query', 'other source', 'property taxes', 16, false],
    ['fabricated', 'property taxes', 'property taxes in May', 16, false],
    ['mismatched source', 'property taxes', '#999 User: I paid property taxes in March.', 0, false],
  ] as const)('checks the actual source offset before using a %s history_search excerpt', async (_, query, excerpt, offset, expected) => {
    const h = harness()
    h.add('a', 'Which taxes did I pay for retail sales?')
    h.add('b', 'Which taxes did I pay for the import?')
    expect(await h.step(1)).not.toContain('rent')
    const id = ToolCallId('partial-search')
    const seq = h.original.seq
    h.session.append('assistant/message', {
      turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'test', model: 'test' },
        content: [{ type: 'tool-call', id, name: 'history_search', arguments: JSON.stringify({ query }) }] }),
    }, { surfaceOp: 'append' })
    const text = `- event #${seq} offset ${offset}: …${excerpt}…\n\n(scanned 4 message(s), matched 1)`
    h.session.append('tool/result', {
      turn: 1, step: 1, message: createToolResultMessage({ callId: id, content: [{ type: 'text', text }], isError: false }),
    }, { surfaceOp: 'append' })
    expect((await h.step(2)).includes('rent')).toBe(expected)
  })

  it.each(['outside', 'no-term', 'unindexed', 'foreign', 'failed', 'changed-question'] as const)(
    'reassigns an existing slot to a verified readback only after checking its source (%s)', async (scenario) => {
      const source = scenario === 'no-term' ? 'The city charged me a property levy.' : 'I paid property taxes in March.'
      const h = harness({ pool: 2, source, skipIndex: scenario === 'unindexed' })
      h.add('a', 'Which taxes did I pay for retail sales?')
      h.add('b', 'Which taxes did I pay for the import?')
      expect(await h.step(1)).toEqual(['a', 'b'])
      const id = ToolCallId('history-ref')
      const args = { query: 'property', ...(scenario === 'foreign' ? { session_id: 'another' } : {}) }
      h.session.append('assistant/message', {
        turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'test', model: 'test' },
          content: [{ type: 'tool-call', id, name: 'history_search', arguments: JSON.stringify(args) }] }),
      }, { surfaceOp: 'append' })
      const seq = h.original.seq
      const text = `- event #${seq} offset 0: …#${seq} User: ${source}…`
      h.session.append('tool/result', {
        turn: 1, step: 1, message: createToolResultMessage({ callId: id, content: [{ type: 'text', text }], isError: scenario === 'failed' }),
      }, { surfaceOp: 'append' })
      const next = await h.step(2, scenario === 'changed-question' ? [question('Which taxes did I pay?')] : [])
      const allowed = scenario === 'outside' || scenario === 'no-term'
      expect(next).toHaveLength(2)
      expect(next.includes('rent')).toBe(allowed)
      expect(next).toContain('a')
      if (allowed) {
        expect(h.session.snapshotEvents().findLast(event => event.type === 'continuum/memory-recall-decision')?.data.selectionFacts)
          .toMatchObject({ selectorResult: { selectedIds: next, baselineIds: next } })
        h.controller.deactivate(MemoryId('rent'), 1)
        expect(await h.step(3)).not.toContain('rent')
      }
    },
  )

  it.each(['already-in-pool', 'outside-pool'])('rechecks the exact far-side search hit, not the record prefix (%s)', async (scenario) => {
    const lead = scenario === 'already-in-pool' ? 'I paid taxes. ' : ''
    const source = `${lead}${'Details. '.repeat(64)}I paid the property levy:\n  $36 in cash.`
    const h = harness({ source, pool: 2 })
    await h.step(1)
    const id = ToolCallId('far-side')
    const seq = h.original.seq
    h.session.append('assistant/message', {
      turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'test', model: 'test' },
        content: [{ type: 'tool-call', id, name: 'history_search', arguments: JSON.stringify({ query: 'levy' }) }] }),
    }, { surfaceOp: 'append' })
    const offset = `#${seq} User: ${source}`.indexOf('property')
    const text = `- event #${seq} offset ${offset}: …property levy: $36 in cash.…`
    h.session.append('tool/result', {
      turn: 1, step: 1, message: createToolResultMessage({ callId: id, content: [{ type: 'text', text }], isError: false }),
    }, { surfaceOp: 'append' })
    expect(await h.step(2)).toContain('rent')
    const view = h.projection.project(h.session, h.session.deriveMessages(), { turn: 1, step: 2 })
    const recall = view.find(message => message.source.kind === 'continuum-memory')
    expect(JSON.stringify(recall?.content)).toContain('property levy:\\n  $36')
  })

  it('keeps a new direct hit when a single assistant message contains several history calls', async () => {
    const secondary = 'An excise duty was $4.'
    const h = harness({ pool: 4, source: 'My property levy is $20.', secondary })
    h.add('a', 'Which taxes did I pay for retail sales?')
    if (!h.other) throw new Error('Expected the secondary source')
    h.add('duty', secondary, h.other.seq)
    const queries = [[h.original.seq, 'My property levy is $20.'], [h.other.seq, secondary]] as const
    const calls = queries.map(([seq, query]) => ({ type: 'tool-call' as const, id: ToolCallId(`lookup-${seq}`),
      name: 'history_search', arguments: JSON.stringify({ query }) }))
    h.session.append('assistant/message', {
      turn: 1, step: 1, stream: [], message: createAssistantMessage({ source: { provider: 'test', model: 'test' }, content: calls }),
    }, { surfaceOp: 'append' })
    for (const [seq, original] of queries) {
      h.session.append('tool/result', {
        turn: 1, step: 1, message: createToolResultMessage({ callId: ToolCallId(`lookup-${seq}`), isError: false,
          content: [{ type: 'text', text: `- event #${seq} offset 0: …#${seq} User: ${original}…` }] }),
      }, { surfaceOp: 'append' })
    }
    expect(await h.step(2)).toContain('a')
  })

  it('checks the resolved reader identity again at projection time', async () => {
    let reader = 'reader-1'
    const h = harness({ resolve: () => reader })
    expect(await h.step(1)).toEqual(['rent'])
    reader = 'reader-2'
    expect(h.projection.project(h.session, h.session.deriveMessages(), { turn: 1, step: 1 })
      .some(message => message.source.kind === 'continuum-memory')).toBe(false)
  })

  it('does not preserve priority for another user message, even when the text is identical', async () => {
    const h = harness()
    expect(await h.step(1)).toEqual(['rent'])
    h.add('a', 'Which taxes did I pay for retail sales?')
    h.add('b', 'Which taxes did I pay for the import?')
    expect(await h.step(2, [question('Which taxes did I pay?')])).not.toContain('rent')
  })

  it('invalidates the binding on a new attempt at the same step', async () => {
    const h = harness()
    expect(await h.step(1)).toEqual(['rent'])
    h.fail()
    expect(await h.step(1)).toEqual([])
  })

  it('does not carry the previous memory block into an empty selection', async () => {
    const h = harness()
    expect(await h.step(1)).toEqual(['rent'])
    h.fail()
    expect(await h.step(2)).toEqual([])
    expect(h.session.snapshotEvents().findLast(event => event.type === 'continuum/memory-recall-decision')?.data)
      .toMatchObject({ reason: 'selection-empty', selectionFacts: { selected: [] } })
  })
})
