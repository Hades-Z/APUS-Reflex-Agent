import { Context } from '@deepseek-ai/cordis'
import { agentEvents, type Agent } from '@deepseek-ai/dsh-agent'
import { createAssistantMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { expect, it, onTestFinished } from 'vitest'
import {
  ContinuumConfig, ContinuumMemoryController, ContinuumRequestHistory, MemoryId, MemoryRecordStore,
  installContinuumMemoryControllerContext, type ContinuumMemorySelector,
} from '../src/index.ts'
import { executionRecordContent } from '../src/source-excerpt.ts'
import { appendMemoryRecordEvent } from '../src/persistence.ts'
import { thresholdEvidence } from './threshold-evidence.ts'

const human = (text: string) => createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text }] })

function fixture(mode: 'active' | 'shadow' | 'off', bytes = 1200, maxEvidencePasses = 2, maxSourceReads = 4) {
  const ctx = new Context()
  onTestFinished(() => ctx.fiber.dispose())
  const session = Session.create(SessionId('coverage'))
  const agent = { session } as Agent
  const store = new MemoryRecordStore()
  const controller = new ContinuumMemoryController(store, { mode: 'active', enabled: true, reflexMounted: true })
  const config = {
    maxEvidencePasses, maxSourceReads, evidenceRecall: true, evidenceCoverageMode: mode,
    maxPool: 8, maxRerankCandidates: 2, maxCandidates: 2,
    maxTotalBytes: bytes, maxExcerptBytes: 100,
  }
  const history = new ContinuumRequestHistory(ctx, controller, { ...config, historyRetainTokens: 1 })
  function add(id: string, content: string, scope = 'own') {
    const event = session.append('user/message', human(content), { surfaceOp: 'append' })
    const record = store.create({ id: MemoryId(id), scope, content, kind: 'fact', sourceRefs: [{ sessionId: session.id, eventSeq: event.seq }] })
    controller.observe(record)
    return record
  }
  const checks: string[][] = []
  const batches: string[][] = []
  const selector: ContinuumMemorySelector = {
    assessCoverage: (_query, evidence) => {
      const ids = evidence.map(item => item.id)
      checks.push(ids)
      return { missing: ids.includes('fare') ? [] : ['ticket'], order: ids, notes: new Map(ids.includes('fare') && ids.includes('hotel')
        ? [['hotel', 'Sum of the two amounts: $65.']] : []) }
    },
    select: async (_, input) => {
      const ids = input.candidates.slice(0, 2).map(item => item.id)
      batches.push(ids)
      return { mode: 'active', outcome: 'jev', selectedIds: ids, baselineIds: ids, evaluation: thresholdEvidence(ids) }
    },
  }
  installContinuumMemoryControllerContext(ctx, () => controller, () => ({ scopes: ['own'] }), config, () => selector)
  async function run(query = 'What did the hotel and train cost in total?') {
    session.append('turn/start', { turn: 1 })
    const messages = [human(query)]
    const result = await agentEvents(ctx, agent).waterfall('agent/pre-step', {
      messages, turn: 1, step: 1, signal: new AbortController().signal,
    }, () => Promise.resolve({ kind: 'enter' as const, messages }))
    if (result.kind !== 'enter') throw new Error('Expected pre-step entry')
    for (const message of result.messages) session.append('user/message', message, { surfaceOp: 'append' })
    const project = () => history.project(session, session.deriveMessages(), { turn: 1, step: 1 })
      .filter(m => m.source.kind === 'continuum-memory').map(m => JSON.stringify(m.content)).join('')
    return { text: project(), project }
  }
  return { add, run, checks, batches, controller, selector, session, store }
}

it('offers the verified statement date even without a coverage pass, not a date inferred from the purchase', async () => {
  const h = fixture('off')
  const content = 'I bought a train ticket last winter.'
  const event = h.session.append('user/message', human(content), { surfaceOp: 'append' })
  const source = { sessionId: h.session.id, eventSeq: event.seq }
  h.controller.observe(h.store.create({ id: MemoryId('train'), scope: 'own', content, kind: 'fact', sourceRefs: [source],
    sourceTimes: [{ source, role: 'user', sourceSessionIndex: 1, messageIndex: 0, rawMessageIndex: 0,
      statementTime: { raw: '2026/01/08', value: '2026-01-08', precision: 'day', granularity: 'session', zone: 'unspecified' } }],
  }))
  const select = h.selector.select.bind(h.selector)
  const batches: (readonly object[])[] = []
  h.selector.select = async (agent, input, signal) => {
    batches.push(input.candidates)
    return select(agent, input, signal)
  }
  await h.run('When did I buy my train ticket?')
  expect(batches[0]).toContainEqual(expect.objectContaining({ id: 'train', date: '2026-01-08', role: 'user', excerpt: content }))
})

it('finds a missing fare inside the original judgement budget without reading another scope', async () => {
  const h = fixture('active')
  h.add('hotel', 'I paid $50 for the hotel.')
  h.add('fare', 'The ticket was $15.')
  h.add('other', 'The ticket was $900.', 'private')
  const result = await h.run()
  expect(result.text).toContain('The ticket was $15.')
  expect(result.text).toContain('Sum of the two amounts: $65.')
  expect(h.batches).toEqual([['hotel', 'fare']])
  h.controller.deactivate(MemoryId('fare'), 1)
  expect(result.project()).toBe('')
})


it('keeps the existing path by default and bounds the number of local passes', () => {
  expect(ContinuumConfig({})).toMatchObject({ evidenceCoverageMode: 'off', maxEvidencePasses: 2, maxSourceReads: 4 })
  expect(() => ContinuumConfig({ maxEvidencePasses: 3 })).toThrow()
  expect(() => ContinuumConfig({ maxSourceReads: -1 })).toThrow()
})

it.each(['off', 'shadow'] as const)('keeps the original model input in %s mode', async (mode) => {
  const h = fixture(mode)
  h.add('hotel', 'I paid $50 for the hotel.')
  h.add('fare', 'The ticket was $15.')
  expect((await h.run()).text).not.toContain('ticket')
  expect(h.batches).toEqual([['hotel']])
  expect(h.checks.length > 0).toBe(mode === 'shadow')
})

it('withdraws derived totals when the second operand does not fit', async () => {
  const h = fixture('active', 205)
  h.add('hotel', 'I paid $50 for the hotel.')
  h.add('fare', 'The ticket was $15.')
  const { text } = await h.run()
  expect(text).toContain('$50')
  expect(text).not.toContain('$65')
  expect(h.checks.at(-1)).toEqual(['hotel'])
})

it.each(['direct', 'same-step', 'middle-only'] as const)('projects the verified original list item via %s', async (path) => {
  const h = fixture('active')
  const { session } = h
  const original = `${path === 'direct' ? 'Workshop supplies' : 'Previous answer'}\n${'x'.repeat(1550)}\n11. Brass compass\n${'z'.repeat(900)}`
  session.append('turn/start', { turn: 0 })
  session.append('step/start', { turn: 0, step: 1 })
  if (path === 'same-step') h.add('workshop', 'Please list workshop supplies.')
  const source = session.append('assistant/message', {
    turn: 0, step: 1, stream: [], message: createAssistantMessage({ content: [{ type: 'text', text: original }],
      source: { provider: 'fixture', model: 'history' } }),
  }, { surfaceOp: 'append' })
  const end = session.append('step/end', { turn: 0, step: 1 })
  const record = h.store.create({ id: MemoryId(`${session.id}:execution:${end.seq}:${source.seq}`), kind: 'fact', scope: 'own',
    content: executionRecordContent(original), sourceRefs: [{ sessionId: session.id, eventSeq: source.seq }] })
  appendMemoryRecordEvent(session, 'create', record, undefined, { origin: 'execution', writeId: 'test' })
  h.controller.observe(record)
  const { text } = await h.run(path === 'middle-only' ? 'What was the 11th item in your list?' : 'What was the 11th item in the workshop supplies list?')
  expect(text).toContain('11. Brass compass')
  expect(text).toContain('assistant-source-utf16')
  expect(record.content).not.toContain('Brass compass')
})


it.each([[1, 4], [2, 0]])('does not supplement beyond %i passes and %i reads', async (passes, reads) => {
  const h = fixture('active', 1200, passes, reads)
  h.add('hotel', 'I paid $50 for the hotel.')
  h.add('fare', 'The ticket was $15.')
  expect((await h.run()).text).not.toContain('$15')
  expect(h.batches).toEqual([['hotel']])
})

it('does not use a retrieved operand that failed the original threshold', async () => {
  const h = fixture('active')
  h.add('hotel', 'I paid $50 for the hotel.')
  h.add('fare', 'The ticket was $15.')
  h.selector.select = async (_, { candidates }) => {
    const ids = candidates.map(item => item.id)
    expect(ids).toEqual(['hotel', 'fare'])
    return { mode: 'active', outcome: 'jev', baselineIds: ids, selectedIds: ids,
      evaluation: { ...thresholdEvidence(ids), unscoredIds: ['fare'] } }
  }
  const { text } = await h.run()
  expect(text).toContain('$50')
  expect(text).not.toContain('$15')
  expect(text).not.toContain('$65')
})
