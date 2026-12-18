import type { Agent } from '@deepseek-ai/dsh-agent'
import { expect, it, vi } from 'vitest'
import { Session, SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import { createAssistantMessage } from '@deepseek-ai/dsh-llm'
import { MemoryId, MemoryRecordStore } from '../src/records.ts'
import { makePairs, comparisonStatement, compareAndSettle, type ComparisonInput, type ComparisonJournal } from '../src/conflict.ts'

const keys = ['sameMatter', 'sameAspect', 'coexist', 'correction', 'update', 'retelling', 'leftApplies', 'rightApplies']
const probabilities = Object.fromEntries(keys.map(key => [key, 0.5]))
const material = {
  purpose: 'query', left: { role: 'user', text: 'A previous quote was 25.' },
  right: { role: 'assistant', text: 'The earlier quote was 25.' }, question: 'What was quoted earlier?',
  isCurrent: () => true,
} satisfies Omit<ComparisonInput, 'prepare'>

function journal(): ComparisonJournal {
  return { prepare: vi.fn(async () => 'receipt-key'), settle: vi.fn(async () => true) }
}

it('rejects a comparison result without preparation and does not commit it', async () => {
  const store = journal()
  const result = await compareAndSettle({} as Agent, 'attempt', material, store,
    async () => ({ kind: 'answered', probabilities }), new AbortController().signal)
  expect(result).toEqual({ kind: 'unknown', reason: 'unprepared-response' })
  expect(store.settle).not.toHaveBeenCalled()
})

it('rejects probabilities when preparation returned from an invalidated request', async () => {
  const store = journal()
  const cancellation = new AbortController()
  const result = await compareAndSettle({} as Agent, 'cancelled', material, store, async (_agent, request) => {
    expect(await request.prepare({}, keys)).toBe(true)
    cancellation.abort()
    return { kind: 'answered', probabilities }
  }, cancellation.signal)
  expect(result).toEqual({ kind: 'unknown', reason: 'invalidated' })
  expect(store.settle).not.toHaveBeenCalled()
})

it('does not apply an answered comparison unless the full response was committed', async () => {
  const store = { ...journal(), settle: vi.fn(async () => false) }
  const result = await compareAndSettle({} as Agent, 'uncommitted', material, store, async (_agent, request) => {
    expect(await request.prepare({ model: 'recording' }, keys)).toBe(true)
    return { kind: 'answered', probabilities }
  }, new AbortController().signal)
  expect(result).toEqual({ kind: 'unknown', reason: 'settlement-unavailable' })
  expect(store.settle).toHaveBeenCalledOnce()
})

it('keeps the speaker of a complete assistant statement, never a mismatched excerpt', () => {
  const session = Session.create(SessionId('comparison-assistant'))
  session.append('turn/start', { turn: 1 })
  session.append('step/start', { turn: 1, step: 1 })
  const text = 'The earlier quote was 25.'
  const message = createAssistantMessage({ content: [{ type: 'text', text }], source: { provider: 'recording', model: 'recording' } })
  const event = session.append('assistant/message', { turn: 1, step: 1, stream: [], message }, { surfaceOp: 'append' })
  const record = new MemoryRecordStore().create({ id: MemoryId('source'), content: text, scope: 'workspace', kind: 'fact',
    sourceRefs: [{ sessionId: session.id, eventSeq: event.seq }] })
  expect(comparisonStatement(record, event)).toEqual({ text, role: 'assistant' })
  expect(comparisonStatement({ ...record, content: '25' }, event)).toBeUndefined()
})

it('compares a matching pair below an unrelated first hit and preserves the original direction', () => {
  const store = new MemoryRecordStore()
  const record = (id: string, content: string, seq: number) => store.create({ id: MemoryId(id), content, kind: 'fact',
    scope: 'workspace', sourceRefs: [{ sessionId: SessionId('owner'), eventSeq: SessionSeq(seq) }] })
  const stray = record('a', 'A price for the paint', 3)
  const older = record('b', 'The Berlin travel limit was six hundred', 4)
  const newer = record('c', 'My Berlin travel limit rose to nine hundred', 7)
  const copy = record('d', 'The Berlin travel limit was six hundred', 4)
  const selected = [stray, newer, older, copy]
  const pairs = makePairs('Berlin travel limit', selected, [], 1)
  expect(pairs).toEqual([[older, newer]])
  expect(makePairs('Berlin travel limit', [older], [copy], 2)).toEqual([])
  expect(makePairs('Berlin travel limit', [older], [newer], 2)).toEqual([[older, newer]])
  expect(makePairs('Berlin travel limit', [], [older, newer], 2)).toEqual([])
})
