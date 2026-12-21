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

it('offers the next duration statement in the same conversation without transferring a different trip', async () => {
  const h = fixture('active')
  function add(id: string, content: string, segment: number, index: number) {
    const event = h.session.append('user/message', human(content), { surfaceOp: 'append' })
    const source = { sessionId: h.session.id, eventSeq: event.seq }
    h.controller.observe(h.store.create({ id: MemoryId(id), scope: 'own', kind: 'fact', content, sourceRefs: [source],
      sourceTimes: [{ source, role: 'user', sourceSessionIndex: segment, messageIndex: index, rawMessageIndex: index,
        statementTime: null }],
    }))
  }
  add('visit', 'I just returned from Lisbon with my family.', 1, 0)
  add('length', 'It was a 6-day trip with my family. Where should I go next?', 1, 2)
  add('other', 'It was a 9-day trip with my family.', 2, 3)
  add('noise', 'I looked up traveling days in total for our calendar.', 3, 4)
  const query = 'How many days did I spend in total in Lisbon and Vienna?'
  const result = await h.run(query)
  expect(h.batches).toEqual([['visit', 'length']])
  expect(result.text).toContain('6-day trip')
  expect(result.text).not.toContain('9-day trip')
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


it('attributes a live user admission without a replay date, but not a note referencing that message', async () => {
  const h = fixture('active')
  const content = 'I own a spare charger.'
  const record = h.add('equipment', content)
  appendMemoryRecordEvent(h.session, 'create', record, undefined, { writeId: 'live', origin: 'user-message' })
  const note = h.store.create({ id: MemoryId('note'), scope: 'own', kind: 'fact', content: 'I own a solar charger.', sourceRefs: record.sourceRefs })
  appendMemoryRecordEvent(h.session, 'create', note, undefined, { writeId: 'manual', origin: 'explicit' })
  h.controller.observe(note)
  h.selector.assessCoverage = (_, rows) => ({ preference: true, missing: ['battery'], order: rows.map(r => r.id), notes: new Map() })
  const select = h.selector.select.bind(h.selector)
  const roles: (string | undefined)[] = []
  h.selector.select = async (agent, input, signal) => {
    roles.push(...input.candidates.map(row => row.role))
    return select(agent, input, signal)
  }
  const result = await h.run('Any tips for battery life?')
  expect(h.batches).toEqual([['equipment']])
  expect(roles).toEqual(['user'])
  expect(result.text).toContain(content)
})

it('connects a recommendation to existing equipment even without a literal hit, never to another workspace', async () => {
  const h = fixture('active')
  const content = 'I bought a portable charger for travelling.'
  const event = h.session.append('user/message', human(content), { surfaceOp: 'append' })
  const source = { sessionId: h.session.id, eventSeq: event.seq }
  h.controller.observe(h.store.create({ id: MemoryId('equipment'), scope: 'own', kind: 'fact', content, sourceRefs: [source],
    sourceTimes: [{ source, role: 'user', sourceSessionIndex: 3, messageIndex: 1, rawMessageIndex: 1, statementTime: null }],
  }))
  h.add('foreign', 'My new rechargeable external charger.', 'other')
  h.add('distractor', 'I bought new binoculars for travelling.')
  h.selector.assessCoverage = (_, rows) => ({ preference: true, missing: ['battery'], order: rows.map(r => r.id), notes: new Map() })
  const result = await h.run('Any tips for battery life?')
  expect(h.batches).toEqual([['equipment']])
  expect(result.text).toContain(content)
  expect(result.text).not.toContain('binoculars')
})

it('prefers relevant equipment over generic overlap and quotes the indication in a long message', async () => {
  const h = fixture('active', 1200, 2, 1)
  for (const [id, content] of [
    ['generic', 'I like my new notebook and have been using it lately.'],
    ['resource', `${'My travel notes. '.repeat(30)}I own a power bank for camping. ${'Packing list. '.repeat(30)}`],
  ] as const) {
    const event = h.session.append('user/message', human(content), { surfaceOp: 'append' })
    const source = { sessionId: h.session.id, eventSeq: event.seq }
    h.controller.observe(h.store.create({ id: MemoryId(id), scope: 'own', kind: 'fact', content, sourceRefs: [source],
      sourceTimes: [{ source, role: 'user', sourceSessionIndex: 2, messageIndex: event.seq, rawMessageIndex: event.seq, statementTime: null }],
    }))
  }
  h.selector.assessCoverage = (_, rows) => ({ preference: true, missing: ['battery'], order: rows.map(r => r.id), notes: new Map() })
  const { text } = await h.run('My battery drains quickly lately. Any advice?')
  expect(h.batches[0]).toContain('resource')
  expect(text).toContain('power bank')
})

it('can replace a generic user match for advice without displacing an independent on-topic statement', async () => {
  const h = fixture('active')
  for (const [id, content] of [
    ['weak', 'I have been using my new notebook lately.'],
    ['problem', 'My phone battery drains every morning.'],
    ['equipment', 'I bought a portable charger.'],
  ] as const) {
    const record = h.add(id, content)
    appendMemoryRecordEvent(h.session, 'create', record, undefined, { writeId: id, origin: 'user-message' })
  }
  h.selector.assessCoverage = (_, rows) => ({ preference: true, missing: [], order: rows.map(r => r.id), notes: new Map() })
  const { text } = await h.run('My phone battery drains quickly lately. Any advice?')
  expect(h.batches[0]?.toSorted()).toEqual(['equipment', 'problem'])
  expect(text).not.toContain('notebook')
})

it('protects distinct first-hand events in a full scoring batch even when a supplement matches more words', async () => {
  const h = fixture('active')
  for (const [id, content, role] of [
    ['morning', 'I went on the ferry before breakfast.', 'user'],
    ['evening', 'I went on the ferry after dinner.', 'user'],
    ['advice', 'You may want a return ticket.', 'assistant'],
  ] as const) {
    const seq = role === 'user' ? h.session.append('user/message', human(content), { surfaceOp: 'append' }).seq
      : h.session.append('assistant/message', { turn: 1, step: 1, stream: [], message: createAssistantMessage({
        source: { provider: 'fixture', model: 'test' }, content: [{ type: 'text', text: content }],
      }) }, { surfaceOp: 'append' }).seq
    const source = { sessionId: h.session.id, eventSeq: seq }
    h.controller.observe(h.store.create({ id: MemoryId(id), kind: 'fact', scope: 'own', content, sourceRefs: [source],
      sourceTimes: [{ source, role, messageIndex: seq, rawMessageIndex: seq, sourceSessionIndex: 1, statementTime: null }],
    }))
  }
  const { text } = await h.run('How many times did I go on the ferry?')
  expect(h.batches[0]?.toSorted()).toEqual(['evening', 'morning'])
  expect(text).toContain('before breakfast')
  expect(text).toContain('after dinner')
  expect(text).not.toContain('return ticket')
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


it('can exchange a matched request for its verified reply in a full batch asking about past advice', async () => {
  const h = fixture('active')
  h.add('event', 'I visited the workshop twice.')
  h.session.append('turn/start', { turn: 0 })
  h.session.append('step/start', { turn: 0, step: 1 })
  h.add('request', 'What equipment do you recommend for the workshop?')
  const content = 'Bring a brass compass.'
  const reply = h.session.append('assistant/message', {
    turn: 0, step: 1, stream: [], message: createAssistantMessage({ content: [{ type: 'text', text: content }],
      source: { provider: 'fixture', model: 'history' } }),
  }, { surfaceOp: 'append' })
  h.session.append('step/end', { turn: 0, step: 1 })
  const record = h.store.create({ id: MemoryId('reply'), scope: 'own', kind: 'fact', content,
    sourceRefs: [{ sessionId: h.session.id, eventSeq: reply.seq }] })
  appendMemoryRecordEvent(h.session, 'create', record, undefined, { writeId: 'assistant', origin: 'execution' })
  h.controller.observe(record)
  const result = await h.run('Which equipment did you recommend for the workshop?')
  expect(h.batches[0]?.toSorted()).toEqual(['event', 'reply'])
  expect(result.text).toContain(content)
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

it('discards unsupported values before rendering and recomputes advice for the surviving evidence', async () => {
  const h = fixture('active')
  h.add('unbound', 'I moved to a different home in June.')
  h.add('bound', 'I moved to Oxford in April.')
  h.selector.assessCoverage = (_, rows) => ({
    order: rows.map(row => row.id), notes: new Map(), missing: [], blocked: ['unbound'],
    advice: rows.some(row => row.id === 'unbound') ? 'Conflicting dates' : 'One matching move.',
  })
  const { text } = await h.run('When did I move to a different home in Oxford?')
  expect(text).not.toContain('June')
  expect(text).toContain('Oxford in April')
  expect(text).toContain('One matching move.')
  expect(text).not.toContain('Conflicting dates')
})

it('reserves the available bytes for a matching move even when the first result is blocked', async () => {
  const h = fixture('active', 230)
  h.add('unbound', 'I moved to a different home in June.')
  h.add('bound', 'I moved to Oxford in April.')
  h.selector.assessCoverage = () => ({ order: ['unbound', 'bound'], notes: new Map(), missing: [], blocked: ['unbound'] })
  const { text } = await h.run('When did I move to a different home in Oxford?')
  expect(h.batches[0]).toEqual(['unbound', 'bound'])
  expect(text).toContain('Oxford in April')
  expect(text).not.toContain('June')
})

it('never restores a misleading time when every qualification is blocked', async () => {
  const h = fixture('active')
  h.add('unbound', 'I moved to a different home in June.')
  h.selector.assessCoverage = (_, rows) => ({
    order: rows.map(row => row.id), notes: new Map(), missing: ['town'], blocked: ['unbound'],
  })
  const { text } = await h.run('When did I move to a different home in Oxford?')
  expect(h.batches[0]).toContain('unbound')
  expect(text).toBe('')
})
