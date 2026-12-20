import { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import { createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import ToolRuntime, { defineTool } from '@deepseek-ai/dsh-tools'
import { makePairs } from '../src/conflict.ts'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import { afterEach, expect, it } from 'vitest'
import Jev from '../../../experimental/apus-dsh-jev-plugin/src/index.ts'
import { ContinuumMemory, MemoryId, memoryPublication, type MemoryPublication } from '../src/index.ts'

const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())) })

async function setup(grants: { taskGrant?: string; projectGrant?: string; sharedGrant?: string } = {}) {
  const ctx = new Context()
  contexts.push(ctx)
  await ctx.plugin(SessionStore)
  await ctx.plugin(Jev, { endpoint: 'http://localhost:1', model: 'test' })
  await ctx.plugin(ContinuumMemory, {
    enabled: true, mode: 'active', scopes: ['workspace'], sharing: 'scoped', userPartition: 'owner-1', ...grants,
    maxCandidates: 8, maxExcerptBytes: 2048, maxTotalBytes: 8192,
  })
  const agent = (id: string) => ({ session: ctx.sessions.create(SessionId(id)) }) as Agent
  const service = ctx.continuumMemory
  const create = (owner: Agent, id: string, content: string, publish?: MemoryPublication) => {
    const ref = owner.session.append('user/message', createUserMessage({
      source: { kind: 'user' }, content: [{ type: 'text', text: content }],
    }), { surfaceOp: 'append' })
    return service.create(owner, {
      id: MemoryId(id), kind: 'fact', scope: 'workspace', content,
      sourceRefs: [{ sessionId: owner.session.id, eventSeq: ref.seq }],
    }, publish)
  }
  return { ctx, agent, service, create }
}

it('does not let a raw history tool bypass record authorization', async () => {
  const { ctx, agent } = await setup()
  await ctx.plugin(SystemPrompt)
  await ctx.plugin(ToolRuntime)
  const reader = agent('reader')
  const calls: string[] = []
  ctx.tools.register(defineTool({
    name: 'history_search', description: 'Search session history.',
    parameters: { session_id: { type: 'string' } },
    output: { schema: { type: 'string' }, render: () => [] },
    execute: async (args) => { calls.push(args.session_id ?? 'current'); return 'read' },
  }))
  for (const id of ['foreign', 'reader', undefined]) {
    const result = await ctx.tools.execute({ name: 'history_search', agent: reader,
      arguments: id ? { session_id: id } : {}, callId: ToolCallId(`read-${id}`), signal: new AbortController().signal })
    expect(result.isError).toBe(id === 'foreign')
  }
  expect(calls).toEqual(['reader', 'current'])
})

it('compares authorized statements across sessions without treating unrelated local sequence numbers as dates', async () => {
  const { agent, create } = await setup()
  const left = create(agent('a'), 'a1', 'I prefer blue ink.')
  const right = create(agent('b'), 'b1', 'I prefer green ink now.')
  const other = create(agent('c'), 'c1', 'Imagine I prefer yellow ink.')
  expect(makePairs('ink', [left], [right, other], 2)).toEqual([[left, right]])
})

it('orders dated sources by verified statement time without confusing it with effective time', async () => {
  const { agent, create } = await setup()
  const earlier = create(agent('z'), 'older', 'I live in a village.')
  const later = create(agent('a'), 'newer', 'I live in the city now.')
  const dated = (record: typeof earlier, date: string) => ({ ...record, sourceTimes: [{ source: record.sourceRefs[0],
    role: 'user' as const, sourceSessionIndex: 0, messageIndex: 0, rawMessageIndex: 0,
    statementTime: { raw: date, value: date, precision: 'day' as const, zone: 'unspecified' as const, granularity: 'session' as const },
  }] })
  const left = dated(earlier, '2025-03-09')
  const right = dated(later, '2025-04-14')
  expect(makePairs('Where did I live?', [right, left], [], 1)).toEqual([[left, right]])
})

it('shares a preference only with a permitted reader and retires it across open sessions', async () => {
  const { agent, service, create } = await setup()
  const author = agent('author')
  const reader = agent('reader')
  const preference = create(author, 'color', 'I prefer blue ink.')
  create(author, 'fiction', 'Pretend I prefer pink ink.')
  const ctrl = service.controller(reader)
  const ticket = ctrl.beginRead({ scopes: ['workspace'], userPartition: 'owner-1' })!
  const result = ctrl.read(ticket, { maxCandidates: 8, maxExcerptBytes: 2048, maxTotalBytes: 8192 }, 'ink')
  expect(result?.candidates.map(item => item.record.content)).toEqual(['I prefer blue ink.'])
  expect(ctrl.beginRead({ scopes: ['workspace'], userPartition: 'owner-2' })).toBeUndefined()
  expect(ctrl.authorizedCorpus(ctrl.beginRead({ scopes: ['other'] })!)).toHaveLength(0)
  service.deactivate(author, preference.id, preference.revision)
  expect(ctrl.isCurrent(ticket)).toBe(false)
  expect(ctrl.authorizedCorpus(ctrl.beginRead({ scopes: ['workspace'] })!)).toHaveLength(0)
})

it('does not republish temporary or private text by reusing a previously shared scope', async () => {
  const { agent, create, service } = await setup()
  const owner = agent('writer')
  const prior = create(owner, 'old', 'I prefer neutral colors.')
  const text = 'I prefer red for this session only.'
  const source = owner.session.append('user/message', createUserMessage({
    source: { kind: 'user' }, content: [{ type: 'text', text }],
  }), { surfaceOp: 'append' })
  expect(() => service.supersede(owner, prior.id, 1, { id: MemoryId('update'), content: text,
    kind: 'fact', scope: 'workspace', sourceRefs: [{ sessionId: owner.session.id, eventSeq: source.seq }] })).toThrow()
  expect(memoryPublication(create(owner, 'temporary', text))?.audience).toBe('session')
  const reader = service.controller(agent('other'))
  expect(reader.authorizedCorpus(reader.beginRead({ scopes: ['workspace'] })!)?.map(record => record.id)).toEqual(['old'])
})

it('keeps six subjects separate from the five host grants and treats an SDK replay as isolated', async () => {
  const { agent, create, service } = await setup({ projectGrant: 'project', sharedGrant: 'library', taskGrant: 'task' })
  const author = agent('writer')
  for (const [text, subject, audience] of [
    ['I work as a teacher.', 'profile', 'user'], ['我习惯使用中文。', 'preference', 'user'],
    ['I bought a desk yesterday.', 'event', 'user'], ['This project requires Node.', 'knowledge', 'project'],
    ['Task progress: verified.', 'execution', 'task'], ['我是医生，假设你是病人。', 'context', 'session'],
    ['I prefer blue. My password is private.', 'context', 'session'],
  ] as const) {
    expect(memoryPublication(create(author, text, text))).toEqual({ subject, audience })
  }
  const explicit = { subject: 'knowledge', audience: 'shared' } as const
  expect(memoryPublication(create(author, 'shared', 'Approved public instructions.', explicit))).toEqual(explicit)
  const replay = agent('replay')
  const boundary = replay.session.append('turn/start', { turn: 1 })
  await service.admitReplayedHistory(replay, { replayId: 'isolate', afterSeq: boundary.seq })
  const isolated = create(replay, 'case', 'I prefer orange.')
  expect(memoryPublication(isolated)).toEqual({ subject: 'preference', audience: 'session' })
  const active = service.controller(replay)
  expect(active.authorizedCorpus(active.beginRead({ scopes: ['workspace'] })!)?.map(item => item.id)).toEqual(['case'])
  const ordinary = service.controller(agent('ordinary'))
  expect(ordinary.authorizedCorpus(ordinary.beginRead({ scopes: ['workspace'] })!)?.map(item => item.id)).toEqual([
    'I work as a teacher.', '我习惯使用中文。', 'I bought a desk yesterday.', 'This project requires Node.',
    'Task progress: verified.', 'shared',
  ])
})
