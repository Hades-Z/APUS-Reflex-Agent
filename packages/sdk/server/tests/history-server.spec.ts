import { afterEach, describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import type { NewMemoryRecord } from '@deepseek-ai/dsh-continuum'
import type { Agent, CreateAgentOptions } from '@deepseek-ai/dsh-agent'
import type { SessionEventNotification } from '@deepseek-ai/dsh-sdk-protocol'
import { HarnessSdkJsonRpcServer } from '../src/index.ts'

const history = [
  { role: 'user' as const, content: 'My brother is 28.' },
  { role: 'assistant' as const, content: 'I will remember that.' },
]
const prompt = [{ type: 'text' as const, text: 'How old is my brother?' }]
const servers: HarnessSdkJsonRpcServer[] = []

afterEach(async () => {
  await Promise.all(servers.splice(0).map(server => server.shutdown()))
})

function setup(withMemory: boolean) {
  const agents = new Map<string, Agent>()
  const written: NewMemoryRecord[] = []
  const sequence: string[] = []
  const notifications: { method: string; params?: object }[] = []
  const memory = {
    state: () => ({ enabled: true, mode: 'active' }),
    create: (_agent: Agent, record: NewMemoryRecord) => {
      written.push(record)
      // Mirror Continuum's synchronous observe(): queued then immediately applied.
      _agent.session.append('continuum/memory-index-queued', {
        recordId: record.id, pendingRecords: 0, revision: 1,
      })
      _agent.session.append('continuum/memory-index-rebuilt', {
        scope: 'bounded', indexedRecords: 1, pendingRecords: 0, consumed: 1,
        appliedRecords: [{ recordId: record.id, revision: 1, terms: [] }],
        startedAt: 1, endedAt: 1,
      })
      return record
    },
    whenSettled: vi.fn(async () => {}),
    admitReplayedHistory: vi.fn(async () => { sequence.push('admit') }),
  }
  const create = vi.fn(async (options: CreateAgentOptions) => {
    const session = Session.create(options.sessionId, options.seed)
    const agent = Object.assign({} as Agent, {
      id: options.sessionId,
      session,
      followup: (_message: unknown) => {},
      whenIdle: async () => {},
    })
    agents.set(String(options.sessionId), agent)
    return { agent, dispose: async () => {} }
  })
  const ctx = new Context()
  ctx.provide('agents', { create, get: (id: SessionId) => agents.get(String(id)) })
  if (withMemory) ctx.provide('continuumMemory', memory)
  const server = new HarnessSdkJsonRpcServer(ctx, {
    request: async () => { throw new Error('unexpected host request') },
    notify: (method, params) => {
      notifications.push(params === undefined ? { method } : { method, params })
      if (method === 'session.event') {
        sequence.push(`event:${(params as SessionEventNotification).event.seq}`)
      }
    },
  })
  Object.assign(server, { initialized: true })
  servers.push(server)
  return { create, written, agents, server, memory, notifications, sequence }
}

describe('SDK history admission', () => {
  it('uses a native Session seed when Continuum is absent', async () => {
    const state = setup(false)
    const { create, agents, server } = state
    await server.prompt({ sessionId: 'control', contentBlocks: prompt, historyMessages: history })
    const options = create.mock.calls[0]?.[0]
    expect(options?.seed?.length).toBeGreaterThan(0)
    const text = agents.get('control')!.session.deriveMessages().flatMap(message => message.content)
      .map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(text).toContain('My brother is 28.')
    expect(text).toContain('I will remember that.')
  })

  it('keeps native history visible and delegates replay admission without direct writes', async () => {
    const { memory, written, agents, server } = setup(true)
    await server.prompt({ sessionId: 'replayed', contentBlocks: prompt, historyMessages: history })

    const text = agents.get('replayed')!.session.deriveMessages().flatMap(message => message.content)
      .map(block => block.type === 'text' ? block.text : '').join('\n')
    expect(text).toContain('My brother is 28.')
    expect(text).toContain('I will remember that.')
    expect(text).not.toContain('历史已导入 Continuum')
    expect(memory.admitReplayedHistory).toHaveBeenCalledOnce()
    expect(written).toEqual([])
  })

  it('publishes every constructor seed before replay admission', async () => {
    const { memory, notifications, sequence, server } = setup(true)

    await server.prompt({ sessionId: 'seed-events', contentBlocks: prompt, historyMessages: history })

    const seeds = notifications.flatMap((notification) => {
      if (notification.method !== 'session.event') return []
      const payload = notification.params as SessionEventNotification
      return payload.sourcePhase === 'history_replay' ? [payload] : []
    })
    expect(seeds).toHaveLength(7)
    expect(seeds.map(payload => payload.event.type)).toEqual([
      'turn/start', 'step/start', 'system/message', 'user/message',
      'assistant/message', 'step/end', 'turn/end',
    ])
    expect(sequence.slice(0, 7)).toEqual(seeds.map(payload => `event:${payload.event.seq}`))
    expect(sequence[7]).toBe('admit')
    expect(memory.admitReplayedHistory).toHaveBeenCalledOnce()
  })

  it('only emits aggregate replay diagnostics when enabled', async () => {
    const write = vi.spyOn(process.stderr, 'write').mockReturnValue(true)
    try {
      vi.stubEnv('DSH_HISTORY_DIAGNOSTICS', '')
      const { server } = setup(true)
      await server.prompt({ sessionId: 'diagnostic-off', contentBlocks: prompt, historyMessages: history })
      expect(write.mock.calls.filter(([line]) => String(line).startsWith('DSH_HISTORY_DIAG_NODE '))).toEqual([])

      vi.stubEnv('DSH_HISTORY_DIAGNOSTICS', '1')
      const enabled = setup(true)
      await enabled.server.prompt({ sessionId: 'diagnostic-on', contentBlocks: prompt, historyMessages: history })
      const lines = write.mock.calls.map(([line]) => String(line))
        .filter(line => line.startsWith('DSH_HISTORY_DIAG_NODE '))
      const records = lines.map(line => JSON.parse(line.slice('DSH_HISTORY_DIAG_NODE '.length)))
      expect(records.map(record => record.phase)).toEqual([
        'seed_start', 'seed_end', 'agent_create_end', 'publish_end', 'admission_start', 'admission_end',
      ])
      expect(records.map(record => record.historyMessages)).toEqual([2, 2, 2, 2, 2, 2])
      expect(records.map(record => record.seedEvents)).toEqual([0, 7, 7, 7, 7, 7])
      expect(records.map(record => record.publishedEvents)).toEqual([0, 0, 0, 7, 7, 7])
      for (const record of records) {
        expect(record).toEqual({
          phase: expect.any(String), elapsedMs: expect.any(Number), historyMessages: 2,
          seedEvents: expect.any(Number), publishedEvents: expect.any(Number),
          heapUsed: expect.any(Number), heapTotal: expect.any(Number), external: expect.any(Number), rss: expect.any(Number),
        })
        expect(record.heapUsed).toBeGreaterThan(0)
      }
      expect(lines.join('')).not.toMatch(/diagnostic-on|brother/)
    } finally {
      vi.unstubAllEnvs()
      write.mockRestore()
    }
  })

  it('rejects an unsupported history role at the JSON-RPC request boundary', async () => {
    const { create, server } = setup(false)
    await expect(server.handleRequest('session/prompt', {
      sessionId: 'invalid-role-history',
      contentBlocks: prompt,
      historyMessages: [{ role: 'system', content: 'not a user/assistant history message' }],
    })).rejects.toThrow(/role/)
    expect(create).not.toHaveBeenCalled()
  })

  it('rejects the superseded history field at the JSON-RPC request boundary', async () => {
    const { create, server } = setup(false)
    await expect(server.handleRequest('session/prompt', {
      sessionId: 'legacy-wire-history',
      contentBlocks: prompt,
      history,
    })).rejects.toThrow(/historyMessages/)
    expect(create).not.toHaveBeenCalled()
  })
})
