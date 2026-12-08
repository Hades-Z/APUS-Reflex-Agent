import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { boot } from '@deepseek-ai/dsh-app-boot'
import type { Context } from '@deepseek-ai/cordis'
import type { SessionEventNotification } from '@deepseek-ai/dsh-sdk-protocol'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import ContinuumMemory from '@deepseek-ai/dsh-continuum'
import LlmRuntime from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import JsonlSessionPersistence from '@deepseek-ai/dsh-session-persistence-jsonl'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import { MockAdapter, textResponse } from '../../../core/agent-loop/tests/mock-adapter.ts'
import { describe, expect, it, vi } from 'vitest'
import { HarnessSdkJsonRpcServer } from '../src/index.ts'

const history = [
  { role: 'user' as const, content: 'My brother is 28.' },
  { role: 'assistant' as const, content: 'I will remember that.' },
  { role: 'user' as const, content: 'He moved to Paris.' },
]
const query = 'How old is my brother?'

function textBlocks(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.flatMap((block: unknown): string[] => {
    if (typeof block === 'object' && block !== null && 'type' in block && block.type === 'text'
      && 'text' in block && typeof block.text === 'string') return [block.text]
    return []
  })
}

describe('two-phase history through a real Loader composition', () => {
  it.each([
    { name: 'native history', memoryEnabled: false, indexConfirmed: true },
    { name: 'indexed Continuum', memoryEnabled: true, indexConfirmed: true },
    { name: 'unconfirmed Continuum index', memoryEnabled: true, indexConfirmed: false },
  ])('uses the APUS memory configuration for $name', async ({ memoryEnabled, indexConfirmed }) => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-sdk-history-continuum-'))
    let context: Context | undefined
    let server: HarnessSdkJsonRpcServer | undefined
    try {
      const configPath = join(root, 'cordis.yml')
      await writeFile(configPath, JSON.stringify([
        { id: 'projection', name: 'cordis:projection' },
        { id: 'llm', name: 'cordis:llm' },
        { id: 'sessions', name: 'cordis:sessions' },
        { id: 'persistence', name: 'cordis:persistence', config: { root: join(root, 'sessions'), compression: 'none' } },
        { id: 'prompt', name: 'cordis:prompt', config: {
          personaPrefix: '', personaSuffix: '', includeHarnessIdentity: false, includeRuntimeContext: false,
        } },
        { id: 'tools', name: 'cordis:tools' },
        { id: 'agents', name: 'cordis:agents' },
        { id: 'loop', name: 'cordis:loop', config: { agents: [] } },
        { id: 'memory', name: 'cordis:memory', config: {
          enabled: memoryEnabled,
          mode: memoryEnabled ? 'active' : 'off',
          admission: 'user-message',
          scopes: ['workspace'],
          maxCandidates: 8,
          maxExcerptBytes: 200,
          maxTotalBytes: 2048,
        } },
      ]))
      context = await boot('sdk-history-test', configPath, [], (rootContext) => {
        Object.assign(rootContext.loader.builtins, {
          projection: SessionProjectionRegistry,
          llm: LlmRuntime,
          sessions: SessionStore,
          persistence: JsonlSessionPersistence,
          prompt: SystemPrompt,
          tools: ToolRuntime,
          agents: AgentRegistry,
          loop: AgentLoop,
          memory: ContinuumMemory,
        })
        // Continuum's feature switch requires the Reflex service to be present.
        // The history write path does not call Jev; this test keeps that boundary local.
        rootContext.provide('jev', {})
        rootContext.provide('sessionQuery', {
          observeSession: async (id: SessionId) => {
            const persistence = rootContext.get('sessionPersistence')
            if (persistence === undefined) throw new Error('session persistence is unavailable')
            const handle = await persistence.open(id, 'read')
            try {
              return { header: handle.header }
            } finally {
              await handle.close()
            }
          },
        })
      })
      const adapter = new MockAdapter([textResponse('28'), textResponse('28 again')])
      context.llm.registerAdapter(['recording'], adapter)
      const notifications: { method: string; params?: object }[] = []
      server = new HarnessSdkJsonRpcServer(context, {
        request: async () => { throw new Error('unexpected host JSON-RPC request') },
        notify: (method, params) => {
          notifications.push(params === undefined ? { method } : { method, params })
        },
      }, { recordLlmDispatch: true })
      await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      const sessionId = SessionId(`history-${memoryEnabled}`)
      const prompt = {
        sessionId: String(sessionId),
        contentBlocks: [{ type: 'text' as const, text: query }],
        historyMessages: history,
      }
      if (!indexConfirmed) {
        const memory = context.continuumMemory
        const originalController = memory.controller.bind(memory)
        vi.spyOn(memory, 'controller').mockImplementation((agent) => {
          const controller = originalController(agent)
          vi.spyOn(controller, 'observe').mockReturnValue([])
          return controller
        })
      }
      await server.prompt(prompt)

      const agent = context.agents.get(sessionId)
      if (agent === undefined) throw new Error('the Loader-created SDK Agent is missing')
      await agent.whenIdle()
      const events = agent.session.snapshotEvents()
      const currentQuery = events.findLast(event => event.type === 'user/message'
        && textBlocks(event.data.content).includes(query))
      if (currentQuery === undefined) throw new Error('the current query was not logged')
      const queued = events.filter(event => event.type === 'continuum/memory-index-queued')
      const replayQueued = queued.filter(event => Number(event.seq) < Number(currentQuery.seq))
      const appliedRecords = events.flatMap((event) => {
        if (event.type !== 'continuum/memory-index-rebuilt' || event.data.scope !== 'bounded') return []
        return (event.data.appliedRecords ?? []).map(record => ({ seq: event.seq, recordId: record.recordId }))
      })
      expect(adapter.requests).toHaveLength(1)
      const historyIndexes = notifications.flatMap((notification, index) => {
        if (notification.method !== 'session.event') return []
        const payload = notification.params as SessionEventNotification
        return payload.sourcePhase === 'history_replay' ? [index] : []
      })
      expect(historyIndexes).toHaveLength(12)
      const firstMemoryIndex = notifications.findIndex((notification) => {
        if (notification.method !== 'session.event') return false
        const payload = notification.params as SessionEventNotification
        return payload.event.type.startsWith('continuum/')
      })
      if (memoryEnabled) {
        expect(firstMemoryIndex).toBeGreaterThan(Math.max(...historyIndexes))
      }
      const request = JSON.stringify(adapter.requests[0]!.messages)
      expect(request).toContain(query)

      expect(request).toContain('"text":"My brother is 28."')
      expect(request).toContain('"text":"I will remember that."')
      expect(request).toContain('"text":"He moved to Paris."')
      expect(request).not.toContain('历史已导入 Continuum')
      expect(request).not.toContain('user: My brother is 28.')
      const replayCandidates = events.filter(event => event.type === 'continuum/memory-write-candidates'
        && event.data.origin === 'user-message'
        && Number(event.data.triggerRef?.eventSeq) < Number(currentQuery.seq))
      const replayResults = events.filter(event => event.type === 'continuum/memory-write-result'
        && event.data.origin === 'user-message'
        && Number(event.data.triggerRef?.eventSeq) < Number(currentQuery.seq))
      if (memoryEnabled) {
        expect(context.continuumMemory.state()).toMatchObject({ enabled: true, mode: 'active' })
        expect(replayCandidates).toHaveLength(2)
        expect(replayResults).toHaveLength(2)
        expect(replayQueued).toHaveLength(indexConfirmed ? 2 : 0)
        if (indexConfirmed) {
          expect(replayQueued.every(queuedEvent => appliedRecords.some(record =>
            Number(record.seq) < Number(currentQuery.seq)
            && String(record.recordId) === String(queuedEvent.data.recordId)))).toBe(true)
        }
      } else {
        expect(replayCandidates).toHaveLength(0)
        expect(replayResults).toHaveLength(0)
        expect(queued).toHaveLength(0)
      }

      const dispatch = events.findLast(event => event.type === 'llm/dispatch')
      if (dispatch?.type !== 'llm/dispatch') throw new Error('the model dispatch was not recorded')
      const persistedNextSeq = Number(agent.session.seq)
      const beforeRelease = await server.requestView({
        sessionId: String(sessionId), dispatchSeq: Number(dispatch.seq),
      })
      const released = await server.handleRequest('session/release', { sessionId: String(sessionId) })
      expect(released).toEqual({ sessionId: String(sessionId), released: true })
      expect(context.agents.get(sessionId)).toBeUndefined()

      const afterRelease = await server.requestView({
        sessionId: String(sessionId), dispatchSeq: Number(dispatch.seq),
      })
      expect(afterRelease).toEqual(beforeRelease)

      await server.prompt({
        sessionId: String(sessionId),
        contentBlocks: [{ type: 'text', text: 'How old is my brother now?' }],
      })
      const resumed = context.agents.get(sessionId)
      if (resumed === undefined) throw new Error('the persisted Agent was not resumed')
      await resumed.whenIdle()
      expect(adapter.requests).toHaveLength(2)
      expect(Number(resumed.session.seq)).toBeGreaterThan(persistedNextSeq)
      const secondRequest = JSON.stringify(adapter.requests[1]!.messages)
      expect(secondRequest).toContain('How old is my brother now?')
      expect(secondRequest).toContain('"text":"My brother is 28."')
      expect(secondRequest).not.toContain('历史已导入 Continuum')
      expect(secondRequest).not.toContain('user: My brother is 28.')
    } finally {
      await server?.shutdown()
      await context?.fiber.dispose()
      await rm(root, { recursive: true, force: true })
    }
  }, 20_000)
})
