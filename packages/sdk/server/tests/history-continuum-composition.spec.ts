import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { boot } from '@deepseek-ai/dsh-app-boot'
import type { Context } from '@deepseek-ai/cordis'
import type { SessionEventNotification } from '@deepseek-ai/dsh-sdk-protocol'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import { AttachmentId } from '@deepseek-ai/dsh-attachment'
import LocalAttachmentStore from '@deepseek-ai/dsh-attachment-local'
import ContinuumMemory, { type ContinuumMemoryAdmitter } from '@deepseek-ai/dsh-continuum'
import LlmRuntime from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import JsonlSessionPersistence from '@deepseek-ai/dsh-session-persistence-jsonl'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime from '@deepseek-ai/dsh-tools'
import TokenMeter from '@deepseek-ai/dsh-token-meter'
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
        { id: 'tokenMeter', name: 'cordis:token-meter' },
        { id: 'agents', name: 'cordis:agents' },
        { id: 'loop', name: 'cordis:loop', config: { agents: [] } },
        { id: 'memory', name: 'cordis:memory', config: {
          enabled: memoryEnabled,
          mode: memoryEnabled ? 'active' : 'off',
          admission: 'user-message',
          executionAdmission: memoryEnabled ? 'verified' : 'off',
          scopes: ['workspace'],
          maxCandidates: 8,
          maxExcerptBytes: 200,
          maxTotalBytes: 2048,
          historyRetainTokens: 1,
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
          'token-meter': TokenMeter,
          agents: AgentRegistry,
          loop: AgentLoop,
          memory: ContinuumMemory,
        })
        // Continuum's feature switch requires the Reflex service to be present.
        // The history write path does not call Jev; this test keeps that boundary local.
        rootContext.provide('jev', {})
        rootContext.provide('continuumMemoryAdmitter', {
          admit: async () => ({ admitted: [] }),
          judgeExecution: async (_agent, input) => input.candidates.map(candidate => ({ id: candidate.id, tags: ['history'] })),
        } satisfies ContinuumMemoryAdmitter)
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
      }, { recordLlmDispatch: true, debugHistoryReplay: memoryEnabled })
      const initialized = await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      expect(initialized.capabilities?.includes('native-history/open-v1') ?? false).toBe(!memoryEnabled)
      const sessionId = SessionId(`history-${memoryEnabled}`)
      if (!indexConfirmed) {
        const memory = context.continuumMemory
        const originalController = memory.controller.bind(memory)
        vi.spyOn(memory, 'controller').mockImplementation((agent) => {
          const controller = originalController(agent)
          vi.spyOn(controller, 'observe').mockReturnValue([])
          return controller
        })
      }
      if (memoryEnabled) {
        const replayParams = {
          replayId: `replay-${memoryEnabled}-${indexConfirmed}`,
          sessionId: String(sessionId),
          historyMessages: history,
        }
        const replay = await server.handleRequest('debug/session/replay-history', replayParams)
        expect(replay).toMatchObject({
          replayId: `replay-${memoryEnabled}-${indexConfirmed}`,
          sessionId: String(sessionId),
          replayedMessages: 3,
          replayedTurns: 2,
          admittedRecords: 3,
          deduplicatedRecords: 0,
          rejectedCandidates: 0,
          failedCandidates: 0,
          uncoveredSources: 0,
          sourcePersistence: 'durable',
          indexPersistence: indexConfirmed ? 'durable' : 'unverified',
          historyMode: 'continuum-active',
          canPrompt: indexConfirmed,
        })
        const replayedAgent = context.agents.get(sessionId)
        const retry = await server.handleRequest('debug/session/replay-history', replayParams)
        expect(retry).toEqual(replay)
        expect(context.agents.get(sessionId)).toBe(replayedAgent)
        const conflictingSessionId = `${String(sessionId)}-conflict`
        await expect(server.handleRequest('debug/session/replay-history', {
          ...replayParams,
          sessionId: conflictingSessionId,
          historyMessages: [{ role: 'user', content: 'Different source text.' }],
        })).rejects.toThrow(/different history parameters/)
        expect(context.agents.get(SessionId(conflictingSessionId))).toBeUndefined()
      } else {
        await expect(server.handleRequest('session/open-native-history', {
          sessionId: String(sessionId), historyMessages: history,
        })).resolves.toEqual({ sessionId: String(sessionId) })
      }
      if (!indexConfirmed) {
        const agent = context.agents.get(sessionId)
        if (agent === undefined) throw new Error('the replayed Agent is missing')
        const events = agent.session.snapshotEvents()
        expect(adapter.requests).toHaveLength(0)
        expect(events.some(event => event.type === 'user/message'
          && textBlocks(event.data.content).includes(query))).toBe(false)
        expect(events.filter(event => event.type === 'continuum/memory-write-result'
          && event.data.origin === 'user-message')).toHaveLength(2)
        return
      }
      await server.prompt({
        sessionId: String(sessionId),
        contentBlocks: [{ type: 'text' as const, text: query }],
      })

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
      const requestMessages = adapter.requests[0]!.messages
      const request = JSON.stringify(requestMessages)
      expect(request).toContain(query)
      if (memoryEnabled) {
        expect(requestMessages.some(message => message.source?.kind === 'continuum-memory')).toBe(true)
        expect(request).toContain('My brother is 28.')
        expect(request).toContain('He moved to Paris.')
        expect(request).not.toContain('"text":"My brother is 28."')
        expect(request).not.toContain('"text":"I will remember that."')
        expect(request).not.toContain('"text":"He moved to Paris."')
      } else {
        expect(request).toContain('"text":"My brother is 28."')
        expect(request).toContain('"text":"I will remember that."')
        expect(request).toContain('"text":"He moved to Paris."')
      }
      expect(request).not.toContain('历史已导入 Continuum')
      expect(request).not.toContain('user: My brother is 28.')
      const replayCandidates = events.filter(event => event.type === 'continuum/memory-write-candidates'
        && event.data.origin === 'user-message'
        && Number(event.data.triggerRef?.eventSeq) < Number(currentQuery.seq))
      const replayResults = events.filter(event => event.type === 'continuum/memory-write-result'
        && event.data.origin === 'user-message'
        && Number(event.data.triggerRef?.eventSeq) < Number(currentQuery.seq))
      const replayExecution = events.flatMap(event => event.type === 'continuum/memory-write-candidates'
        && event.data.origin === 'execution'
        && Number(event.data.triggerRef?.eventSeq) < Number(currentQuery.seq)
        ? [event.data] : [])
      if (memoryEnabled) {
        expect(context.continuumMemory.state()).toMatchObject({ enabled: true, mode: 'active' })
        expect(replayCandidates).toHaveLength(2)
        expect(replayResults).toHaveLength(2)
        expect(replayExecution).toHaveLength(2)
        const assistantSource = events.find(event => event.type === 'assistant/message')
        expect(assistantSource?.type).toBe('assistant/message')
        if (assistantSource?.type !== 'assistant/message') throw new Error('the replayed assistant source is missing')
        expect(replayExecution.flatMap(write => write.candidates).flatMap(candidate => candidate.sourceRefs)).toEqual([
          { sessionId: agent.session.id, eventSeq: assistantSource.seq },
        ])
        expect(replayExecution.map(write => write.coverage)).toEqual([
          { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
          { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
        ])
        expect(replayQueued).toHaveLength(indexConfirmed ? 3 : 0)
        if (indexConfirmed) {
          expect(replayQueued.every(queuedEvent => appliedRecords.some(record =>
            Number(record.seq) < Number(currentQuery.seq)
            && String(record.recordId) === String(queuedEvent.data.recordId)))).toBe(true)
        }
      } else {
        expect(replayCandidates).toHaveLength(0)
        expect(replayResults).toHaveLength(0)
        expect(replayExecution).toHaveLength(0)
        expect(queued).toHaveLength(0)
      }

      const dispatch = events.findLast(event => event.type === 'llm/dispatch')
      if (dispatch?.type !== 'llm/dispatch') throw new Error('the model dispatch was not recorded')
      const persistedNextSeq = Number(agent.session.seq)
      const beforeRelease = await server.requestView({
        sessionId: String(sessionId), dispatchSeq: Number(dispatch.seq),
      })
      expect(beforeRelease.messages).toEqual(requestMessages)
      const recallDecision = events.findLast(event => event.type === 'continuum/memory-recall-decision')
      if (memoryEnabled) {
        if (recallDecision?.type !== 'continuum/memory-recall-decision') {
          throw new Error('the memory recall decision was not recorded')
        }
        const recalled = requestMessages.filter(message => message.source?.kind === 'continuum-memory')
        expect(recalled).toHaveLength(1)
        const [message] = recalled
        if (message === undefined) throw new Error('the adapter did not receive the recall message')
        expect(recallDecision.data.resultMessageId).toBe(message.id)
        const committed = events.find(event => event.type === 'user/message' && event.data.id === message.id)
        if (committed === undefined) throw new Error('the recall message was not committed')
        expect(Number(committed.seq)).toBeLessThanOrEqual(Number(dispatch.data.prefixEnd))
      } else {
        expect(recallDecision).toMatchObject({ data: { outcome: 'skipped', reason: 'unavailable' } })
        expect(recallDecision?.data.resultMessageId).toBeUndefined()
        expect(beforeRelease.messages.some(message => message.source?.kind === 'continuum-memory')).toBe(false)
      }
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
      const secondMessages = adapter.requests[1]!.messages
      const resumedEvents = resumed.session.snapshotEvents()
      const secondDispatch = resumedEvents.findLast(event => event.type === 'llm/dispatch')
      if (secondDispatch?.type !== 'llm/dispatch' || secondDispatch.seq === dispatch.seq) {
        throw new Error('the resumed model dispatch was not recorded separately')
      }
      const secondView = await server.requestView({
        sessionId: String(sessionId), dispatchSeq: Number(secondDispatch.seq),
      })
      expect(secondView.messages).toEqual(secondMessages)
      expect(await server.requestView({
        sessionId: String(sessionId), dispatchSeq: Number(dispatch.seq),
      })).toEqual(beforeRelease)
      const secondRequest = JSON.stringify(secondMessages)
      expect(secondRequest).toContain('How old is my brother now?')
      if (memoryEnabled) {
        expect(secondMessages.some(message => message.source?.kind === 'continuum-memory')).toBe(true)
        expect(secondRequest).not.toContain('"text":"My brother is 28."')
      } else {
        expect(secondRequest).toContain('"text":"My brother is 28."')
      }
      expect(secondRequest).not.toContain('历史已导入 Continuum')
      expect(secondRequest).not.toContain('user: My brother is 28.')
    } finally {
      await server?.shutdown()
      await context?.fiber.dispose()
      await rm(root, { recursive: true, force: true })
    }
  }, 20_000)

  it('replays verified file and image references and rejects an unknown digest before Agent creation', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-sdk-history-attachment-'))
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
        { id: 'attachments', name: 'cordis:attachments', config: { dshHome: join(root, 'home') } },
      ]))
      context = await boot('sdk-history-attachment-test', configPath, [], (rootContext) => {
        Object.assign(rootContext.loader.builtins, {
          projection: SessionProjectionRegistry,
          llm: LlmRuntime,
          sessions: SessionStore,
          persistence: JsonlSessionPersistence,
          prompt: SystemPrompt,
          tools: ToolRuntime,
          agents: AgentRegistry,
          loop: AgentLoop,
          attachments: LocalAttachmentStore,
        })
      })
      const adapter = new MockAdapter([])
      context.llm.registerAdapter(['recording'], adapter)
      server = new HarnessSdkJsonRpcServer(context, {
        request: async () => { throw new Error('unexpected host JSON-RPC request') },
        notify: () => {},
      }, { debugHistoryReplay: true })
      await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      const file = await context.attachments.saveFile({ data: Uint8Array.of(0, 1, 2, 255), name: 'fact.bin' })
      const image = await context.attachments.saveImage({
        data: Buffer.from(
          'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAACXBIWXMAAAPoAAAD6AG1e1JrAAAADElEQVQImWNgZGIGAAAOAAeCcsnOAAAAAElFTkSuQmCC',
          'base64',
        ),
        mediaType: 'image/png',
      })
      const replay = await server.handleRequest('debug/session/replay-history', {
        replayId: 'replay-file', sessionId: 'history-file',
        historyMessages: [{
          role: 'user', content: [
            { type: 'text', text: 'Attached fact: ' },
            { type: 'file', attachment: file },
          ],
        }, {
          role: 'assistant', content: [{ type: 'image', attachment: image }],
        }],
      })
      expect(replay).toMatchObject({ canPrompt: true, sourcePersistence: 'durable', historyMode: 'native' })
      const agent = context.agents.get(SessionId('history-file'))
      if (agent === undefined) throw new Error('the file-history Agent is missing')
      const source = agent.session.snapshotEvents().find(event => event.type === 'user/message')
      expect(source?.type === 'user/message' ? source.data.content : undefined).toEqual([
        { type: 'text', text: 'Attached fact: ' },
        { type: 'file', attachment: file },
      ])
      const assistantSource = agent.session.snapshotEvents().find(event => event.type === 'assistant/message')
      expect(assistantSource?.type === 'assistant/message'
        ? assistantSource.data.message.content : undefined).toEqual([{ type: 'image', attachment: image }])

      await expect(server.handleRequest('debug/session/replay-history', {
        replayId: 'replay-missing-file', sessionId: 'history-missing-file',
        historyMessages: [{
          role: 'user', content: [{
            type: 'file', attachment: {
              attachmentId: AttachmentId(`sha256:${'00'.repeat(32)}`), name: 'missing.bin', bytes: 4,
            },
          }],
        }],
      })).rejects.toThrow()
      expect(context.agents.get(SessionId('history-missing-file'))).toBeUndefined()
      expect(adapter.requests).toEqual([])
    } finally {
      await server?.shutdown()
      await context?.fiber.dispose()
      await rm(root, { recursive: true, force: true })
    }
  }, 20_000)
})
