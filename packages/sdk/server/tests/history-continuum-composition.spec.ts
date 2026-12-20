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
import SessionStore, { Session, SessionId } from '@deepseek-ai/dsh-session'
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
const archivedTime = {
  raw: '2023/08/11 (Fri) 00:01', value: '2023-08-11T00:01', precision: 'minute', granularity: 'session', zone: 'unspecified',
}
const timeline = {
  version: 1, basis: 'session', source: 'fixture', messageCount: 3,
  historySha256: '724bce1f9cc71cc44368a13b0274d3a80db5cb28ac66fabf22a7cbc7765d24da',
  sha256: '17a27c47929fab2a068a854b42cd359eea0bebd544dfc83fe87385817c8c8894',
  segments: [
    { start: 0, end: 2, sourceSessionIndex: 0, rawMessageCount: 3, omittedMessageIndices: [1], statementTime: archivedTime },
    { start: 2, end: 3, sourceSessionIndex: 1, rawMessageCount: 1, omittedMessageIndices: [], statementTime: null },
  ],
}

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
    { name: 'native history', memoryEnabled: false, indexConfirmed: true, indexPending: false },
    { name: 'indexed Continuum', memoryEnabled: true, indexConfirmed: true, indexPending: false },
    { name: 'overlapping first replay', memoryEnabled: true, indexConfirmed: true, indexPending: false, parallel: true },
    { name: 'per-request concurrency', memoryEnabled: true, indexConfirmed: true, indexPending: false, parallel: true, requestLimits: true },
    { name: 'interrupted source append', memoryEnabled: true, indexConfirmed: true, indexPending: false, interruptAppend: true },
    { name: 'cancelled first replay', memoryEnabled: true, indexConfirmed: true, indexPending: false, parallel: true, cancelReplay: true },
    { name: 'cancelled request window', memoryEnabled: true, indexConfirmed: true, indexPending: false,
      parallel: true, cancelReplay: true, requested: 3 },
    { name: 'one admission slot', memoryEnabled: true, indexConfirmed: true, indexPending: false, parallel: true, slots: 1 },
    { name: 'unconfirmed Continuum index', memoryEnabled: true, indexConfirmed: false, indexPending: false },
    { name: 'pending Continuum index', memoryEnabled: true, indexConfirmed: false, indexPending: true },
  ])('uses the APUS memory configuration for $name', async ({
    memoryEnabled, indexConfirmed, indexPending, parallel = false, cancelReplay = false,
    slots = 4, interruptAppend = false, requestLimits = false, requested,
  }) => {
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
          historyReplayConcurrency: slots,
        } },
      ]))
      const started = Promise.withResolvers<undefined>()
      const release = Promise.withResolvers<undefined>()
      const judging = new Set<string>()
      const aborted = new Set<string>()
      let inProgress = 0
      let maximum = 0
      const overlap = async (kind: string, signal: AbortSignal): Promise<void> => {
        if (requestLimits) {
          signal.throwIfAborted()
          maximum = Math.max(maximum, ++inProgress)
          await new Promise<void>(resolve => setImmediate(resolve))
          inProgress--
          return
        }
        if (!parallel) return
        judging.add(kind)
        started.resolve(undefined)
        const cancelled = Promise.withResolvers<never>()
        const abort = () => { aborted.add(kind); cancelled.reject(signal.reason) }
        signal.addEventListener('abort', abort, { once: true })
        try {
          signal.throwIfAborted()
          await Promise.race([release.promise, cancelled.promise])
        } finally {
          signal.removeEventListener('abort', abort)
        }
      }
      const judge = vi.fn<NonNullable<ContinuumMemoryAdmitter['judgeExecution']>>(
        async (_agent, input, signal) => {
          await overlap('execution', signal)
          return input.candidates.map(candidate => ({ id: candidate.id, tags: ['history'] }))
        },
      )
      const classify: NonNullable<ContinuumMemoryAdmitter['classifyStoredMessage']> = async (_agent, candidate, _writeId, _isCurrent, signal) => {
        await overlap(candidate.content, signal)
        return { id: candidate.id, tags: ['history'], taxonomy: { version: 'test', sha256: '1'.repeat(64) } }
      }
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
          judgeExecution: judge,
          ...(parallel || interruptAppend ? { classifyStoredMessage: classify } : {}),
        } satisfies ContinuumMemoryAdmitter)
        rootContext.provide('sessionQuery', {
          observeSession: async (id: SessionId) => {
            const persistence = rootContext.get('sessionPersistence')
            if (persistence === undefined) throw new Error('session persistence is unavailable')
            const handle = await persistence.open(id, 'read').catch((error: unknown) => {
              if (error instanceof Error && error.name === 'SessionPersistenceNotFoundError') {
                throw Object.assign(new Error('session not found', { cause: error }), { code: 'SESSION_QUERY_SESSION_NOT_FOUND' })
              }
              throw error
            })
            await using reader = handle
            return { header: reader.header, [Symbol.dispose]: () => {} }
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
      }, { recordLlmDispatch: true, debugHistoryReplay: memoryEnabled, ...(requestLimits ? { debugHistoryCaseConcurrency: 4 } : {}) })
      const initialized = await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      expect(initialized.capabilities?.includes('native-history/open-v1') ?? false).toBe(!memoryEnabled)
      expect(initialized.capabilities).toContain('history-timeline-v1')
      if (requestLimits) {
        const messages = Array.from({ length: 4 }, (_, i) => [
          { role: 'user', content: `Input ${i}` }, { role: 'assistant', content: `Answer ${i}` },
        ]).flat()
        expect(initialized.capabilities).toContain('replay-concurrency-v1')
        for (const value of [0, -1, 1.5, true, '2', null, 5, 17]) {
          await expect(server.handleRequest('debug/session/replay-history', {
            replayId: 'invalid', sessionId: 'invalid', historyMessages: messages, historyReplayConcurrency: value,
          })).rejects.toThrow(/historyReplayConcurrency/)
        }
        expect(context.agents.get(SessionId('invalid'))).toBeUndefined()
        for (const value of [4, 1, 3, 2, undefined]) {
          maximum = 0
          judge.mockClear()
          const id = `request-window-${String(value)}`
          const request = {
            replayId: id, sessionId: id, historyMessages: messages,
            ...(value === undefined ? {} : { historyReplayConcurrency: value }),
          }
          const result = await server.handleRequest('debug/session/replay-history', request)
          expect(result).toMatchObject({ canPrompt: true, replayedTurns: 4, admittedRecords: 8 })
          expect(maximum).toBe(value ?? 4)
          expect(inProgress).toBe(0)
          expect(judge).toHaveBeenCalledTimes(4)
          expect(await server.handleRequest('debug/session/replay-history', request)).toEqual(result)
          await expect(server.handleRequest('debug/session/replay-history', { ...request, historyReplayConcurrency: value === 2 ? 3 : 2 }))
            .rejects.toThrow(/different history parameters/)
          expect(judge).toHaveBeenCalledTimes(4)
          await using reader = await context.sessionPersistence.open(SessionId(id), 'read')
          const events = (await reader.read()).events
          expect(events.flatMap(e => e.type === 'debug/history-replay-progress' ? [e.data.nextMessageIndex] : []))
            .toEqual([2, 4, 6, 8])
        }
        return
      }
      const sessionId = SessionId(`history-${memoryEnabled}`)
      let restoreIndex: (() => void) | undefined
      if (indexPending) {
        const append = Object.getOwnPropertyDescriptor(Session.prototype, 'append')?.value as Session['append']
        const interrupt = vi.spyOn(Session.prototype, 'append').mockImplementation(function (this: Session, ...args) {
          if (this.id === sessionId && args[0] === 'continuum/memory-index-rebuilt'
            && 'scope' in args[1] && args[1].scope === 'bounded') throw new Error('test interruption before index confirmation')
          return append.apply(this, args)
        })
        restoreIndex = () => { interrupt.mockRestore() }
      } else if (!indexConfirmed) {
        const memory = context.continuumMemory
        const originalController = memory.controller.bind(memory)
        const restores = new Map<ReturnType<typeof originalController>, () => void>()
        const controllerSpy = vi.spyOn(memory, 'controller').mockImplementation((agent) => {
          const controller = originalController(agent)
          if (!restores.has(controller)) {
            const observe = vi.spyOn(controller, 'observe').mockReturnValue([])
            restores.set(controller, () => { observe.mockRestore() })
          }
          return controller
        })
        restoreIndex = () => {
          controllerSpy.mockRestore()
          for (const restore of restores.values()) restore()
        }
      }
      if (memoryEnabled) {
        const replayParams = {
          replayId: `replay-${memoryEnabled}-${indexConfirmed}`,
          ...(requested === undefined ? {} : { historyReplayConcurrency: requested }),
          sessionId: String(sessionId),
          historyMessages: history,
          historyTimeline: timeline,
        }
        if (interruptAppend) {
          const append = Object.getOwnPropertyDescriptor(Session.prototype, 'append')?.value as Session['append']
          const interruption = new Error('interrupted before publishing sources')
          const fault = vi.spyOn(Session.prototype, 'append').mockImplementation(function (this: Session, ...args) {
            if (this.id === sessionId && args[0] === 'turn/start') throw interruption
            return append.apply(this, args)
          })
          try {
            await expect(server.handleRequest('debug/session/replay-history', replayParams)).rejects.toBe(interruption)
          } finally {
            fault.mockRestore()
          }
        }
        let replaying = server.handleRequest('debug/session/replay-history', replayParams)
        if (parallel) {
          await started.promise
          await new Promise<void>(resolve => setImmediate(resolve))
          const inFlight = [...judging].sort()
          const earlyProgress = context.agents.get(sessionId)?.session.snapshotEvents()
            .filter(event => event.type === 'debug/history-replay-progress')
          if (cancelReplay) {
            const rejected = expect(replaying).rejects.toThrow(/cancelled/)
            try {
              await expect(server.cancel({ sessionId: String(sessionId) })).resolves.toMatchObject({ cancelled: true })
              await rejected
              expect([...aborted].sort()).toEqual(inFlight)
              expect(context.agents.get(sessionId)?.session.snapshotEvents().filter(event => event.type === 'turn/start'))
                .toHaveLength(requested === 3 ? 2 : 1)
              await expect(server.prompt({ sessionId: String(sessionId), contentBlocks: [{ type: 'text', text: query }] }))
                .rejects.toThrow(/no durable receipt/)
            } finally {
              release.resolve(undefined)
            }
            replaying = server.handleRequest('debug/session/replay-history', replayParams)
          } else {
            release.resolve(undefined)
          }
          await replaying
          const expected = requested === 3 ? ['He moved to Paris.', 'My brother is 28.', 'execution']
            : slots > 1 ? ['My brother is 28.', 'execution'] : ['execution']
          expect(inFlight).toEqual(expected)
          expect(earlyProgress).toEqual([])
          expect(judging.has('He moved to Paris.')).toBe(true)
        }
        const replay = await replaying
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
          indexPersistence: indexConfirmed ? 'durable' : indexPending ? 'pending' : 'unverified',
          historyMode: 'continuum-active',
          canPrompt: indexConfirmed,
        })
        const replayedAgent = context.agents.get(sessionId)
        if (!indexConfirmed) await expect(server.handleRequest('session/prompt', {
          sessionId: String(sessionId), contentBlocks: [{ type: 'text', text: query }],
        })).rejects.toThrow(/no durable receipt/)
        restoreIndex?.()
        const judgedBefore = judge.mock.calls.length
        const retry = await server.handleRequest('debug/session/replay-history', replayParams)
        expect(judge).toHaveBeenCalledTimes(judgedBefore)
        if (indexConfirmed) expect(retry).toEqual(replay)
        else expect(retry).toMatchObject({ canPrompt: true, indexPersistence: 'durable', admittedRecords: 3 })
        expect(context.agents.get(sessionId)).toBe(replayedAgent)
        const conflictingSessionId = `${String(sessionId)}-conflict`
        await expect(server.handleRequest('debug/session/replay-history', {
          ...replayParams,
          sessionId: conflictingSessionId,
          historyMessages: [{ role: 'user', content: 'Different source text.' }],
          historyTimeline: undefined,
        })).rejects.toThrow(/different history parameters/)
        expect(context.agents.get(SessionId(conflictingSessionId))).toBeUndefined()
      } else {
        await expect(server.handleRequest('session/open-native-history', {
          sessionId: String(sessionId), historyMessages: history, historyTimeline: timeline,
        })).resolves.toEqual({ sessionId: String(sessionId) })
      }
      await using reader = await context.sessionPersistence.open(sessionId, 'read')
      const persisted = (await reader.read()).events
      const sources = persisted.filter(event => event.type === 'assistant/message' || (event.type === 'user/message' && event.data.source.kind === 'user'))
      const written = persisted.flatMap(event => event.type === 'continuum/memory-record' && event.data.operation === 'create' ? [event.data.record] : [])
      expect(sources).toHaveLength(3)
      if (memoryEnabled) {
        expect(written.flatMap(record => record.sourceTimes ?? []).sort((a, b) => a.messageIndex - b.messageIndex)).toEqual([
          { source: { sessionId, eventSeq: sources[0]!.seq }, sourceSessionIndex: 0, messageIndex: 0, rawMessageIndex: 0, role: 'user', statementTime: archivedTime },
          { source: { sessionId, eventSeq: sources[1]!.seq }, sourceSessionIndex: 0, messageIndex: 1, rawMessageIndex: 2, role: 'assistant', statementTime: archivedTime },
          { source: { sessionId, eventSeq: sources[2]!.seq }, sourceSessionIndex: 1, messageIndex: 2, rawMessageIndex: 0, role: 'user', statementTime: null },
        ])
      } else {
        expect(written).toEqual([])
        expect(persisted.some(event => event.type === 'debug/history-replay-intent')).toBe(false)
      }
      if (!indexConfirmed) {
        const agent = context.agents.get(sessionId)
        if (agent === undefined) throw new Error('the replayed Agent is missing')
        const events = agent.session.snapshotEvents()
        expect(adapter.requests).toHaveLength(0)
        expect(events.some(event => event.type === 'user/message'
          && textBlocks(event.data.content).includes(query))).toBe(false)
        expect(events.filter(event => event.type === 'continuum/memory-record' && event.data.operation === 'create')).toHaveLength(3)
        expect(events.filter(event => event.type === 'continuum/memory-index-queued')).toHaveLength(3)
        expect(events.filter(event => event.type === 'debug/history-replay').map(event => event.data.receipt.canPrompt))
          .toEqual([false, true])
        expect(events.filter(event => event.type === 'debug/history-replay-progress')).toHaveLength(2)
        expect(events.filter(event => event.type === 'assistant/message')).toHaveLength(1)
        expect(events.filter(event => event.type === 'user/message' && event.data.source.kind === 'user')).toHaveLength(2)
        await server.prompt({ sessionId: String(sessionId), contentBlocks: [{ type: 'text', text: query }] })
        await agent.whenIdle()
        expect(adapter.requests).toHaveLength(1)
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
        const firstHistoricalUser = notifications.findIndex((notification) => {
          if (notification.method !== 'session.event') return false
          const payload = notification.params as SessionEventNotification
          return payload.sourcePhase === 'history_replay' && payload.event.type === 'user/message'
        })
        expect(firstMemoryIndex).toBeGreaterThan(firstHistoricalUser)
        if (requested === 3) {
          // All three inputs fit one window. Recovery must settle that window before publishing its first checkpoint.
          expect(firstMemoryIndex).toBeGreaterThan(Math.max(...historyIndexes))
          const progress = notifications.findIndex(notification => notification.method === 'session.event'
            && (notification.params as SessionEventNotification).event.type === 'debug/history-replay-progress')
          expect(firstMemoryIndex).toBeLessThan(progress)
        } else {
          expect(firstMemoryIndex).toBeLessThan(Math.max(...historyIndexes))
        }
        expect(notifications.some(notification => notification.method === 'session.event'
          && (notification.params as SessionEventNotification).event.type === 'debug/history-replay')).toBe(true)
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
        if (!cancelReplay) expect(replayExecution).toHaveLength(2)
        else {
          // Cancellation and recovery retain separate audit rows for the same step.
          const records = events.filter(e => e.type === 'continuum/memory-record'
            && e.data.origin === 'execution' && Number(e.seq) < Number(currentQuery.seq))
          expect(records).toHaveLength(1)
          expect(new Set(replayExecution.filter(write => write.candidates.length !== 0).map(write => write.writeId)).size).toBe(1)
        }
        const assistantSource = events.find(event => event.type === 'assistant/message')
        expect(assistantSource?.type).toBe('assistant/message')
        if (assistantSource?.type !== 'assistant/message') throw new Error('the replayed assistant source is missing')
        if (!cancelReplay) {
          expect(replayExecution.flatMap(write => write.candidates).flatMap(candidate => candidate.sourceRefs)).toEqual([
            { sessionId: agent.session.id, eventSeq: assistantSource.seq },
          ])
          expect(replayExecution.map(write => write.coverage)).toEqual([
            { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
            { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
          ])
        } else {
          const latest = [...new Map(replayExecution.map(write => [write.triggerRef?.eventSeq, write])).values()]
          expect(latest).toHaveLength(2)
          expect(latest.flatMap(write => write.candidates).flatMap(candidate => candidate.sourceRefs)).toEqual([
            { sessionId: agent.session.id, eventSeq: assistantSource.seq },
          ])
          expect(latest.map(write => write.coverage)).toEqual([
            { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
            { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
          ])
        }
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
      const mount = () => boot('sdk-history-attachment-test', configPath, [], (rootContext) => {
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
        rootContext.provide('sessionQuery', {
          observeSession: async (id: SessionId) => {
            const persistence = rootContext.get('sessionPersistence')
            if (persistence === undefined) throw new Error('session persistence is unavailable')
            await using handle = await persistence.open(id, 'read')
            return { header: handle.header, [Symbol.dispose]: () => {} }
          },
        })
      })
      context = await mount()
      const adapter = new MockAdapter([textResponse('ok')])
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
      const replayParams = {
        replayId: 'replay-file', sessionId: 'history-file',
        historyMessages: [{
          role: 'user', content: [
            { type: 'text', text: 'Attached fact: ' },
            { type: 'file', attachment: file },
          ],
        }, {
          role: 'assistant', content: [{ type: 'image', attachment: image }],
        }],
      }
      const replay = await server.handleRequest('debug/session/replay-history', replayParams)
      expect(replay).toMatchObject({
        canPrompt: true, sourcePersistence: 'durable', historyMode: 'native',
        attachments: { total: 2, missing: 0, unverified: 0 },
      })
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
      })).rejects.toMatchObject({ data: { canPrompt: false, attachments: { total: 1, missing: 1, unverified: 0 } } })
      expect(context.agents.get(SessionId('history-missing-file'))).toBeUndefined()
      await expect(server.handleRequest('debug/session/replay-history', {
        replayId: 'replay-unverified-file', sessionId: 'history-unverified-file',
        historyMessages: [{ role: 'user', content: [{ type: 'file', attachment: { ...file, bytes: file.bytes + 1 } }] }],
      })).rejects.toMatchObject({ data: { canPrompt: false, attachments: { total: 1, missing: 0, unverified: 1 } } })
      expect(context.agents.get(SessionId('history-unverified-file'))).toBeUndefined()
      expect(adapter.requests).toEqual([])

      const filePath = context.attachments.fileHostPath(file)
      if (filePath === undefined) throw new Error('the fixture did not store the file on disk')
      const prompt = { sessionId: 'history-file', contentBlocks: [{ type: 'text' as const, text: query }] }
      await rm(filePath)
      await expect(server.prompt(prompt)).rejects.toThrow(/replay attachment.*not readable/)
      expect(await server.handleRequest('debug/session/replay-history', replayParams)).toEqual(replay)
      await server.shutdown()
      await context.fiber.dispose()
      context = await mount()
      context.llm.registerAdapter(['recording'], adapter)
      server = new HarnessSdkJsonRpcServer(context, {
        request: async () => { throw new Error('unexpected host JSON-RPC request') },
        notify: () => {},
      }, { debugHistoryReplay: true })
      await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      await expect(server.prompt(prompt)).rejects.toThrow(/replay attachment.*not readable/)
      expect(adapter.requests).toEqual([])
      expect(await context.attachments.saveFile({ data: Uint8Array.of(0, 1, 2, 255), name: file.name })).toEqual(file)
      await expect(server.prompt(prompt)).resolves.toHaveProperty('messageId')
      const restored = context.agents.get(SessionId('history-file'))
      if (restored === undefined) throw new Error('the restored Agent is missing')
      await restored.whenIdle()
      expect(adapter.requests).toHaveLength(1)
    } finally {
      await server?.shutdown()
      await context?.fiber.dispose()
      await rm(root, { recursive: true, force: true })
    }
  }, 20_000)
})
