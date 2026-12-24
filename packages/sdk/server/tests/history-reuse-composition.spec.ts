import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { boot } from '@deepseek-ai/dsh-app-boot'
import type { Context } from '@deepseek-ai/cordis'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import ContinuumMemory, { type ContinuumMemoryAdmitter } from '@deepseek-ai/dsh-continuum'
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
const nativeHistory = history.map(({ role, content }) => ({ role, content: [{ type: 'text' as const, text: content }] }))

describe('verified settled history reuse through the SDK server', () => {
  it.each(['events', 'reference'] as const)('rebinds a nonzero replay prefix via %s without repeating historical judgements', async (source) => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-sdk-history-reuse-'))
    let context: Context | undefined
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
          enabled: true, mode: 'active', admission: 'user-message', executionAdmission: 'verified',
          scopes: ['workspace'], sharing: 'scoped', userPartition: 'reuse-test-user',
          maxCandidates: 8, maxExcerptBytes: 2048, maxTotalBytes: 8192, historyReplayConcurrency: 4,
        } },
      ]))
      const judge = vi.fn<NonNullable<ContinuumMemoryAdmitter['judgeExecution']>>(async (_agent, input) =>
        input.candidates.map(candidate => ({ id: candidate.id, tags: ['history'] })))
      const classify = vi.fn<NonNullable<ContinuumMemoryAdmitter['classifyStoredMessage']>>(async (_agent, candidate) => ({
        id: candidate.id, tags: ['history'], taxonomy: { version: 'test', sha256: '1'.repeat(64) },
      }))
      context = await boot('sdk-history-reuse-test', configPath, [], (rootContext) => {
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
        rootContext.provide('jev', {})
        rootContext.provide('continuumMemoryAdmitter', {
          admit: async () => ({ admitted: [] }),
          classifyStoredMessage: classify, judgeExecution: judge,
        } satisfies ContinuumMemoryAdmitter)
      })
      const adapter = new MockAdapter([textResponse('28')])
      context.llm.registerAdapter(['recording'], adapter)
      const server = new HarnessSdkJsonRpcServer(context, {
        request: async () => { throw new Error('unexpected host request') },
        notify: () => {},
      }, { recordLlmDispatch: true, debugHistoryReplay: true, approvalPolicy: 'never' })
      const initialized = await server.initialize({ cwd: root, provider: 'recording', model: 'recording' })
      expect(initialized.capabilities).toContain('history-reuse-v1')
      const oldSessionId = 'old-replay-session'
      const oldReplayId = 'old-replay-id'
      console.log('reuse-test: before old replay')
      const oldResult = await server.handleRequest('debug/session/replay-history', {
        sessionId: oldSessionId, replayId: oldReplayId, historyMessages: nativeHistory,
      })
      expect(oldResult).toMatchObject({ canPrompt: true })
      console.log('reuse-test: old replay complete')
      const callsAfterOldReplay = { judge: judge.mock.calls.length, classify: classify.mock.calls.length }
      await using oldHandle = await context.sessionPersistence.open(SessionId(oldSessionId), 'read')
      const oldEvents = (await oldHandle.read()).events
      const start = oldEvents.findIndex(event => event.type === 'debug/history-replay-intent')
      const end = oldEvents.findLastIndex(event => event.type === 'debug/history-replay'
        && event.data.receipt.canPrompt)
      expect(start).toBeGreaterThan(0)
      expect(end).toBeGreaterThan(start)
      const newSessionId = 'new-replay-session'
      const newReplayId = 'new-replay-id'
      console.log('reuse-test: before reused replay')
      const newResult = await server.handleRequest('debug/session/replay-history', {
        sessionId: newSessionId, replayId: newReplayId, historyMessages: history,
        settledReuse: {
          sourceSessionId: oldSessionId, sourceReplayId: oldReplayId,
          ...(source === 'events' ? { sourceEvents: oldEvents.slice(start, end + 1) } : { sourceThroughSeq: oldEvents[end]?.seq }),
        },
      })
      expect(newResult).toMatchObject({ canPrompt: true, sessionId: newSessionId, replayId: newReplayId })
      console.log('reuse-test: reused replay complete')
      expect(judge).toHaveBeenCalledTimes(callsAfterOldReplay.judge)
      expect(classify).toHaveBeenCalledTimes(callsAfterOldReplay.classify)
      expect(adapter.requests).toEqual([])
      await using newHandle = await context.sessionPersistence.open(SessionId(newSessionId), 'read')
      const newEvents = (await newHandle.read()).events
      expect(newEvents.some(event => event.type === 'llm/dispatch')).toBe(false)
      for (const event of newEvents) {
        if (event.type !== 'continuum/memory-record') continue
        expect(event.data.record.sourceRefs.every(ref => ref.sessionId === newSessionId)).toBe(true)
      }
    } finally {
      await context?.fiber.dispose()
      await rm(root, { recursive: true, force: true })
    }
  })
})
