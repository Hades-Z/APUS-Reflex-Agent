import { Context } from '@deepseek-ai/cordis'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import LlmRuntime, { createUserMessage, type StreamChunk } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime, { defineTool } from '@deepseek-ai/dsh-tools'
import { expect, it, onTestFinished } from 'vitest'
import { MockAdapter, maxTokensResponse, textResponse, toolCallResponse } from '../../../core/agent-loop/tests/mock-adapter.ts'
import { installLookupBudget } from '../src/lookup-budget.ts'

async function answer(script: StreamChunk[][], replay: 'granted' | 'denied' | 'none' = 'granted') {
  const ctx = new Context()
  onTestFinished(() => ctx.fiber.dispose())
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SessionStore)
  await ctx.plugin(SessionProjectionRegistry)
  await ctx.plugin(SystemPrompt, { personaPrefix: '', personaSuffix: '', includeHarnessIdentity: false, includeRuntimeContext: true })
  await ctx.plugin(ToolRuntime)
  await ctx.plugin(AgentRegistry)
  await ctx.plugin(AgentLoop, { agents: [] })
  ctx.tools.register(defineTool({
    name: 'history_search', description: 'Search the current session.', parameters: { query: { type: 'string' } },
    output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
    execute: async () => 'No match.',
  }))
  installLookupBudget(ctx, () => true, 1, 1)
  const adapter = new MockAdapter(script)
  ctx.llm.registerAdapter(['recording'], adapter)
  const agent = await ctx.agentLoop.create(SessionId('final-answer'), { provider: 'recording', model: 'recording' })
  if (replay !== 'none') {
    // The SDK owns this event's schema; the memory plugin consumes the replay boundary only.
    agent.session.append('debug/history-replay', {
      version: 1, replayId: 'fixture', fingerprint: 'fixture',
      receipt: {
        replayId: 'fixture', canPrompt: replay === 'granted', historyMode: 'continuum-active', sessionId: agent.session.id,
        replayedMessages: 1, replayedTurns: 1, admittedRecords: 1, deduplicatedRecords: 0,
        rejectedCandidates: 0, failedCandidates: 0, uncoveredSources: 0, sourcePersistence: 'durable',
        indexPersistence: replay === 'granted' ? 'durable' : 'pending',
      },
    })
  }
  agent.followup(createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'How long was my commute?' }] }))
  await agent.whenIdle()
  return { requests: adapter.requests, events: agent.session.snapshotEvents() }
}

it('gives a reasoning-only replay answer one tool-free step in the same turn', async () => {
  const { requests, events } = await answer([[
    { type: 'block-start', blockType: 'reasoning', index: 0 },
    { type: 'reasoning-delta', index: 0, text: 'fixture' },
    { type: 'block-end', index: 0, block: { type: 'reasoning', text: 'fixture' } },
    { type: 'finish', reason: { kind: 'stop' } },
  ], textResponse('45 minutes.')])
  expect(requests).toHaveLength(2)
  expect(requests[0]?.tools?.map(tool => tool.name)).toContain('history_search')
  expect(requests[1]?.tools ?? []).toHaveLength(0)
  expect(JSON.stringify(requests[1]?.messages)).toContain('How long was my commute?')
  expect(events.filter(event => event.type === 'turn/start')).toHaveLength(1)
  expect(events.findLast(event => event.type === 'assistant/message')?.data.message.content).toEqual([{ type: 'text', text: '45 minutes.' }])
})

it('does not loop on blank replies or mistake a cutoff or ordinary conversation for a replay stop', async () => {
  expect((await answer([textResponse(' '), textResponse(' ')])).requests).toHaveLength(2)
  expect((await answer([maxTokensResponse(' ')])).requests).toHaveLength(1)
  expect((await answer([textResponse(' ')], 'none')).requests).toHaveLength(1)
  expect((await answer([textResponse(' ')], 'denied')).requests).toHaveLength(1)
  expect((await answer([textResponse('45 minutes.')])).requests).toHaveLength(1)
})

it('can recover once even when the lookup limit already removed tools', async () => {
  const { requests } = await answer([
    toolCallResponse('lookup', 'history_search', { query: 'commute' }), textResponse(' '), textResponse('45 minutes.'),
  ])
  expect(requests).toHaveLength(3)
  expect(requests[2]?.tools ?? []).toHaveLength(0)
})
