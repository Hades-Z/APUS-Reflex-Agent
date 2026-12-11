import { afterEach, describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { ToolCallId, createAssistantMessage, createToolResultMessage, createUserMessage, type GenerateOptions } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId, type RequestHistory, type Session } from '@deepseek-ai/dsh-session'
import SessionProjectionRegistry from '@deepseek-ai/dsh-session-projection'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime, { defineContentToolFixture } from '@deepseek-ai/dsh-tools'
import TokenMeter from '@deepseek-ai/dsh-token-meter'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import GoalService from '@deepseek-ai/dsh-goal'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import Jev from '../../../experimental/apus-dsh-jev-plugin/src/index.ts'
import ContinuumMemory from '../src/service.ts'
import { MockAdapter, textResponse } from '../../../core/agent-loop/tests/mock-adapter.ts'

const contexts: Context[] = []
afterEach(async () => { await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose())) })

function user(text: string) {
  return createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
}

function appendTurn(session: Session, turn: number, input: string, output: string, recallText?: string): void {
  session.append('turn/start', { turn })
  session.append('user/message', user(input), { surfaceOp: 'append' })
  if (recallText !== undefined) {
    session.append('user/message', createUserMessage({
      content: [{ type: 'text', text: recallText }],
      source: { kind: 'continuum-memory', form: 'recall', version: 1, recordIds: [`memory-${turn}`] },
    }), { surfaceOp: 'append' })
  }
  session.append('step/start', { turn, step: 1 })
  session.append('assistant/message', {
    turn, step: 1, stream: [],
    message: createAssistantMessage({
      content: [{ type: 'text', text: output }],
      source: { provider: 'test', model: 'test' },
    }),
  }, { surfaceOp: 'append' })
  session.append('step/end', { turn, step: 1 })
  session.append('turn/end', { turn, reason: { kind: 'completed' } })
}

class CapacityAdapter extends MockAdapter {
  override async resolveModel(provider: string, model: string) {
    return {
      ...await super.resolveModel(provider, model),
      context: { contextWindow: 40 },
      defaultMaxTokens: 10,
    }
  }
}

describe('Continuum request history', () => {
  it('keeps current input and recall while omitting unrelated older messages', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(TokenMeter)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(Jev, { endpoint: 'http://127.0.0.1:1', model: 'jev-test' })
    await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', candidatePool: 'all', scopes: ['workspace'],
      historyRetainTokens: 1,
    })
    const history = ctx.get('requestHistory') as RequestHistory | undefined
    expect(history).toBeDefined()
    expect(ctx.get('continuumMemory')?.state()).toMatchObject({ enabled: true, mode: 'active' })
    const session = ctx.sessions.create(SessionId('bounded-history'))
    expect(history!.allowsSummaryCompaction(session)).toBe(false)
    appendTurn(session, 1, 'unrelated old question', 'unrelated old answer', 'stale recall')
    appendTurn(session, 2, 'current question', 'current answer', 'selected original')
    const native = session.deriveMessages()

    const projected = history!.project(session, native, { turn: 2, step: 1 })
    expect(history!.constructor.name).toBe('ContinuumRequestHistory')
    const record = session.snapshotEvents().findLast(event => event.type === 'continuum/history-projection')
    expect(record?.data).toMatchObject({ historyRetainTokens: 1 })
    const text = projected.flatMap(message => message.content).flatMap(
      block => block.type === 'text' ? [block.text] : [],
    ).join('\n')
    expect(text).toContain('current question')
    expect(text).toContain('selected original')
    expect(text).not.toContain('unrelated old question')
    expect(text).not.toContain('stale recall')

    expect(record?.data).toMatchObject({
      turn: 2, step: 1,
      retainedMessageIds: projected.map(message => String(message.id)),
    })
  })

  it('retains a complete parallel tool group or none of it at the history budget boundary', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(TokenMeter)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(Jev, { endpoint: 'http://127.0.0.1:1', model: 'jev-test' })
    const ids = [ToolCallId('left'), ToolCallId('right')]
    const call = createAssistantMessage({
      content: ids.map(id => ({ type: 'tool-call' as const, id, name: 'read', arguments: '{}' })),
      source: { provider: 'test', model: 'test' },
    })
    const results = ids.map(callId => createToolResultMessage({
      callId, content: [{ type: 'text', text: 'result' }], isError: false,
    }))
    const group = [call, ...results]
    const budget = group.reduce((sum, message) => sum + ctx.tokenMeter.estimateMessage(message), 0)
    const session = ctx.sessions.create(SessionId('tool-group-budget'))
    const query = user('current query')
    session.append('turn/start', { turn: 1 })
    session.append('user/message', query, { surfaceOp: 'append' })
    session.append('step/start', { turn: 1, step: 1 })
    session.append('assistant/message', {
      turn: 1, step: 1, stream: [], message: call,
    }, { surfaceOp: 'append' })
    for (const message of results) {
      session.append('tool/result', { turn: 1, step: 1, message }, { surfaceOp: 'append' })
    }
    session.append('step/end', { turn: 1, step: 1 })
    const native = session.deriveMessages()
    expect(native).toEqual([query, ...group])

    const plugin = await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', scopes: ['workspace'],
      historyRetainTokens: budget - 1,
    })
    const limitedHistory = ctx.get('requestHistory') as RequestHistory
    expect(limitedHistory.project(session, native, { turn: 1, step: 2 })).toEqual([query])
    expect(session.deriveMessages()).toEqual(native)
    expect(session.snapshotEvents().findLast(event => event.type === 'continuum/history-projection')?.data)
      .toMatchObject({ retainedMessageIds: [query.id], omittedCount: 3 })
    await plugin.dispose()
    await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', scopes: ['workspace'],
      historyRetainTokens: budget,
    })
    const history = ctx.get('requestHistory') as RequestHistory
    const position = { turn: 1, step: 2 }
    expect(history.project(session, native, position)).toEqual(native)

    const [left, right] = results
    const repeated = createToolResultMessage({
      callId: ids[0]!, content: [{ type: 'text', text: 'extra result' }], isError: false,
    })
    const recall = createUserMessage({
      content: [{ type: 'text', text: 'selected original' }],
      source: { kind: 'continuum-memory', form: 'recall', version: 1, recordIds: ['selected'] },
    })
    expect(history.project(session, [query, repeated, call, ...results], position)).toEqual(native)
    expect(history.project(session, [query, call, left!, recall, right!], position)).toEqual([query, recall])
    expect(history.project(session, [query, call, left!, repeated], position)).toEqual([query])
    expect(history.project(session, [query, call], position)).toEqual([query])
  })

  it('allows an exact capacity fit and rejects one token less', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(TokenMeter)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(Jev, { endpoint: 'http://127.0.0.1:1', model: 'jev-test' })
    await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', scopes: ['workspace'],
    })
    const request: GenerateOptions = {
      provider: 'mock', model: 'mock', messages: [user('current')], maxTokens: 10,
    }
    const inputTokens = ctx.tokenMeter.measureRequest(request)
    const history = ctx.get('requestHistory') as RequestHistory
    expect(() => { history.assertRequestFits(request, inputTokens + 10) }).not.toThrow()
    expect(() => { history.assertRequestFits(request, inputTokens + 9) }).toThrow(/before dispatch/)
  })

  it('keeps the native history when the dual-function switch is unavailable', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(TokenMeter)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', candidatePool: 'all', scopes: ['workspace'],
      historyRetainTokens: 1,
    })
    const history = ctx.get('requestHistory') as RequestHistory | undefined
    const session = ctx.sessions.create(SessionId('native-without-reflex'))
    expect(history!.allowsSummaryCompaction(session)).toBe(true)
    appendTurn(session, 1, 'old question', 'old answer', 'old recall')
    const native = session.deriveMessages()

    const projected = history!.project(session, native, { turn: 1, step: 1 })
    expect(projected).toEqual(native)
    expect(session.snapshotEvents().some(event => event.type === 'continuum/history-projection')).toBe(false)
  })

  it('keeps only the current Goal revision as a current requirement', async () => {
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SessionStore)
    await ctx.plugin(SessionProjectionRegistry)
    await ctx.plugin(TokenMeter)
    await ctx.plugin(SystemPrompt)
    await ctx.plugin(ToolRuntime)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(AgentLoop, { agents: [] })
    await ctx.plugin(GoalService)
    await ctx.plugin(Jev, { endpoint: 'http://127.0.0.1:1', model: 'jev-test' })
    await ctx.plugin(ContinuumMemory, {
      enabled: true, mode: 'active', admission: 'user-message', candidatePool: 'all', scopes: ['workspace'],
      historyRetainTokens: 1,
    })
    const agent = await ctx.agentLoop.create(SessionId('goal-history-view'), {
      provider: 'mock', model: 'mock',
    })
    const created = ctx.goals.create(agent, { objective: 'old requirement' })
    const updated = ctx.goals.edit(agent, { id: created.id, revision: created.revision }, {
      objective: 'current requirement',
    })
    const session = agent.session
    appendTurn(session, 1, 'old unrelated input', 'old unrelated answer')
    session.append('turn/start', { turn: 2 })
    for (const [revision, text] of [[created.revision, 'old requirement'], [updated.revision, 'current requirement']] as const) {
      session.append('user/message', createUserMessage({
        content: [{ type: 'text', text }],
        source: { kind: 'goal', goalId: created.id, revision, round: 1 },
      }), { surfaceOp: 'append' })
    }
    session.append('user/message', user('current query'), { surfaceOp: 'append' })

    const history = ctx.get('requestHistory') as RequestHistory | undefined
    const projected = history!.project(session, session.deriveMessages(), { turn: 2, step: 1 })
    const text = projected.flatMap(message => message.content).flatMap(
      block => block.type === 'text' ? [block.text] : [],
    ).join('\n')
    expect(text).toContain('current requirement')
    expect(text).toContain('current query')
    expect(text).not.toContain('old requirement')
    expect(text).not.toContain('old unrelated input')
  })
  it('rejects an oversized active request before dispatch while native delivery stays unchanged', async () => {
    async function run(
      enabled: boolean,
      query = 'x'.repeat(400),
      withLargeTool = false,
    ): Promise<{ calls: number; events: ReturnType<Session['snapshotEvents']> }> {
      const ctx = new Context()
      contexts.push(ctx)
      await ctx.plugin(LlmRuntime)
      await ctx.plugin(SessionStore)
      await ctx.plugin(SessionProjectionRegistry)
      await ctx.plugin(TokenMeter)
      await ctx.plugin(SystemPrompt)
      await ctx.plugin(ToolRuntime)
      await ctx.plugin(AgentRegistry)
      await ctx.plugin(AgentLoop, { agents: [] })
      await ctx.plugin(Jev, { endpoint: 'http://127.0.0.1:1', model: 'jev-test' })
      await ctx.plugin(ContinuumMemory, {
        enabled, mode: enabled ? 'active' : 'off', admission: 'user-message', scopes: ['workspace'],
      })
      if (withLargeTool) {
        ctx.tools.register(defineContentToolFixture({
          name: 'large-tool-schema', description: 'x'.repeat(400), parameters: {},
          async execute() { return [] },
        }))
      }
      const adapter = new CapacityAdapter([textResponse('done')])
      ctx.llm.registerAdapter(['mock'], adapter)
      const agent = await ctx.agentLoop.create(SessionId(`capacity-${enabled}`), { provider: 'mock', model: 'mock' })
      agent.followup(user(query))
      await agent.whenIdle()
      return { calls: adapter.requests.length, events: agent.session.snapshotEvents() }
    }

    const active = await run(true)
    expect(active.calls).toBe(0)
    expect(active.events.findLast(event => event.type === 'turn/end')?.data.reason).toMatchObject({
      kind: 'error', error: { code: 'CONTEXT_WINDOW_EXCEEDED' },
    })
    const native = await run(false)
    expect(native.calls).toBe(1)
    expect(native.events.findLast(event => event.type === 'turn/end')?.data.reason).toMatchObject({ kind: 'completed' })

    const withoutTools = await run(true, 'current')
    expect(withoutTools.calls).toBe(1)
    const withTools = await run(true, 'current', true)
    expect(withTools.calls).toBe(0)
    expect(withTools.events.findLast(event => event.type === 'turn/end')?.data.reason).toMatchObject({
      kind: 'error', error: { code: 'CONTEXT_WINDOW_EXCEEDED' },
    })
  })
})
