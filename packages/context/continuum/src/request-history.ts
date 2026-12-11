import type { Context } from '@deepseek-ai/cordis'
import { CONTEXT_WINDOW_EXCEEDED_CODE, LlmError } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import { RequestHistory, type Session } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-session-projection'
import type {} from '@deepseek-ai/dsh-goal'
import type { TokenMeter } from '@deepseek-ai/dsh-token-meter'
import type { ContinuumMemorySwitchDecision } from './policy.ts'

/** Identify task snapshots across the merge-extensible message-source package boundary. */
function hasTaskSection(message: Message): boolean {
  const source: { readonly kind: string; readonly sections?: unknown } = message.source
  if (source.kind !== 'runtime-context' || !Array.isArray(source.sections)) return false
  return source.sections.some((section: unknown) => typeof section === 'object' && section !== null
    && 'name' in section && section.name === 'continuum:task')
}

/** Continuum's bounded per-request history without changing the Session log. */
export class ContinuumRequestHistory extends RequestHistory {
  constructor(
    ctx: Context,
    private readonly memory: { state(): ContinuumMemorySwitchDecision },
    private readonly config: { readonly historyRetainTokens?: number },
  ) {
    super(ctx)
  }

  override allowsSummaryCompaction(_session: Session): boolean {
    const state = this.memory.state()
    return !state.enabled || state.mode !== 'active'
  }

  override assertRequestFits(request: GenerateOptions, contextWindow: number | undefined): void {
    const state = this.memory.state()
    if (!state.enabled || state.mode !== 'active' || contextWindow === undefined) return
    const meter = this.ctx.get('tokenMeter')
    if (meter === undefined) throw new Error('Continuum active request capacity requires ctx.tokenMeter')
    const inputTokens = meter.measureRequest(request)
    const outputTokens = request.maxTokens ?? 0
    const totalTokens = inputTokens + outputTokens
    if (totalTokens <= contextWindow) return
    throw new LlmError(
      `Continuum active request needs ${totalTokens} tokens (${inputTokens} input + ${outputTokens} output), `
      + `exceeding the ${contextWindow}-token context window before dispatch`,
      CONTEXT_WINDOW_EXCEEDED_CODE,
    )
  }

  override project(
    session: Session,
    messages: readonly Message[],
    position: { readonly turn: number; readonly step: number },
  ): Message[] {
    const state = this.memory.state()
    if (!state.enabled || state.mode !== 'active') return [...messages]
    const retainTokens = this.config.historyRetainTokens
    if (retainTokens === undefined || !Number.isSafeInteger(retainTokens) || retainTokens < 1) {
      throw new Error('Continuum active request history requires a positive historyRetainTokens budget')
    }
    // Existing Session event-read migration is deferred; this view only reads committed source events.
    // oxlint-disable-next-line typescript/no-deprecated
    const events = session.snapshotEvents()
    let currentTurnStart = -1
    const mandatory = new Set<string>()
    for (const event of events) {
      if (event.type === 'turn/start') {
        currentTurnStart = Number(event.seq)
        mandatory.clear()
        continue
      }
      if (Number(event.seq) <= currentTurnStart || event.type !== 'user/message') continue
      if (event.data.source.kind === 'user') mandatory.add(String(event.data.id))
    }
    const currentGoal = this.ctx.get('sessionProjections')?.stateOf(session, 'goal')?.current?.goal
    let latestRecall: string | undefined
    let latestRuntimeContext: Message | undefined
    for (const message of messages) {
      if (message.role === 'system' || message.role === 'developer') mandatory.add(String(message.id))
      const sourceKind: string = message.source.kind
      if (sourceKind === 'runtime-context') latestRuntimeContext = message
      if (message.source.kind === 'continuum-memory') latestRecall = String(message.id)
      if (currentGoal !== undefined && message.source.kind === 'goal'
        && message.source.goalId === currentGoal.id && message.source.revision === currentGoal.revision) {
        mandatory.add(String(message.id))
      }
    }
    if (latestRuntimeContext !== undefined && hasTaskSection(latestRuntimeContext)) {
      mandatory.add(String(latestRuntimeContext.id))
    }
    if (latestRecall !== undefined) mandatory.add(latestRecall)

    const meter: TokenMeter | undefined = this.ctx.get('tokenMeter')
    if (meter === undefined) throw new Error('Continuum active request history requires ctx.tokenMeter')
    const recent = new Set<string>()
    let remaining = retainTokens
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index]
      if (message === undefined) continue
      const id = String(message.id)
      if (mandatory.has(id)) continue
      // A stale goal, older recall, or superseded task snapshot never returns through the recent tail.
      if (message.source.kind === 'goal' || message.source.kind === 'continuum-memory' || hasTaskSection(message)) continue
      const cost = meter.estimateMessage(message)
      if (cost > remaining) break
      recent.add(id)
      remaining -= cost
    }
    const view = messages.filter(message => mandatory.has(String(message.id)) || recent.has(String(message.id)))
    session.append('continuum/history-projection', {
      version: 1,
      turn: position.turn,
      step: position.step,
      retainedMessageIds: view.map(message => String(message.id)),
      retainedCount: view.length,
      omittedCount: messages.length - view.length,
      historyRetainTokens: retainTokens,
    })
    return view
  }
}
