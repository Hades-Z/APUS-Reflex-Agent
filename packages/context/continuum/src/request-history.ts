import { observeAssistantSources } from './source-excerpt.ts'
import type { Context } from '@deepseek-ai/cordis'
import { CONTEXT_WINDOW_EXCEEDED_CODE, LlmError } from '@deepseek-ai/dsh-llm'
import type { AssistantMessage, GenerateOptions, Message, ToolCallId } from '@deepseek-ai/dsh-llm'
import { canonicalHeader, RequestHistory, type Session } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-session-projection'
import type {} from '@deepseek-ai/dsh-goal'
import type TokenMeter from '@deepseek-ai/dsh-token-meter'
import { estimateMessage, estimateToolsTokens } from '@deepseek-ai/dsh-token-meter/estimate'
import type { ContinuumMemorySwitchDecision } from './policy.ts'

/** Identify task snapshots across the merge-extensible message-source package boundary. */
function hasTaskSection(message: Message): boolean {
  const source: { readonly kind: string; readonly sections?: unknown } = message.source
  if (source.kind !== 'runtime-context' || !Array.isArray(source.sections)) return false
  return source.sections.some((section: unknown) => typeof section === 'object' && section !== null
    && 'name' in section && section.name === 'continuum:task')
}

function toolCallIds(message: AssistantMessage): ToolCallId[] {
  return message.content.flatMap(block => block.type === 'tool-call' ? [block.id] : [])
}

/** Check one assistant message and the contiguous results that follow it. */
function isCompleteToolGroup(group: readonly Message[]): boolean {
  const [assistant, ...results] = group
  if (assistant?.role !== 'assistant') return false
  const calls = toolCallIds(assistant)
  const unanswered = new Set(calls)
  return calls.length === results.length && unanswered.size === calls.length
    && results.every(result => result.role === 'tool' && unanswered.delete(result.toolCallId))
}

/** Only identical, successful, read-only history calls can replace one another as an entire pair. */
function historyPairKey(group: readonly Message[]): string | undefined {
  const [assistant, result] = group
  if (group.length !== 2 || assistant?.role !== 'assistant' || assistant.content.length !== 1
    || result?.role !== 'tool' || result.isError || !result.content.every(block => block.type === 'text')) return undefined
  const call = assistant.content[0]
  if (call?.type !== 'tool-call' || (call.name !== 'history_read' && call.name !== 'history_search' && call.name !== 'memory_search')) return undefined
  return JSON.stringify([call.name, call.arguments, result.content])
}

/** Price an assembled request when the optional meter service is absent. */
function estimateRequestWithoutMeter(request: GenerateOptions): number {
  const header = canonicalHeader({
    config: { provider: request.provider, model: request.model },
    ...request.tools !== undefined ? { tools: request.tools } : {},
  })
  return estimateToolsTokens(header)
    + request.messages.reduce((total, message) => total + estimateMessage(message), 0)
}

/** Continuum's bounded per-request history without changing the Session log. */
export class ContinuumRequestHistory extends RequestHistory {
  private readonly meter: TokenMeter | undefined
  private readonly lookupGrants = new WeakMap<Session, Map<ToolCallId, () => boolean>>()
  private readonly limits = new WeakMap<Session, { turn: number; step: number; allowed: ReadonlySet<number>; recall?: string }>()
  private readonly dependencies = new WeakMap<Session, {
    id: string
    required: readonly string[]
    turn?: number
    step?: number
    isCurrent?: () => boolean
  }>()

  /** Recheck the actual lookup grant before projecting the tool result and its matching call.
   * @param session - Owning session.
   * @param callId - Original memory search invocation.
   * @param current - Live read and version check; a restored session has no implicit grant.
   */
  guardLookup(session: Session, callId: ToolCallId, current: () => boolean): void {
    const checks = this.lookupGrants.get(session) ?? new Map<ToolCallId, () => boolean>()
    checks.set(callId, current)
    this.lookupGrants.set(session, checks)
  }

  /** Restrict this step to the pre-authorized historical source positions.
   * @param session - actual native Session.
   * @param turn - request turn.
   * @param step - request step within the turn.
   * @param allowed - event positions from the authorized prefix before ranking.
   * @param recall - only the new, bounded recall can enter the restricted view.
   */
  restrictHistory(session: Session, turn: number, step: number, allowed: ReadonlySet<number>, recall?: string): void {
    this.limits.set(session, { turn, step, allowed, ...(recall === undefined ? {} : { recall }) })
  }

  /** Forget a previous attempt's authority before another pre-step can return an empty or failed result.
   * @param session - native Session of the new attempt.
   */
  clearRecall(session: Session): void {
    this.dependencies.delete(session)
  }

  /** Require retained, human-authored sources for this recall only.
   * @param session - native session owning the recall and its evidence.
   * @param messageId - exact ID of the new recall message.
   * @param requiredIds - original statements which must survive projection together.
   * @param position - owning step and optional read authority checked again at projection.
   */
  guardRecall(session: Session, messageId: string, requiredIds: readonly string[],
    position?: { turn: number; step: number; isCurrent?: () => boolean }): void {
    this.dependencies.set(session, { id: messageId, required: [...new Set(requiredIds)], ...position })
  }

  constructor(
    ctx: Context,
    private readonly memory: { state(): ContinuumMemorySwitchDecision },
    private readonly config: {
      readonly historyRetainTokens?: number
      readonly evidenceRecall?: boolean | undefined
      readonly evidenceCoverageMode?: 'off' | 'shadow' | 'active' | undefined
      readonly conflict?: { readonly queryMode?: 'off' | 'shadow' | 'active'; readonly writeMode?: 'off' | 'shadow' | 'active' } | undefined
    },
  ) {
    super(ctx)
    this.meter = ctx.get('tokenMeter')
    ctx.on('session/event', (session, event) => {
      if (event.type === 'turn/end') this.lookupGrants.delete(session)
    })
  }

  /**
   * Tell the recall filter whether a new recall would displace the previous one.
   * @returns True when active memory limits the request to the latest recall.
   */
  replacesPriorRecall(): boolean {
    const state = this.memory.state()
    return state.enabled && state.mode === 'active'
  }

  override allowsSummaryCompaction(_session: Session): boolean {
    return !this.replacesPriorRecall()
  }

  /**
   * Block one active request that a known window cannot hold. The projection event already recorded `capacityStatus:
   * 'unknown'` when the route supplied no window; a known window is checked here before dispatch.
   * @param request - exact messages, tools, route and output reservation being dispatched.
   * @param contextWindow - adapter-owned combined input/output capacity, when known.
   */
  override assertRequestFits(request: GenerateOptions, contextWindow: number | undefined): void {
    const state = this.memory.state()
    if (!state.enabled || state.mode !== 'active' || contextWindow === undefined) return
    const inputTokens = this.meter?.measureRequest(request) ?? estimateRequestWithoutMeter(request)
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
    const checks = this.lookupGrants.get(session)
    const revoked = new Set<ToolCallId>()
    const failed = new Set(messages.flatMap(row => row.role === 'tool' && row.isError ? [row.toolCallId] : []))
    for (const message of messages) {
      if (message.role !== 'assistant') continue
      if (message.content.some(block => block.type === 'tool-call' && block.name === 'memory_search' && !failed.has(block.id)
        && (!state.enabled || state.mode !== 'active' || !checks?.get(block.id)?.()))) {
        for (const id of toolCallIds(message)) revoked.add(id)
      }
    }
    if (revoked.size) messages = messages.filter(message => message.role === 'tool' ? !revoked.has(message.toolCallId)
      : message.role !== 'assistant' || !toolCallIds(message).some(id => revoked.has(id)))
    if (!state.enabled || state.mode !== 'active') {
      return this.config.evidenceRecall ? messages.filter(message => message.source.kind !== 'continuum-memory') : [...messages]
    }
    const retainTokens = this.config.historyRetainTokens
    if (retainTokens === undefined || !Number.isSafeInteger(retainTokens) || retainTokens < 1) {
      throw new Error('Continuum active request history requires a positive historyRetainTokens budget')
    }
    // Existing Session event-read migration is deferred; this view only reads committed source events.
    // oxlint-disable-next-line typescript/no-deprecated
    const events = session.snapshotEvents()
    if (this.config.evidenceCoverageMode === 'active') observeAssistantSources(session, events)
    const limit = this.limits.get(session)
    const restricted = limit?.turn === position.turn && limit.step === position.step ? limit : undefined
    const permitted = new Set<string>()
    let currentTurnStart = -1
    const mandatory = new Set<string>()
    for (const event of events) {
      if (restricted?.allowed.has(Number(event.seq))) {
        if (event.type === 'user/message' && event.data.source.kind === 'user') permitted.add(String(event.data.id))
        if (event.type === 'assistant/message') permitted.add(String(event.data.message.id))
      }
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
    if (latestRecall !== undefined && (restricted === undefined || restricted.recall === latestRecall)) mandatory.add(latestRecall)

    const recent = new Set<string>()
    const lookups = new Set<string>()
    const lastInput = this.config.evidenceRecall
      ? messages.findLastIndex(message => message.role === 'user' && message.source.kind === 'user' && mandatory.has(String(message.id))) : -1
    let remaining = retainTokens
    for (let end = messages.length; end > 0;) {
      let start = end - 1
      const message = messages[start]
      if (message === undefined) {
        end = start
        continue
      }
      if (message.role === 'tool') {
        while (start > 0 && messages[start - 1]?.role === 'tool') start -= 1
        const previous = messages[start - 1]
        if (previous?.role === 'assistant' && toolCallIds(previous).length > 0) start -= 1
      }
      const group = messages.slice(start, end)
      end = start
      if (restricted && !group.every(member => permitted.has(String(member.id)))) continue
      if (message.role === 'tool') {
        // Dropping a broken group preserves the order and IDs of every surviving message.
        if (!isCompleteToolGroup(group)) continue
        if (lastInput !== -1 && start > lastInput) {
          const key = historyPairKey(group)
          if (key !== undefined) {
            if (lookups.has(key)) continue
            lookups.add(key)
          }
        }
      } else {
        if (message.role === 'assistant' && toolCallIds(message).length > 0) continue
        if (mandatory.has(String(message.id))) continue
        // A stale goal, older recall, or superseded task snapshot never returns through the recent tail.
        if (message.source.kind === 'goal' || message.source.kind === 'continuum-memory' || hasTaskSection(message)) continue
      }
      const cost = group.reduce((total, member) => total + (this.meter?.estimateMessage(member) ?? estimateMessage(member)), 0)
      if (cost > remaining) break
      for (const member of group) recent.add(String(member.id))
      remaining -= cost
    }
    const dependency = this.dependencies.get(session)
    const guarded = this.config.evidenceRecall || this.config.conflict?.queryMode === 'active' || this.config.conflict?.writeMode === 'active'
    if (guarded && latestRecall !== undefined && (dependency?.id !== latestRecall
      || dependency.turn !== position.turn || dependency.step !== position.step
      || dependency.isCurrent?.() === false)) mandatory.delete(latestRecall)
    if (latestRecall !== undefined && dependency?.id === latestRecall) {
      const retained = new Set(messages.flatMap(message => message.role === 'user' && message.source.kind === 'user'
        && (mandatory.has(String(message.id)) || recent.has(String(message.id))) ? [String(message.id)] : []))
      if (!dependency.required.every(id => retained.has(id))) mandatory.delete(latestRecall)
    }
    const view = messages.filter(message => mandatory.has(String(message.id)) || recent.has(String(message.id)))
    // The route's window is the one this dispatch just recorded; absent means the fit check cannot run.
    const capacityStatus = session.requestContext()?.contextWindow === undefined ? 'unknown' as const : undefined
    session.append('continuum/history-projection', {
      version: 1,
      turn: position.turn,
      step: position.step,
      retainedMessageIds: view.map(message => String(message.id)),
      retainedCount: view.length,
      omittedCount: messages.length - view.length,
      historyRetainTokens: retainTokens,
      ...(capacityStatus === undefined ? {} : { capacityStatus }),
    })
    return view
  }
}
