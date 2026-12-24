import type { WorkGroup } from './work-context.ts'
import type { WorkEvidence } from './persistence.ts'
import { observeAssistantSources } from './source-excerpt.ts'
import type { Context } from '@deepseek-ai/cordis'
import { CONTEXT_WINDOW_EXCEEDED_CODE, LlmError } from '@deepseek-ai/dsh-llm'
import type { AssistantMessage, GenerateOptions, Message, ToolCallId } from '@deepseek-ai/dsh-llm'
import { canonicalHeader, RequestHistory, type Session, type SessionEvent } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-session-projection'
import type {} from '@deepseek-ai/dsh-goal'
import type TokenMeter from '@deepseek-ai/dsh-token-meter'
import { estimateMessage, estimateToolsTokens } from '@deepseek-ai/dsh-token-meter/estimate'
import type { ContinuumMemorySwitchDecision } from './policy.ts'

/** Identify task snapshots across the merge-extensible message-source package boundary. */
function hasTaskSection(message: Message, protectFrame = false): boolean {
  const source: { readonly kind: string; readonly sections?: unknown } = message.source
  if (source.kind !== 'runtime-context' || !Array.isArray(source.sections)) return false
  return source.sections.some((section: unknown) => typeof section === 'object' && section !== null
    && 'name' in section && (section.name === 'continuum:task' || (protectFrame && section.name === 'system3:task-frame')))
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

/** A single step's precomputed group order and live source authorization. */
export interface WorkPlan {
  readonly turn: number
  readonly step: number
  readonly groups: readonly WorkGroup[]
  readonly current: () => boolean
  readonly evidence?: WorkEvidence
  readonly notice?: string
  readonly shadow?: boolean
}

/** A tie-breaker for competing groups, not evidence that two commands had the same effect.
 * Only previously authorized, complete groups can show that output lines were already available.
 */
function repeatedOutput(messages: readonly Message[], work: WorkPlan, prices: ReadonlyMap<string, number>): boolean {
  const latest = work.groups[0]
  if (!latest || latest.ids.length < 2) return false
  const byId = new Map<string, Message>(messages.map(message => [message.id, message]))
  const missing = new Set<string>()
  for (const id of latest.ids.slice(1)) {
    const result = byId.get(id)
    if (result?.role !== 'tool' || result.isError) return false
    for (const block of result.content) {
      if (block.type !== 'text' || /\bexit code:\s*[1-9]/iu.test(block.text)) return false
      for (const line of block.text.split('\n')) if (line.trim()) missing.add(line)
    }
  }
  if (!missing.size) return false
  for (const group of work.groups.slice(1)) {
    if (!prices.has(JSON.stringify(group.ids))) continue
    for (const id of group.ids.slice(1)) {
      const prior = byId.get(id)
      if (prior?.role !== 'tool' || prior.isError) continue
      for (const block of prior.content) {
        if (block.type !== 'text') continue
        for (const line of block.text.split('\n')) missing.delete(line)
        if (!missing.size) return true
      }
    }
  }
  return false
}

/** Select complete authorized messages, retaining their original order. */
export class ContinuumRequestHistory extends RequestHistory {
  private readonly work = new WeakMap<Session, WorkPlan>()

  /** Bind an immutable selection to one step. Neither comparison nor dispatch repeats its decisions.
   * @param session - Owner of the authorized message groups.
   * @param plan - Current references and a live permission check, or undefined to discard a previous selection.
   */
  bindWork(session: Session, plan?: WorkPlan): void {
    if (plan) this.work.set(session, plan)
    else this.work.delete(session)
  }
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
      readonly answerNotice?: ((session: Session, turn: number, step: number) => string | undefined) | undefined
      readonly historyRetainTokens?: number
      readonly evidenceRecall?: boolean | undefined
      readonly evidenceCoverageMode?: 'off' | 'shadow' | 'active' | undefined
      readonly conflict?: { readonly queryMode?: 'off' | 'shadow' | 'active'; readonly writeMode?: 'off' | 'shadow' | 'active' } | undefined
    },
  ) {
    super(ctx)
    this.meter = ctx.get('tokenMeter')
    ctx.on('session/event', (session, event) => {
      if (event.type === 'turn/end') {
        this.lookupGrants.delete(session)
        this.work.delete(session)
      }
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

  /** Capture the exact pre-dispatch view before requesting a semantic decision.
   * @param session - Source session.
   * @param plan - Candidate view, not a final dispatch.
   * @param evidence - Prepared request identity and source bindings.
   * @returns Its actual projection event, or undefined if invalidated.
   */
  prepareWorkBatch(session: Session, plan: WorkPlan, evidence: WorkEvidence): SessionEvent<'continuum/history-projection'> | undefined {
    if (!plan.current()) return undefined
    let prepared: SessionEvent<'continuum/history-projection'> | undefined
    this.bindWork(session, { ...plan, evidence })
    try {
      this.project(session, session.deriveMessages(), plan, (event) => { prepared = event })
      return prepared
    } finally { this.bindWork(session, plan) }
  }

  override project(
    session: Session,
    messages: readonly Message[],
    position: { readonly turn: number; readonly step: number },
    capture?: (event: SessionEvent<'continuum/history-projection'>) => void,
  ): Message[] {
    const state = this.memory.state()
    const plan = this.work.get(session)
    const live = state.enabled && state.mode === 'active' && plan?.turn === position.turn && plan.step === position.step
      && plan.current() ? plan : undefined
    const answerNotice = this.config.answerNotice?.(session, position.turn, position.step)
    messages = messages.filter(message => message.source.kind !== 'continuum-work'
      || live?.notice === message.id || answerNotice === message.id)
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
      if (message.role === 'system' || message.role === 'developer'
        || (message.source.kind === 'continuum-work' && message.id === answerNotice)) mandatory.add(String(message.id))
      const sourceKind: string = message.source.kind
      if (sourceKind === 'runtime-context') latestRuntimeContext = message
      if (message.source.kind === 'continuum-memory') latestRecall = String(message.id)
      if (currentGoal !== undefined && message.source.kind === 'goal'
        && message.source.goalId === currentGoal.id && message.source.revision === currentGoal.revision) {
        mandatory.add(String(message.id))
      }
    }
    if (latestRuntimeContext !== undefined && hasTaskSection(latestRuntimeContext, !!live && !live.shadow && !restricted)) {
      mandatory.add(String(latestRuntimeContext.id))
    }
    if (latestRecall !== undefined && (restricted === undefined || restricted.recall === latestRecall)) mandatory.add(latestRecall)

    const recent = new Set<string>()
    const lookups = new Set<string>()
    const lastInput = this.config.evidenceRecall
      ? messages.findLastIndex(message => message.role === 'user' && message.source.kind === 'user' && mandatory.has(String(message.id))) : -1
    const work = !restricted && !live?.shadow ? live : undefined
    const prices = new Map<string, number>()
    const nativeTail = new Set<string>()
    const failures = new Set<string>()
    // Track the original recent window separately. Host messages never enter the work classifier.
    let nativeRemaining = retainTokens
    let remaining = retainTokens
    const dependency = this.dependencies.get(session)
    const guarded = this.config.evidenceRecall || this.config.conflict?.queryMode === 'active' || this.config.conflict?.writeMode === 'active'
    if (guarded && latestRecall !== undefined && (dependency?.id !== latestRecall
      || dependency.turn !== position.turn || dependency.step !== position.step
      || dependency.isCurrent?.() === false)) mandatory.delete(latestRecall)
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
      if (work) {
        if (message.source.kind !== 'continuum-work') nativeRemaining -= cost
        if (message.role === 'user' && message.source.kind !== 'user' && message.source.kind !== 'continuum-work') {
          // Keep the host's existing delivery window, not every historical snapshot or reminder.
          const kind: string = message.source.kind
          if (nativeRemaining >= 0 && (kind !== 'runtime-context' || message === latestRuntimeContext)) {
            recent.add(String(message.id))
            remaining -= cost
          }
          continue
        }
        const first = group[0]
        if (first && nativeRemaining >= 0) {
          nativeTail.add(first.id)
          if (group.some(member => member.role === 'tool' && (member.isError || member.content.some(block =>
            block.type === 'text' && /\bexit (?:code|status):?\s*-?[1-9]/iu.test(block.text))))) failures.add(first.id)
        }
        prices.set(JSON.stringify(group.map(member => member.id)), cost)
        continue
      }
      if (cost > remaining) break
      for (const member of group) recent.add(String(member.id))
      remaining -= cost
    }
    if (work) {
      // The live group membership must still match the one whose meaning was assessed.
      const groups = new Map(work.groups.map(group => [group.ids[0], group]))
      const ranked = work.groups.toSorted((a, b) => a.priority - b.priority)
      const latest = work.groups[0]
      const receipt = ranked[0]
      // Compare only when the two intact groups compete. New observations and errors take precedence.
      if (latest && receipt && latest !== receipt && receipt.priority < 0 && latest.priority === 0
        && (prices.get(JSON.stringify(latest.ids)) ?? 0) + (prices.get(JSON.stringify(receipt.ids)) ?? 0) > remaining
        && !repeatedOutput(messages, work, prices)) {
        ranked.splice(ranked.indexOf(latest), 1)
        ranked.unshift(latest)
      }
      // Keep the existing error context ahead of optional lookups. A latest result still goes first.
      const protectedGroup = (item: WorkGroup) => item === latest || failures.has(item.ids[0] ?? '')
      const candidates = failures.size ? ranked.toSorted((a, b) => Number(protectedGroup(b)) - Number(protectedGroup(a))) : ranked
      let hasFeedback = false
      let hasRelated = false
      for (const group of candidates) {
        // Observation keys already exclude superseded copies. Distinct stable results can coexist.
        const nominated = (group.related && !hasRelated) || group.recurring
        if (hasFeedback && group.priority >= 2 && !nominated && !nativeTail.has(group.ids[0] ?? '')) continue
        const pending = [group]
        const add = new Set<string>()
        let cost = 0
        while (pending.length) {
          const item = pending.pop()
          if (!item) break
          const first = item.ids[0]
          if (!first || add.has(first) || recent.has(first)) continue
          cost += prices.get(JSON.stringify(item.ids)) ?? Infinity
          if (cost > remaining) break
          for (const id of item.ids) add.add(id)
          for (const id of item.requires ?? []) {
            if (mandatory.has(id)) continue
            const other = groups.get(id)
            if (other) pending.push(other)
            else cost = Infinity
          }
        }
        if (cost > remaining) continue
        for (const id of add) recent.add(id)
        if (group.ids.length > 1 && add.size) hasFeedback = true
        if (group.related && add.size) hasRelated = true
        remaining -= cost
      }
    }
    if (latestRecall !== undefined && dependency?.id === latestRecall) {
      const retained = new Set(messages.flatMap(message => message.role === 'user' && message.source.kind === 'user'
        && (mandatory.has(String(message.id)) || recent.has(String(message.id))) ? [String(message.id)] : []))
      if (!dependency.required.every(id => retained.has(id))) mandatory.delete(latestRecall)
    }
    if (work?.notice && work.groups.find(row => row.ids[0] === work.notice)?.requires?.some(id => !mandatory.has(id) && !recent.has(id))) {
      recent.delete(work.notice)
    }
    const view = messages.filter(message => mandatory.has(String(message.id)) || recent.has(String(message.id)))
    // The route's window is the one this dispatch just recorded; absent means the fit check cannot run.
    const capacityStatus = session.requestContext()?.contextWindow === undefined ? 'unknown' as const : undefined
    const recorded = session.append('continuum/history-projection', {
      version: 1,
      turn: position.turn,
      step: position.step,
      ...(!restricted && live?.evidence ? { work: live.evidence } : {}),
      retainedMessageIds: view.map(message => String(message.id)),
      retainedCount: view.length,
      omittedCount: messages.length - view.length,
      historyRetainTokens: retainTokens,
      ...(capacityStatus === undefined ? {} : { capacityStatus }),
    })
    if (recorded.data.work) capture?.(recorded)
    return view
  }
}
