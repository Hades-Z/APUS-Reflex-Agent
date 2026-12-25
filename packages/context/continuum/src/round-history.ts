import type { SessionEvent, SessionId } from '@deepseek-ai/dsh-session'

/**
 * Detect an explicit instruction to answer without prior history.
 * @param text - Current user input, not a retrieved passage.
 * @returns Whether the request forbids historical lookup and optional historical evidence.
 */
export function historyDisabled(text: string): boolean {
  return /(?:不要|禁止|不允许|请勿|不得)(?:使用|参考|查询|读取|检索|调用)(?:任何|我的|之前的)?(?:历史|记忆|以往对话)|仅(?:依据|根据|使用)本轮/iu.test(text)
    || /\b(?:do not|don't|never) (?:use|consult|read|search|access) (?:my |any |the )?(?:history|memory|past conversations)\b/iu.test(text)
}

interface DispatchFact {
  readonly type: string
  readonly seq: number
  readonly data: unknown
}

function fact(event: DispatchFact | undefined, type: string, sessionId: SessionId): Record<string, unknown> | undefined {
  const data = event?.data
  return event?.type === type && data !== null && typeof data === 'object' && 'sessionId' in data && data.sessionId === sessionId
    ? { ...data } : undefined
}

function offset(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

/** Identify completed inference rounds without renewing inherited input or re-recording dispatches. */
export class RecentRounds {
  private cursor = 0
  private readonly unconfirmed = new Set<number>()
  private readonly seen = new Set<string>()
  private readonly rounds: string[][] = []

  /**
   * Check whether a message already belongs to a completed round, including a round older than the window.
   * @param id - Native message identity.
   * @returns Whether ordinary tail selection must defer to round selection.
   */
  owns(id: string): boolean { return this.seen.has(id) }

  /**
   * Test membership independently of this step's delivery decision.
   * @param id - A local source message identity.
   * @returns Whether a recent round, selected or not, owns this original.
   */
  includes(id: string): boolean { return this.rounds.some(round => round.includes(id)) }

  /**
   * Fold newly available dispatch settlements and their exact request projections.
   * @param sessionId - Owner of the dispatch records; an inherited fork prefix is not a local dispatch.
   * @param events - Complete committed native prefix, indexed by event sequence.
   * @param inherited - Event count inherited from a different session, not local dispatches.
   * @returns The input introduced by each observed round and its output, oldest first.
   * @throws When a completed projected reply cannot be verified against the actual dispatch.
   */
  read(sessionId: SessionId, events: readonly SessionEvent[], inherited = 0): readonly (readonly string[])[] {
    for (let i = Math.max(inherited, this.cursor); i < events.length; i++) {
      const entry = events[i]
      if (entry?.type === 'assistant/message' && entry.data.prefixEnd !== undefined && !entry.data.interrupted
        && entry.data.message.content.length && events[entry.data.prefixEnd]?.type === 'continuum/history-projection') {
        this.unconfirmed.add(i)
      }
      const settlement = fact(entry, 'llm/dispatch-settled', sessionId)
      if (!settlement || !offset(settlement.dispatchSeq) || !offset(settlement.settlementSeq)
        || settlement.dispatchSeq >= settlement.settlementSeq || settlement.settlementSeq >= i) continue
      const dispatch = fact(events[settlement.dispatchSeq], 'llm/dispatch', sessionId)
      const answer = events[settlement.settlementSeq]
      if (!dispatch || !offset(dispatch.prefixEnd) || dispatch.prefixEnd >= settlement.dispatchSeq
        || answer?.type !== 'assistant/message' || answer.data.interrupted || !answer.data.message.content.length
        || answer.data.prefixEnd !== dispatch.prefixEnd
        || dispatch.turn !== answer.data.turn || dispatch.step !== answer.data.step) continue
      for (let n = dispatch.prefixEnd; n >= 0; n--) {
        const event = events[n]
        if (event?.type === 'step/start') break
        if (event?.type !== 'continuum/history-projection' || event.data.turn !== dispatch.turn || event.data.step !== dispatch.step) continue
        const ids = event.data.retainedMessageIds
        if (event.data.work?.phase === 'prepared' || event.data.retainedCount !== ids.length
          || new Set(ids).size !== ids.length || this.seen.has(answer.data.message.id)) break
        this.unconfirmed.delete(settlement.settlementSeq)
        const introduced = ids.filter(id => !this.seen.has(id))
        introduced.push(answer.data.message.id)
        for (const id of introduced) this.seen.add(id)
        this.rounds.push(introduced)
        if (this.rounds.length > 50) this.rounds.shift()
        break
      }
    }
    this.cursor = events.length
    if (this.unconfirmed.size) throw new Error('Cannot confirm the dispatch of a prior projected reply; check the session recorder')
    return this.rounds
  }
}
