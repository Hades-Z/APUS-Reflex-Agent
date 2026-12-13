/** Standard role/content history replay for the native Session surface. */
import { createHash } from 'node:crypto'
import { createAssistantMessage, createSystemMessage, createUserMessage, freezeMessage, MessageId } from '@deepseek-ai/dsh-llm'
import type { SessionHistoryContentBlock } from '@deepseek-ai/dsh-sdk-protocol'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import type { SessionEvent, SessionSeq } from '@deepseek-ai/dsh-session'

/** The Benchmark-neutral message shape accepted by the history boundary. */
export interface StandardHistoryMessage {
  readonly role: 'user' | 'assistant'
  readonly content: string | readonly SessionHistoryContentBlock[]
}

type SourceEntry =
  | { type: 'turn/start' | 'step/start' | 'system/message' | 'step/end' | 'turn/end'; turn: number; index: number }
  | { type: 'user/message' | 'assistant/message'; turn: number; index: number; content: SessionHistoryContentBlock[] }

function validateSourceMessage(message: StandardHistoryMessage): void {
  // oxlint-disable-next-line typescript/no-unnecessary-condition -- JSON-RPC history is a runtime wire input.
  if (message.role !== 'user' && message.role !== 'assistant') throw new TypeError('history role must be user or assistant')
  if (typeof message.content !== 'string' && !Array.isArray(message.content)) {
    throw new TypeError('history content must be a string or durable content blocks')
  }
}

function* sourceEntries(messages: readonly StandardHistoryMessage[]): Generator<SourceEntry> {
  let turn = 0
  let open = false
  for (const [index, message] of messages.entries()) {
    validateSourceMessage(message)
    if (open && message.role === 'user') {
      yield { type: 'step/end', turn, index }
      yield { type: 'turn/end', turn, index }
      open = false
    }
    if (!open) {
      turn += 1
      open = true
      yield { type: 'turn/start', turn, index }
      yield { type: 'step/start', turn, index }
      if (turn === 1) yield { type: 'system/message', turn, index }
    }
    const content = typeof message.content === 'string'
      ? [{ type: 'text' as const, text: message.content }]
      : Array.from(message.content)
    yield { type: `${message.role}/message`, turn, index, content }
  }
  if (open) {
    yield { type: 'step/end', turn, index: messages.length }
    yield { type: 'turn/end', turn, index: messages.length }
  }
}

function historyMessageId(replayId: string, entry: SourceEntry) {
  return MessageId(createHash('sha256').update(JSON.stringify([replayId, entry.type, entry.index])).digest('hex'))
}

function appendSource(session: Session, entry: SourceEntry, replayId?: string): SessionEvent {
  const { turn } = entry
  const marker = { surfaceOp: 'append' as const }
  const id = replayId === undefined ? undefined : historyMessageId(replayId, entry)
  switch (entry.type) {
    case 'turn/start': return session.append('turn/start', { turn })
    case 'step/start': return session.append('step/start', { turn, step: 1 })
    case 'system/message': {
      const message = createSystemMessage('')
      return session.append(entry.type, { turn, step: 1, message: id === undefined ? message : freezeMessage({ ...message, id }) }, marker)
    }
    case 'user/message': {
      const message = createUserMessage({ content: entry.content, source: { kind: 'user' } })
      return session.append(entry.type, id === undefined ? message : freezeMessage({ ...message, id }), marker)
    }
    case 'assistant/message': {
      const message = createAssistantMessage({ content: entry.content, source: { provider: 'imported-history', model: 'unknown' } })
      return session.append(entry.type, {
        turn, step: 1, stream: [], message: id === undefined ? message : freezeMessage({ ...message, id }),
      }, marker)
    }
    case 'step/end': return session.append(entry.type, { turn, step: 1 })
    case 'turn/end': return session.append(entry.type, { turn, reason: { kind: 'completed' } })
  }
}

/**
 * Identify a native source event that the replay writer can produce.
 * @param event - a persisted or just published Session event.
 * @returns whether the event can carry replay-owned source history.
 */
export function isReplaySource(event: SessionEvent): boolean {
  return event.type === 'turn/start' || event.type === 'step/start' || event.type === 'system/message'
    || (event.type === 'user/message' && event.data.source.kind === 'user')
    || event.type === 'assistant/message' || event.type === 'step/end' || event.type === 'turn/end'
}

function matchesSource(event: SessionEvent, entry: SourceEntry, replayId: string): boolean {
  if (event.type !== entry.type) return false
  if (event.type === 'user/message') {
    return entry.type === 'user/message' && event.data.id === historyMessageId(replayId, entry)
      && event.data.source.kind === 'user' && JSON.stringify(event.data.content) === JSON.stringify(entry.content)
  }
  if (event.type === 'assistant/message') {
    return entry.type === 'assistant/message' && event.data.turn === entry.turn && event.data.step === 1
      && event.data.message.id === historyMessageId(replayId, entry)
      && JSON.stringify(event.data.message.content) === JSON.stringify(entry.content)
  }
  if (event.type === 'system/message') {
    return event.data.turn === entry.turn && event.data.step === 1 && event.data.message.id === historyMessageId(replayId, entry)
  }
  if (event.type === 'step/start' || event.type === 'step/end') return event.data.turn === entry.turn && event.data.step === 1
  if (event.type === 'turn/end') return event.data.turn === entry.turn && event.data.reason.kind === 'completed'
  return event.data.turn === entry.turn
}

/** Append a replay's missing historical source events without delivering messages to an Agent or model. */
export class HistoryReplayWriter {
  constructor(private readonly replayId: string, private readonly messages: readonly StandardHistoryMessage[]) {}

  /**
   * Check that the stored source events are an exact prefix of the accepted input.
   * @param events - durable events after the matching intent.
   * @returns the count of persisted source events.
   */
  verifyPrefix(events: readonly SessionEvent[]): number {
    const entries = sourceEntries(this.messages)
    let count = 0
    for (const event of events) {
      if (!isReplaySource(event)) continue
      const entry = entries.next()
      if (entry.done || !matchesSource(event, entry.value, this.replayId)) {
        throw new Error(`replayId "${this.replayId}" conflicts with stored history at seq ${String(event.seq)}`)
      }
      count += 1
    }
    return count
  }

  /**
   * Append only the unseen suffix, settling every newly completed turn before recording progress.
   * @param session - the held native Session writer.
   * @param events - durable events after the matching intent.
   * @param checkpoint - persists source and settled facts, then writes and flushes progress.
   * @param settleTurn - optional pressure check for a turn without progress. Receives the persisted turn-end seq for a closed turn;
   * `false` stops replay before recording success.
   * @param captureSource - optional synchronous wrapper for an original source append.
   */
  async write(
    session: Session,
    events: readonly SessionEvent[],
    checkpoint: (nextMessageIndex: number, throughSeq: SessionSeq, turn: number) => Promise<void>,
    settleTurn?: (turn: number, nextMessageIndex: number, stepEndSeq: SessionSeq, closedThroughSeq?: SessionSeq) => Promise<boolean>,
    captureSource?: (append: () => SessionEvent) => SessionEvent,
  ): Promise<void> {
    let alreadyStored = this.verifyPrefix(events)
    const storedTurnEnds = events.filter(event => event.type === 'turn/end')
    const storedStepEnds = events.filter(event => event.type === 'step/end')
    const progress = new Map<SessionSeq, { closedTurn: number; nextMessageIndex: number }>()
    for (const event of events) {
      if (event.type === 'debug/history-replay-progress' && event.data.replayId === this.replayId
        && event.data.pressureOutcome !== 'failed') progress.set(event.data.throughSeq, event.data)
    }
    let closedTurns = 0
    let stepEndSeq: SessionSeq | undefined
    for (const entry of sourceEntries(this.messages)) {
      const stored = alreadyStored > 0
      if (stored) alreadyStored -= 1
      if (entry.type === 'turn/end') {
        const closedThroughSeq = stored ? storedTurnEnds[closedTurns]?.seq : undefined
        const settled = closedThroughSeq === undefined ? undefined : progress.get(closedThroughSeq)
        if (settled?.closedTurn === entry.turn && settled.nextMessageIndex === entry.index) {
          closedTurns += 1
          continue
        }
        if (settleTurn !== undefined) {
          if (stepEndSeq === undefined) throw new Error('replay turn/end has no matching step/end')
          if (!await settleTurn(entry.turn, entry.index, stepEndSeq, closedThroughSeq)) return
        }
      }
      const append = () => appendSource(session, entry, this.replayId)
      const appended = stored ? undefined : captureSource === undefined ? append() : captureSource(append)
      if (entry.type === 'step/end') stepEndSeq = appended?.seq ?? storedStepEnds[closedTurns]?.seq
      if (entry.type !== 'turn/end') continue
      const throughSeq = appended?.seq ?? storedTurnEnds[closedTurns]?.seq
      closedTurns += 1
      if (throughSeq === undefined) throw new Error('replay turn/end has no source event')
      await checkpoint(entry.index, throughSeq, entry.turn)
    }
  }
}

/**
 * Build native per-turn history for the creation-only compatibility RPC.
 * @param messages - ordered historical user and assistant messages.
 * @returns constructor-seed events, without invoking adapters or tools.
 */
export function buildHistorySeed(messages: readonly StandardHistoryMessage[]): readonly SessionEvent[] {
  const draft = Session.create(SessionId('history-import-draft'))
  for (const entry of sourceEntries(messages)) appendSource(draft, entry)
  // oxlint-disable-next-line typescript/no-deprecated -- The constructor seed is the existing Session.create input.
  return draft.snapshotEvents()
}
