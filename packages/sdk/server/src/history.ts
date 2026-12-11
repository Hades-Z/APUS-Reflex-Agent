/** Standard role/content history replay for the native Session surface. */
import { createAssistantMessage, createSystemMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import type { SessionHistoryContentBlock } from '@deepseek-ai/dsh-sdk-protocol'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import type { SessionEvent } from '@deepseek-ai/dsh-session'

/** The Benchmark-neutral message shape accepted by the history boundary. */
export interface StandardHistoryMessage {
  readonly role: 'user' | 'assistant'
  readonly content: string | readonly SessionHistoryContentBlock[]
}

function validate(messages: readonly StandardHistoryMessage[]): void {
  for (const message of messages) {
    // oxlint-disable-next-line typescript/no-unnecessary-condition -- JSON-RPC history is a runtime wire input.
    if (message.role !== 'user' && message.role !== 'assistant') throw new TypeError('history role must be user or assistant')
    if (typeof message.content !== 'string' && !Array.isArray(message.content)) {
      throw new TypeError('history content must be a string or durable content blocks')
    }
  }
}

/** Build native per-turn history without producing new model responses. */
export function buildHistorySeed(messages: readonly StandardHistoryMessage[]): readonly SessionEvent[] {
  validate(messages)
  const draft = Session.create(SessionId('history-import-draft'))
  let turn = 0
  let open = false
  const closeTurn = (): void => {
    if (!open) return
    draft.append('step/end', { turn, step: 1 })
    draft.append('turn/end', { turn, reason: { kind: 'completed' } })
    open = false
  }
  for (const message of messages) {
    // A user message opens the next recorded turn. Consecutive user messages
    // therefore represent a turn whose recorded assistant response is absent.
    if (message.role === 'user') closeTurn()
    if (!open) {
      turn += 1
      open = true
      draft.append('turn/start', { turn })
      draft.append('step/start', { turn, step: 1 })
      if (turn === 1) {
        // The real system prompt replaces this protected placeholder when the
        // current query opens its own turn after the replayed history.
        draft.append('system/message', { turn, step: 1, message: createSystemMessage('') }, { surfaceOp: 'append' })
      }
    }
    const content = typeof message.content === 'string'
      ? [{ type: 'text' as const, text: message.content }]
      : Array.from(message.content)
    if (message.role === 'user') {
      draft.append('user/message', createUserMessage({ content, source: { kind: 'user' } }), { surfaceOp: 'append' })
    } else {
      draft.append('assistant/message', {
        turn, step: 1, stream: [],
        message: createAssistantMessage({ content, source: { provider: 'imported-history', model: 'unknown' } }),
      }, { surfaceOp: 'append' })
    }
  }
  closeTurn()
  // oxlint-disable-next-line typescript/no-deprecated -- The constructor seed is the existing Session.create input.
  return draft.snapshotEvents()
}
