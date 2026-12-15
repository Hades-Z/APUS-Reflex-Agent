/** Capture the exact Session prefix of an SDK model dispatch and its terminal event. */
import type { Context } from '@deepseek-ai/cordis'
import {
  agentLoopRequestPrefixEnd, isAgentLoopRequest, type GenerateOptions, type StreamChunk,
} from '@deepseek-ai/dsh-llm'
import { SessionSeq, type Session, type SessionEvent, type SessionId } from '@deepseek-ai/dsh-session'

export { buildRequestView, RequestViewError, RequestViewUnsupportedError } from '@deepseek-ai/dsh-session-query'

/**
 * The installed dispatch recorder. Calling it removes every listener and pending
 * observer; {@link RequestDispatchRecorder.whenSettled} waits for one Session's
 * queued settlement records, which are appended from a microtask once the
 * publishing append has unwound.
 */
export interface RequestDispatchRecorder {
  /** Remove every listener and drop observers that never settled. */
  (): void
  /**
   * Resolve after every settlement record this recorder can still append for
   * one Session has been inserted. Waiting is per Session: another Session's
   * unsettled dispatch never blocks this one.
   * @param sessionId - the Session whose queue to drain.
   * @returns a promise that resolves once no scheduled settlement remains.
   */
  whenSettled(sessionId: SessionId): Promise<void>
}

/** One dispatch observer, from the `llm/stream` boundary through settlement. */
interface ActiveDispatch {
  readonly session: Session
  readonly dispatchSeq: SessionSeq
  readonly turn: number
  readonly step: number
  settlementSeq: SessionSeq | undefined
  streamEnded: boolean
  flushScheduled: boolean
}

/** Turn/step of the step currently dispatching, tracked from committed `step/start` events. */
type DispatchPosition = { readonly turn: number; readonly step: number }

/**
 * Install the dispatch recorder on `ctx`. Every loop-built `llm/stream`
 * request appends one `llm/dispatch` record; the matching assistant
 * settlement appends its `llm/dispatch-settled` record after the settlement
 * event commits. Hand-built calls are not recorded, and a rejected
 * observation never changes the model call.
 * @param ctx - context whose `llm/stream` waterfall and `sessions` store are observed.
 * @returns the disposer removing every listener and pending observer.
 */
export function installRequestDispatchRecorder(ctx: Context): RequestDispatchRecorder {
  const store = ctx.get('sessions')
  if (store === undefined) return Object.assign(() => undefined, { whenSettled: () => Promise.resolve() })
  const positions = new Map<string, DispatchPosition>()
  const active = new Set<ActiveDispatch>()
  /** Dispatches whose settlement record is due but not yet inserted. */
  const pendingSettlements = new Set<ActiveDispatch>()
  const settlementWaiters = new Set<{ readonly sessionId: SessionId; readonly resolve: () => void }>()

  const pendingFor = (sessionId: SessionId): boolean =>
    [...pendingSettlements].some(state => String(state.session.id) === String(sessionId))

  const releaseWaiters = (sessionId: SessionId): void => {
    if (pendingFor(sessionId)) return
    for (const waiter of [...settlementWaiters]) {
      if (String(waiter.sessionId) !== String(sessionId)) continue
      settlementWaiters.delete(waiter)
      waiter.resolve()
    }
  }

  const appendSettled = (state: ActiveDispatch, settlementSeq: SessionSeq): void => {
    active.delete(state)
    try {
      state.session.append('llm/dispatch-settled', {
        sessionId: state.session.id,
        dispatchSeq: state.dispatchSeq,
        settlementSeq,
      })
    } catch (error: unknown) {
      ctx.logger.warn(`sdk request view: failed to record llm/dispatch-settled for "${String(state.session.id)}": ${String(error)}`)
    }
  }

  // A settlement record may only be appended once the publishing append has
  // unwound: Session rejects a reentrant append, and the settlement event is
  // published from inside its own append.
  const scheduleFlush = (state: ActiveDispatch): void => {
    if (state.flushScheduled) return
    state.flushScheduled = true
    pendingSettlements.add(state)
    queueMicrotask(() => {
      state.flushScheduled = false
      // The record may only follow the settlement append that published it,
      // and only once both facts exist. A stream that has not ended, or a
      // settlement event that has not arrived yet, leaves this dispatch
      // pending; its own later edge schedules the next flush, so a waiter is
      // never released while the record it awaits is still missing.
      const settlementSeq = state.settlementSeq
      if (!state.streamEnded || settlementSeq === undefined) return
      appendSettled(state, settlementSeq)
      pendingSettlements.delete(state)
      releaseWaiters(state.session.id)
    })
  }

  const disposers = [
    ctx.on('session/disposed', (session: Session) => {
      // The session left the store: its step position and any dispatch whose
      // settlement never arrived must not outlive it. A scheduled settlement
      // record is dropped with it, so a waiter cannot wait out its timeout.
      positions.delete(String(session.id))
      for (const state of active) {
        if (state.session === session) active.delete(state)
      }
      for (const state of pendingSettlements) {
        if (state.session === session) pendingSettlements.delete(state)
      }
      releaseWaiters(session.id)
    }),
    ctx.on('session/event', (session: Session, event: SessionEvent) => {
      if (event.type === 'step/start') {
        positions.set(String(session.id), { turn: event.data.turn, step: event.data.step })
        return
      }
      if (event.type !== 'assistant/message' && event.type !== 'assistant/attempt') return
      for (const state of active) {
        if (state.session !== session
          || state.settlementSeq !== undefined
          || state.turn !== event.data.turn
          || state.step !== event.data.step
          || event.seq <= state.dispatchSeq) continue
        state.settlementSeq = event.seq
        scheduleFlush(state)
      }
    }),
    ctx.on('llm/stream', (options: GenerateOptions, next: () => AsyncIterable<StreamChunk>): AsyncIterable<StreamChunk> => {
      if (!isAgentLoopRequest(options) || options.sessionId === undefined) return next()
      const session = store.get(options.sessionId)
      const position = positions.get(String(options.sessionId))
      if (session === undefined || position === undefined) return next()
      // The loop records the prefix end when it builds the request. Middleware
      // earlier in this waterfall may have yielded before calling next(), and
      // log-only events appended in that gap are not part of this request.
      const prefixEnd = agentLoopRequestPrefixEnd(options) ?? Number(session.seq) - 1
      if (prefixEnd < 0) return next()
      let dispatchSeq: SessionSeq
      try {
        dispatchSeq = session.append('llm/dispatch', {
          sessionId: session.id,
          prefixEnd: SessionSeq(prefixEnd),
          turn: position.turn,
          step: position.step,
        }).seq
      } catch (error: unknown) {
        ctx.logger.warn(`sdk request view: failed to record llm/dispatch for "${String(session.id)}": ${String(error)}`)
        return next()
      }
      const state: ActiveDispatch = {
        session,
        dispatchSeq,
        turn: position.turn,
        step: position.step,
        settlementSeq: undefined,
        streamEnded: false,
        flushScheduled: false,
      }
      active.add(state)
      const stream = next()
      return (async function * observed(): AsyncIterable<StreamChunk> {
        try {
          yield * stream
        } finally {
          state.streamEnded = true
          scheduleFlush(state)
        }
      })()
    }),
  ]
  const dispose = (): void => {
    for (const dispose of disposers) dispose()
    active.clear()
    positions.clear()
    pendingSettlements.clear()
    // Disposal drops the observers a waiter is waiting on, so no waiter may
    // remain pending after this call.
    for (const waiter of [...settlementWaiters]) {
      settlementWaiters.delete(waiter)
      waiter.resolve()
    }
  }
  return Object.assign(dispose, {
    whenSettled(sessionId: SessionId): Promise<void> {
      if (!pendingFor(sessionId)) return Promise.resolve()
      return new Promise<void>((resolve) => { settlementWaiters.add({ sessionId, resolve }) })
    },
  })
}
