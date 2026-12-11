/**
 * JSON-RPC methods and notifications for out-of-process harness SDKs.
 * The surrounding context owns plugins, persistence, and configured adapters.
 *
 * @module @deepseek-ai/dsh-sdk-jsonrpc-server/server
 */

import type { Context } from '@deepseek-ai/cordis'
import { isAbsolute, resolve } from 'node:path'
import { brandString } from '@deepseek-ai/dsh-brand'
import type { Agent, AgentHandle, AgentSetup } from '@deepseek-ai/dsh-agent'
import { admitEncodedImages, type EncodedImageAttachment, type FileAttachmentRef, type ImageAttachmentRef } from '@deepseek-ai/dsh-attachment'
import { createUserMessage, ReasoningEffortId, type ContentBlock, type LlmRuntime } from '@deepseek-ai/dsh-llm'
import { carrierKeyOf, type Scoped } from '@deepseek-ai/dsh-scope'
import type {} from '@deepseek-ai/dsh-agent-preset-registry'
import type SubagentRuntime from '@deepseek-ai/dsh-subagent'
import type { SubagentRunEndInfo } from '@deepseek-ai/dsh-subagent'
import * as LlmDeepSeek from '@deepseek-ai/dsh-llm-deepseek-api-key'
import type {
  DebugHistoryReplayParams,
  DebugHistoryReplayResult,
  InitializeParams,
  InitializeResult,
  JsonRpcTransportPeer,
  SdkSessionSettlement,
  SessionCancelParams,
  SessionCancelResult,
  SessionDispatchesParams,
  SessionDispatchesResult,
  SessionEventNotification,
  SessionHistoryContentBlock,
  SessionHistoryMessage,
  SessionPromptParams,
  SessionPromptResult,
  SessionRequestViewParams,
  SessionRequestViewResult,
  SessionReleaseParams,
  SessionReleaseResult,
  SdkEncodedImageBlock,
  SdkRequestViewRefusal,
  SubagentFinishedNotification,
  SubagentStartedNotification,
} from '@deepseek-ai/dsh-sdk-protocol'
import { parseDebugHistoryReplayResult, SDK_REQUEST_VIEW_CAPABILITY, SDK_SESSION_RELEASE_CAPABILITY } from '@deepseek-ai/dsh-sdk-protocol'
import { SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import type { Session, SessionEvent, SessionMessageProjection } from '@deepseek-ai/dsh-session'
import {
  buildRequestView,
  installRequestDispatchRecorder,
  RequestViewError,
  RequestViewUnsupportedError,
  type RequestDispatchRecorder,
} from './request-view.ts'
import { buildHistorySeed } from './history.ts'

/**
 * The one Continuum surface this server needs: the promise that an Agent's
 * queued observations have settled. Declared here structurally so the SDK
 * server does not take a production dependency on the memory service.
 */
interface SettledObservations {
  whenSettled(agent: Agent): Promise<void>
}

/** The Continuum capability used by history admission; no production import is loaded when absent. */
interface HistoryContinuumMemory {
  admitReplayedHistory(agent: Agent): Promise<void>
  state?(): { readonly enabled: boolean; readonly mode: string }
}

interface SessionRecord {
  handle: AgentHandle
  cwd: string
  agentPreset: string | undefined
}

type SessionOpenParams = SessionPromptParams & { historyMessages?: SessionHistoryMessage[] }
type NativeHistoryParams = Omit<DebugHistoryReplayParams, 'replayId'>

interface HistoryReplayRequest {
  readonly fingerprint: string
  readonly task: Promise<DebugHistoryReplayResult>
}

function sessionReleaseParams(params: Record<string, unknown> | undefined): SessionReleaseParams {
  const sessionId = params?.sessionId
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new TypeError('session/release requires a non-empty sessionId')
  }
  const force = params?.force
  if (force !== undefined && typeof force !== 'boolean') {
    throw new TypeError('session/release force must be a boolean')
  }
  return { sessionId, ...(force === undefined ? {} : { force }) }
}

/** Validate the wire params of one `session/cancel` request. */
function cancelParams(params: Record<string, unknown> | undefined): SessionCancelParams {
  const sessionId = params?.sessionId
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new TypeError('session/cancel requires a non-empty sessionId')
  }
  return { sessionId }
}

function encodedImage(block: SessionPromptParams['contentBlocks'][number]): block is SdkEncodedImageBlock {
  return block.type === 'image' && 'data' in block
}

async function durablePromptContent(ctx: Context, blocks: SessionPromptParams['contentBlocks']): Promise<ContentBlock[]> {
  const images = blocks.filter(encodedImage)
  if (images.length === 0) return blocks as ContentBlock[]
  const attachments = ctx.get('attachments')
  if (attachments === undefined) throw new Error('SDK image prompt requires an attachment store')
  const refs = await admitEncodedImages(attachments, images.map((image): EncodedImageAttachment => ({
    data: image.data,
    mediaType: image.mimeType,
  })))
  let next = 0
  return blocks.map(block => encodedImage(block)
    ? { type: 'image', attachment: refs[next++] as ImageAttachmentRef }
    : block)
}

/** Recover the delegating parent from the service-owned scoped carrier. */
function subagentParentOf(carrier: Scoped<SubagentRuntime>): Agent {
  return carrierKeyOf(carrier) as Agent
}

declare module '@deepseek-ai/dsh-session/types' {
  interface SessionEventMap {
    /**
     * The Session log reached its durability barrier for an idle transition.
     * Appended only after the settlement records and the storage flush both
     * completed, so it answers "up to which seq is this session durably
     * stored" from the log itself. Log-only and informational: losing it
     * cannot change how the rest of the log is interpreted.
     */
    'session/flushed': {
      sessionId: import('@deepseek-ai/dsh-session/types').SessionId
      /** Last committed event seq the flush covered. */
      throughSeq: import('@deepseek-ai/dsh-session/types').SessionSeq
    }
    /** Durable debug replay identity and receipt; log-only and never model-visible. */
    'debug/history-replay': {
      version: 1
      replayId: string
      /** Canonical JSON fingerprint of the accepted replay parameters. */
      fingerprint: string
      receipt: DebugHistoryReplayResult
    }
  }
}

/** Deployment-specific status mapping for SDK turn and subagent outcomes. */
export interface HarnessSdkJsonRpcServerOptions {
  /** Report max-token termination as an accepted result instead of an infrastructure error. */
  maxTokensAsSuccess?: boolean
  /**
   * Record one minimal `llm/dispatch` fact per loop-built model call and expose
   * the read-only request-view methods. Default `false`: the recorder is off,
   * so dispatch records are not written and the capability is not advertised.
   */
  recordLlmDispatch?: boolean
  /** Enable `debug/session/replay-history`; default false rejects before Session creation. */
  debugHistoryReplay?: boolean
  /** Maximum replay messages per request; default 100000. */
  debugHistoryMaxMessages?: number
  /** Maximum UTF-8 bytes of the complete replay params; default 64 MiB. */
  debugHistoryMaxBytes?: number
  /** Maximum concurrent replay operations; additional callers wait. Default 4. */
  debugHistoryMaxConcurrent?: number
  /**
   * Message projections used when rebuilding request views. Defaults to the
   * store's registered projections; a log needing a projection outside this set
   * is refused instead of flattened.
   */
  requestViewProjections?: readonly SessionMessageProjection[]
  /**
   * Upper bound, in milliseconds, on waiting for one Agent's queued facts to
   * settle and its Session log to flush. A barrier that exceeds it fails
   * explicitly instead of hanging the cancel reply or process shutdown.
   * Defaults to 30 seconds.
   */
  settlementTimeoutMs?: number
}

/** Validate the wire params of one `session/dispatches` request. */
function dispatchesParams(params: Record<string, unknown> | undefined): SessionDispatchesParams {
  const sessionId = params?.sessionId
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new TypeError('session/dispatches requires a non-empty sessionId')
  }
  return { sessionId }
}

/** Validate the wire params of one `session/request-view` request. */
function requestViewParams(params: Record<string, unknown> | undefined): SessionRequestViewParams {
  const { sessionId, dispatchSeq } = params ?? {}
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new TypeError('session/request-view requires a non-empty sessionId')
  }
  if (typeof dispatchSeq !== 'number' || !Number.isSafeInteger(dispatchSeq) || dispatchSeq < 0) {
    throw new TypeError('session/request-view requires a non-negative safe-integer dispatchSeq')
  }
  return { sessionId, dispatchSeq }
}

interface DebugHistoryLimits {
  readonly maxMessages: number
  readonly maxBytes: number
  readonly maxConcurrent: number
}

/** Resolve and validate debug replay limits for both plugin and direct Server construction. */
function debugHistoryLimits(options: HarnessSdkJsonRpcServerOptions): DebugHistoryLimits {
  const resolved = {
    maxMessages: options.debugHistoryMaxMessages ?? 100_000,
    maxBytes: options.debugHistoryMaxBytes ?? 64 * 1024 * 1024,
    maxConcurrent: options.debugHistoryMaxConcurrent ?? 4,
  }
  for (const [name, value] of Object.entries(resolved)) {
    if (!Number.isSafeInteger(value) || value < 1) throw new TypeError(`${name} must be a positive safe integer`)
  }
  return resolved
}

const NATIVE_HISTORY_FIELDS = new Set(['sessionId', 'historyMessages', 'cwd', 'agentPreset'])
const DEBUG_HISTORY_FIELDS = new Set(['replayId', ...NATIVE_HISTORY_FIELDS])

/** Validate existing text and durable attachment blocks at the debug wire boundary. */
function debugHistoryContent(content: unknown): SessionHistoryMessage['content'] {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) throw new TypeError('debug history content must be a string or an array of durable content blocks')
  const blocks: readonly unknown[] = content
  return Array.from(blocks, (block: unknown): SessionHistoryContentBlock => {
    if (typeof block !== 'object' || block === null || Array.isArray(block)) {
      throw new TypeError('debug history content block must be an object')
    }
    const type = 'type' in block ? block.type : undefined
    if (type === 'text') {
      const text = 'text' in block ? block.text : undefined
      if (typeof text !== 'string') throw new TypeError('debug history text block requires a string')
      return { type, text }
    }
    const attachment = 'attachment' in block ? block.attachment : undefined
    if ((type !== 'image' && type !== 'file') || typeof attachment !== 'object' || attachment === null || Array.isArray(attachment)) {
      throw new TypeError('debug history accepts only text, image, and file content blocks')
    }
    const attachmentId = 'attachmentId' in attachment ? attachment.attachmentId : undefined
    const bytes = 'bytes' in attachment ? attachment.bytes : undefined
    if (typeof attachmentId !== 'string' || typeof bytes !== 'number' || !Number.isSafeInteger(bytes) || bytes < 0) {
      throw new TypeError('debug history attachment reference is malformed')
    }
    if (type === 'file') {
      const name = 'name' in attachment ? attachment.name : undefined
      if (typeof name !== 'string') throw new TypeError('debug history file reference requires a name')
      return { type, attachment: attachment as FileAttachmentRef }
    }
    const mediaType = 'mediaType' in attachment ? attachment.mediaType : undefined
    const width = 'width' in attachment ? attachment.width : undefined
    const height = 'height' in attachment ? attachment.height : undefined
    if (!['image/png', 'image/jpeg', 'image/webp', 'image/gif'].includes(String(mediaType))
      || typeof width !== 'number' || !Number.isSafeInteger(width) || width < 1
      || typeof height !== 'number' || !Number.isSafeInteger(height) || height < 1) {
      throw new TypeError('debug history image reference is malformed')
    }
    return { type, attachment: attachment as ImageAttachmentRef }
  })
}

/** Validate the wire params of one `debug/session/replay-history` request. */
function debugHistoryReplayParams(params: Record<string, unknown> | undefined): DebugHistoryReplayParams {
  const unsupported = Object.keys(params ?? {}).filter(key => !DEBUG_HISTORY_FIELDS.has(key))
  if (unsupported.length > 0) {
    throw new TypeError(`debug history replay has unsupported fields: ${unsupported.join(', ')}`)
  }
  const replayId = params?.replayId
  if (typeof replayId !== 'string' || replayId === '') {
    throw new TypeError('debug/session/replay-history requires a non-empty replayId')
  }
  return { ...historyImportParams(params), replayId }
}

function historyImportParams(params: Record<string, unknown> | undefined): NativeHistoryParams {
  const sessionId = params?.sessionId
  const rawHistory = params?.historyMessages
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new TypeError('history import requires a non-empty sessionId')
  }
  if (!Array.isArray(rawHistory)) {
    throw new TypeError('history import requires a historyMessages array')
  }
  const historyMessages = rawHistory.map((message: unknown): SessionHistoryMessage => {
    if (typeof message !== 'object' || message === null || Array.isArray(message)) {
      throw new TypeError('debug history message must be an object')
    }
    const role = 'role' in message ? message.role : undefined
    const content = debugHistoryContent('content' in message ? message.content : undefined)
    if (role !== 'user' && role !== 'assistant') {
      throw new TypeError('debug history role must be user or assistant')
    }
    return { role, content }
  })
  const cwd = params?.cwd
  const agentPreset = params?.agentPreset
  if (cwd !== undefined && typeof cwd !== 'string') throw new TypeError('debug history cwd must be a string')
  if (agentPreset !== undefined && typeof agentPreset !== 'string') {
    throw new TypeError('debug history agentPreset must be a string')
  }
  return {
    sessionId, historyMessages,
    ...cwd === undefined ? {} : { cwd },
    ...agentPreset === undefined ? {} : { agentPreset },
  }
}

function successStatus(reason: string, options: HarnessSdkJsonRpcServerOptions): 'ok' | 'error' {
  if (reason === 'completed') return 'ok'
  return reason === 'max-tokens' && options.maxTokensAsSuccess === true ? 'ok' : 'error'
}

/**
 * SDK server over one booted harness context and transport peer. Construction
 * subscribes to session, agent, and subagent lifecycle events until shutdown;
 * reinitialization is unsupported.
 */
export class HarnessSdkJsonRpcServer {
  private cwd = process.cwd()
  private provider = 'deepseek-official'
  private model = 'deepseek-official'
  private reasoningEffort: ReturnType<typeof ReasoningEffortId> | undefined
  private maxTokens: number | undefined
  private llmFiber: { dispose(): Promise<void> } | undefined
  private readonly sessions = new Map<string, SessionRecord>()
  private readonly historyReplays = new Map<string, HistoryReplayRequest>()
  private readonly replayLimits: DebugHistoryLimits
  private activeHistoryReplays = 0
  private readonly replayWaiters: {
    resolve: () => void
    reject: (error: Error) => void
  }[] = []
  private readonly sessionCreations = new Map<string, Promise<SessionRecord>>()
  private readonly activePrompts = new Map<string, number>()
  private readonly releasingSessions = new Set<string>()
  private readonly releaseTasks = new Set<Promise<SessionReleaseResult>>()
  /**
   * Cancellation generation per session. A prompt snapshots it on arrival and
   * re-reads it before delivery, so only work that was already in flight when
   * the cancel landed is refused; a prompt sent afterwards still runs.
   */
  private readonly cancelGenerations = new Map<string, number>()
  private readonly disposers: (() => void)[] = []
  private dispatchRecorder: RequestDispatchRecorder | undefined
  private shutdownTask: Promise<Record<string, never>> | undefined
  private shuttingDown = false
  private initialized = false

  constructor(
    private readonly ctx: Context,
    private readonly transport: JsonRpcTransportPeer,
    private readonly options: HarnessSdkJsonRpcServerOptions = {},
  ) {
    const serverOptions = this.options
    this.replayLimits = debugHistoryLimits(this.options)
    if (serverOptions.recordLlmDispatch === true) {
      this.dispatchRecorder = installRequestDispatchRecorder(ctx)
    }
    this.disposers.push(ctx.on('session/event', (session, event) => {
      const payload: SessionEventNotification = { sessionId: String(session.id), event }
      this.transport.notify('session.event', payload)
    }))
    this.disposers.push(ctx.on('agent/status', ({ agent, status }) => {
      const sessionId = String(agent.session.id)
      const epoch = this.bumpStatusEpoch(sessionId)
      // A settled idle is claimed only when some fact source can still be
      // draining: the dispatch recorder's pending settlement records or the
      // memory service's queued admissions. Without either the transition is
      // forwarded exactly as observed.
      if (status !== 'idle' || !this.hasSettlementSources()) {
        if (status !== 'idle') {
          this.idleAnnounced.delete(sessionId)
          // A drain started for the previous idle covers only the facts queued
          // then. New work owns a new pass, so a later `cancel` or idle cannot
          // be answered by the stale one.
          this.settledDrains.delete(agent)
        }
        this.transport.notify('session.status', { sessionId, status })
        return
      }
      void this.announceSettledIdle(agent, sessionId, epoch)
    }))
    this.disposers.push(ctx.on('session/created', (session) => {
      const parentSession = session.header.parentSession
      if (parentSession === undefined) return
      const payload: SubagentStartedNotification = {
        parentSessionId: String(parentSession),
        childSessionId: String(session.id),
      }
      this.transport.notify('subagent.started', payload)
    }))
    this.disposers.push(ctx.on('subagent/end', function (this: Scoped<SubagentRuntime>, info: SubagentRunEndInfo) {
      const parent = subagentParentOf(this)
      // This protocol reports only in-process child sessions. The service
      // snapshots the provider name and local flag through child disposal;
      // matching ids or parent lineage alone never establishes locality.
      if (!info.local) return
      const payload: SubagentFinishedNotification = {
        provider: info.provider,
        agentId: String(info.id),
        parentSessionId: String(parent.session.id),
        childSessionId: String(info.id),
        status: successStatus(info.stopReason, serverOptions),
        stopReason: info.stopReason,
        ...(info.lastAssistantMessage === undefined
          ? {}
          : { lastAssistantMessage: [...info.lastAssistantMessage] }),
      }
      transport.notify('subagent.finished', payload)
    }))
  }

  /**
   * Validate and configure the SDK route, mounting the DeepSeek fallback only when unowned.
   * @param params - SDK handshake parameters.
   * @returns server identity for the handshake.
   */
  async initialize(params: InitializeParams): Promise<InitializeResult> {
    if (params.reasoningEffort !== undefined
      && (typeof params.reasoningEffort !== 'string' || params.reasoningEffort.length === 0)) {
      throw new TypeError('initialize reasoningEffort must be a non-empty string')
    }
    if (params.maxTokens !== undefined
      && (!Number.isSafeInteger(params.maxTokens) || params.maxTokens <= 0)) {
      throw new TypeError('initialize maxTokens must be a positive safe integer')
    }
    const cwd = resolve(params.cwd)
    const provider = params.provider
    const model = params.model
    const reasoningEffort = params.reasoningEffort === undefined
      ? undefined
      : ReasoningEffortId(params.reasoningEffort)
    if (!this.hasAdapterFor(provider)) {
      if (provider !== 'deepseek-official') throw new Error(`no adapter registered for provider "${provider}"`)
      this.llmFiber = await this.ctx.plugin(LlmDeepSeek)
    }
    // Adapter presence was read from this service above; a successful fallback mount also requires it.
    const llm = this.ctx.get('llm') as LlmRuntime
    await llm.resolveCallConfig({
      provider,
      model,
      ...reasoningEffort === undefined ? {} : { reasoningEffort },
      ...params.maxTokens === undefined ? {} : { maxTokens: params.maxTokens },
    })
    // A preset whose plugins fail to mount (a missing required config field,
    // an unloadable row) makes every session on it fail. The handshake is where
    // the deployment can still see that: a run that starts and then fails at
    // its first message reads as a task failure instead of a broken profile.
    await this.assertDefaultPresetUsable()
    this.cwd = cwd
    this.provider = provider
    this.model = model
    this.reasoningEffort = reasoningEffort
    this.maxTokens = params.maxTokens
    this.initialized = true
    const capabilities = [
      ...(this.canOpenNativeHistory() ? ['native-history/open-v1'] : []),
      ...(this.dispatchRecorder === undefined ? [] : [SDK_REQUEST_VIEW_CAPABILITY]),
      ...(this.canReleaseSessions() ? [SDK_SESSION_RELEASE_CAPABILITY] : []),
    ]
    return {
      serverInfo: { name: 'deepseek-harness-sdk-runtime', version: '0.0.1' },
      ...(capabilities.length === 0 ? {} : { capabilities }),
    }
  }

  private canReleaseSessions(): boolean {
    const sessions = this.ctx.get('sessions')
    const persistence = this.ctx.get('sessionPersistence')
    const query = this.ctx.get('sessionQuery')
    return sessions !== undefined
      && typeof sessions.get === 'function'
      && typeof sessions.flush === 'function'
      && persistence !== undefined
      && typeof persistence.open === 'function'
      && query !== undefined
      && typeof query.observeSession === 'function'
  }

  /**
   * Refuse the handshake when the composition's default agent preset is broken.
   *
   * Sessions that name no preset run on this one, so a preset that cannot mount
   * would fail every run at its first message. Reporting it here keeps the
   * deployment fault at the point where it can still be corrected; a
   * composition without a preset registry is not affected, because its sessions
   * do not mount one.
   */
  private async assertDefaultPresetUsable(): Promise<void> {
    const presets = this.ctx.get('agentPresets')
    if (presets === undefined) return
    const preset = await presets.resolve()
    if (preset.broken === undefined) return
    throw new Error(`default agent preset "${preset.id}" cannot mount: ${preset.broken}`)
  }

  /**
   * List one session's recorded model dispatches. The session may be live or
   * only durable; each record names the exact prefix its request came from.
   * @param params - target session.
   * @returns the session id and its dispatch records in commit order.
   * @throws when the recorder is off for this runtime.
   */
  async dispatches(params: SessionDispatchesParams): Promise<SessionDispatchesResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    this.assertRequestViews()
    const sessionId = SessionId(params.sessionId)
    let events: readonly SessionEvent[]
    try {
      events = await this.sessionEvents(sessionId)
    } catch (error: unknown) {
      // An unknown session is classified like the request-view path: the client
      // reads the same `data.code` instead of parsing message text.
      throw Object.assign(new Error(error instanceof Error ? error.message : String(error)), { data: refusalOf(error) })
    }
    const dispatches = events
      .flatMap(event => event.type === 'llm/dispatch' ? [event] : [])
      .map((event) => {
        const settlement = events.find((candidate): candidate is Extract<SessionEvent, { type: 'llm/dispatch-settled' }> =>
          candidate.type === 'llm/dispatch-settled'
          && candidate.data.dispatchSeq === event.seq)
        return {
          dispatchSeq: Number(event.seq),
          prefixEnd: Number(event.data.prefixEnd),
          turn: event.data.turn,
          step: event.data.step,
          ...settlement === undefined ? {} : { settlementSeq: Number(settlement.data.settlementSeq) },
        }
      })
    return { sessionId: params.sessionId, dispatches }
  }

  /**
   * Rebuild one recorded dispatch's model input from its exact committed log
   * prefix through the native Session primitives.
   * @param params - target session and dispatch record.
   * @returns the reconstructed header, messages, tools, and tool history.
   * @throws when the recorder is off, the params are invalid, the session or
   *   dispatch is unknown, or the prefix needs an unavailable projection.
   */
  async requestView(params: SessionRequestViewParams): Promise<SessionRequestViewResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    this.assertRequestViews()
    const projections = this.options.requestViewProjections
    try {
      const view = await buildRequestView(this.ctx, {
        sessionId: SessionId(params.sessionId),
        dispatchSeq: SessionSeq(params.dispatchSeq),
        ...projections === undefined ? {} : { projections },
      })
      return {
        sessionId: String(view.sessionId),
        dispatchSeq: Number(view.dispatchSeq),
        prefixEnd: Number(view.prefixEnd),
        turn: view.turn,
        step: view.step,
        header: view.header,
        messages: view.messages,
        ...view.tools === undefined ? {} : { tools: view.tools },
        toolHistory: view.toolHistory,
        ...view.settlementSeq === undefined ? {} : { settlementSeq: Number(view.settlementSeq) },
        projectionTypes: view.projectionTypes,
      }
    } catch (error: unknown) {
      throw Object.assign(new Error(error instanceof Error ? error.message : String(error)), { data: refusalOf(error) })
    }
  }

  /** Refuse read-only request views when this runtime recorded no dispatches. */
  private assertRequestViews(): void {
    if (this.dispatchRecorder === undefined) {
      throw new Error('this SDK runtime does not support read-only request views; start it with recordLlmDispatch enabled')
    }
  }

  /**
   * Read one session's complete event log for request facts. A live session is
   * flushed to its durability barrier first; a disposed one is read from
   * storage. Neither path mutates the session.
   * @param sessionId - the session to read.
   * @returns contiguous events from seq 0.
   */
  private async sessionEvents(sessionId: SessionId): Promise<readonly SessionEvent[]> {
    const sessions = this.ctx.get('sessions')
    if (sessions === undefined) throw new Error('request views require the session store')
    const persistence = this.ctx.get('sessionPersistence')
    if (persistence === undefined) throw new Error('request views require session persistence')
    const live = sessions.get(sessionId)
    if (live !== undefined) await sessions.flush(live)
    let handle
    try {
      handle = await persistence.open(sessionId, 'read')
    } catch (_error: unknown) {
      // Every open failure on this path means the recorded session cannot be
      // read at all: it is gone, or storage refused it.
      throw new RequestViewError(
        `session "${String(sessionId)}" was not found`,
        'SESSION_NOT_FOUND',
      )
    }
    try {
      const read = await handle.read(0)
      return read.events
    } finally {
      await handle.close()
    }
  }

  private assertHistoryInput(params: NativeHistoryParams, fields: ReadonlySet<string>): void {
    const unsupported = Object.keys(params).filter(key => !fields.has(key))
    if (unsupported.length > 0) {
      throw new TypeError(`debug history replay has unsupported fields: ${unsupported.join(', ')}`)
    }
    if (!params.sessionId) throw new TypeError('history import requires sessionId')
    if (params.cwd !== undefined && params.cwd !== this.cwd) {
      throw new Error('debug history replay workspace must equal the initialized cwd')
    }
    if (params.historyMessages.length > this.replayLimits.maxMessages) {
      throw new RangeError('debug history replay exceeds the message budget')
    }
    for (const message of params.historyMessages) debugHistoryContent(message.content)
    const bytes = Buffer.byteLength(JSON.stringify(params))
    if (bytes > this.replayLimits.maxBytes) {
      throw new RangeError(`debug history replay uses ${bytes} bytes, above the ${this.replayLimits.maxBytes}-byte budget`)
    }
  }

  private async claimReplaySlot(): Promise<void> {
    if (this.activeHistoryReplays < this.replayLimits.maxConcurrent && this.replayWaiters.length === 0) {
      this.activeHistoryReplays += 1
      return
    }
    await new Promise<void>((resolve, reject) => {
      this.replayWaiters.push({ resolve, reject })
    })
  }

  private releaseReplaySlot(): void {
    const next = this.replayWaiters.shift()
    if (next !== undefined) next.resolve()
    else this.activeHistoryReplays -= 1
  }

  /**
   * Replay recorded role/content history into a new native Session without calling a model or tool.
   * @param params - caller replay identity, target Session, and ordered source messages.
   * @returns source counts and the durability state that controls whether a current query may follow.
   */
  async replayHistory(params: DebugHistoryReplayParams): Promise<DebugHistoryReplayResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    if (this.options.debugHistoryReplay !== true) throw new Error('debug history replay is disabled')
    if (!params.replayId) throw new TypeError('debug history replay requires replayId')
    this.assertHistoryInput(params, DEBUG_HISTORY_FIELDS)
    const fingerprint = JSON.stringify({
      sessionId: params.sessionId,
      cwd: params.cwd ?? null,
      agentPreset: params.agentPreset ?? null,
      historyMessages: params.historyMessages.map(({ role, content }) => ({ role, content })),
    })
    const existing = this.historyReplays.get(params.replayId)
    if (existing !== undefined) {
      if (existing.fingerprint !== fingerprint) {
        throw new Error(`replayId "${params.replayId}" was already used with different history parameters`)
      }
      return existing.task
    }
    const task = this.performOrRecoverReplay(params, fingerprint)
    const entry = { fingerprint, task }
    this.historyReplays.set(params.replayId, entry)
    try {
      return await task
    } catch (error: unknown) {
      if (this.historyReplays.get(params.replayId) === entry) this.historyReplays.delete(params.replayId)
      throw error
    }
  }

  private async performOrRecoverReplay(
    params: DebugHistoryReplayParams,
    fingerprint: string,
  ): Promise<DebugHistoryReplayResult> {
    let events: readonly SessionEvent[]
    try {
      events = await this.sessionEvents(SessionId(params.sessionId))
    } catch (error: unknown) {
      if (error instanceof RequestViewError && error.code === 'SESSION_NOT_FOUND') {
        return this.performReplayHistory(params, fingerprint)
      }
      throw error
    }
    const records = events.filter(event => event.type === 'debug/history-replay'
      && event.data.replayId === params.replayId)
    if (records.length > 1) throw new Error(`replayId "${params.replayId}" has multiple durable receipts`)
    const saved = records[0]
    if (saved !== undefined) {
      if (saved.type !== 'debug/history-replay') throw new TypeError('invalid replay receipt type')
      if (saved.data.fingerprint !== fingerprint) {
        throw new Error(`replayId "${params.replayId}" was already used with different history parameters`)
      }
      return parseDebugHistoryReplayResult(saved.data.receipt, params)
    }
    return this.performReplayHistory(params, fingerprint)
  }

  private canOpenNativeHistory(): boolean {
    const memory = this.ctx.get('continuumMemory') as HistoryContinuumMemory | undefined
    const state = memory?.state?.()
    return this.options.debugHistoryReplay !== true && !(state?.enabled && state.mode === 'active')
  }

  private async openNativeHistory(params: NativeHistoryParams): Promise<{ sessionId: string }> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    if (!this.canOpenNativeHistory()) throw new Error('native history import requires a native profile')
    this.assertHistoryInput(params, NATIVE_HISTORY_FIELDS)
    if (params.historyMessages.length === 0) throw new TypeError('native history import requires at least one message')
    await this.claimReplaySlot()
    if (this.shuttingDown || this.releasingSessions.has(params.sessionId)) {
      this.releaseReplaySlot()
      throw new Error('native history import is unavailable during shutdown or release')
    }
    this.activePrompts.set(params.sessionId, (this.activePrompts.get(params.sessionId) ?? 0) + 1)
    try {
      await this.verifyReplayAttachments(params.historyMessages)
      const record = await this.getOrCreateSession({
        ...params, contentBlocks: [],
      })
      await this.drainSettled(record.handle.agent, params.sessionId)
      return { sessionId: params.sessionId }
    } finally {
      const remaining = (this.activePrompts.get(params.sessionId) ?? 1) - 1
      if (remaining > 0) this.activePrompts.set(params.sessionId, remaining)
      else this.activePrompts.delete(params.sessionId)
      this.releaseReplaySlot()
    }
  }

  /** Verify every referenced object through the mounted attachment provider before creating an Agent. */
  private async verifyReplayAttachments(messages: readonly SessionHistoryMessage[]): Promise<void> {
    const blocks = messages.flatMap(message => typeof message.content === 'string' ? [] : message.content)
    if (blocks.every(block => block.type === 'text')) return
    const attachments = this.ctx.get('attachments')
    if (attachments === undefined) throw new Error('debug history attachment references require ctx.attachments')
    for (const block of blocks) {
      if (block.type === 'text') continue
      if (block.type === 'image') {
        await attachments.readImage(block.attachment)
        continue
      }
      for await (const chunk of attachments.readFileStream(block.attachment)) void chunk
    }
  }

  private async performReplayHistory(
    params: DebugHistoryReplayParams,
    fingerprint: string,
  ): Promise<DebugHistoryReplayResult> {
    await this.claimReplaySlot()
    if (this.shuttingDown || this.releasingSessions.has(params.sessionId)) {
      this.releaseReplaySlot()
      throw new Error(`session "${params.sessionId}" cannot accept replay during shutdown or release`)
    }
    this.activePrompts.set(params.sessionId, (this.activePrompts.get(params.sessionId) ?? 0) + 1)
    try {
      await this.verifyReplayAttachments(params.historyMessages)
      const record = await this.getOrCreateSession({
        sessionId: params.sessionId,
        contentBlocks: [],
        historyMessages: params.historyMessages,
        ...params.cwd === undefined ? {} : { cwd: params.cwd },
        ...params.agentPreset === undefined ? {} : { agentPreset: params.agentPreset },
      })
      await this.drainSettled(record.handle.agent, params.sessionId)
      // The replay has no current query, so every turn/end here belongs to the constructor seed.
      const events = await this.sessionEvents(SessionId(params.sessionId))
      const lastSource = events.findLast(event => event.type === 'turn/end')
      const flushed = events.findLast(event => event.type === 'session/flushed')
      const sourcePersistence = flushed !== undefined
        && (lastSource === undefined || Number(flushed.data.throughSeq) >= Number(lastSource.seq))
        ? 'durable' : 'unverified'
      const memory = this.ctx.get('continuumMemory') as HistoryContinuumMemory | undefined
      const state = memory?.state?.()
      const active = state?.enabled === true && state.mode === 'active'
      const queued = new Set(events.flatMap(event => event.type === 'continuum/memory-index-queued'
        ? [String(event.data.recordId)] : []))
      const records = new Set(events.flatMap(event => event.type === 'continuum/memory-record'
        && event.data.operation === 'create' ? [String(event.data.record.id)] : []))
      const applied = new Set(events.flatMap(event => event.type === 'continuum/memory-index-rebuilt'
        ? (event.data.appliedRecords ?? []).map(record => String(record.recordId)) : []))
      const unconfirmed = [...records].filter(id => !applied.has(id))
      const lastIndex = events.findLast(event => event.type === 'continuum/memory-index-queued'
        || event.type === 'continuum/memory-index-rebuilt' || event.type === 'continuum/memory-index')
      let indexPersistence: DebugHistoryReplayResult['indexPersistence'] = 'not-applicable'
      if (active && records.size > 0) {
        if (unconfirmed.some(id => !queued.has(id))) indexPersistence = 'unverified'
        else if (unconfirmed.length > 0) indexPersistence = 'pending'
        else if (flushed !== undefined && lastIndex !== undefined
          && Number(flushed.data.throughSeq) >= Number(lastIndex.seq)) indexPersistence = 'durable'
        else indexPersistence = 'unverified'
      }
      const candidateResults = events.flatMap(event => event.type === 'continuum/memory-write-result'
        ? event.data.candidateResults : [])
      const candidateWrites = events.flatMap(event => event.type === 'continuum/memory-write-candidates'
        ? [event.data] : [])
      const failedCandidates = candidateResults.filter(result => result.status !== 'record_accepted'
        && result.status !== 'already_exists' && result.status !== 'rejected').length
      const uncoveredSourceIds = new Set(candidateWrites.flatMap(write => (write.unexaminedSourceRefs ?? [])
        .map(ref => `${String(ref.sessionId)}:${String(ref.eventSeq)}`)))
      if (active) {
        const examinedUsers = new Set(candidateWrites.flatMap(write => write.origin === 'user-message'
          && write.triggerRef !== undefined
          ? [`${String(write.triggerRef.sessionId)}:${String(write.triggerRef.eventSeq)}`] : []))
        const executionWindows = candidateWrites.flatMap((write) => {
          const window = write.window
          if (write.origin !== 'execution' || window?.kind !== 'execution' || write.triggerRef === undefined
            || String(write.triggerRef.sessionId) !== String(record.handle.agent.session.id)
            || Number(write.triggerRef.eventSeq) !== Number(window.stepEndSeq)) return []
          const unexamined = write.unexaminedSourceRefs ?? []
          return [{
            start: Number(window.stepStartSeq), end: Number(window.stepEndSeq),
            complete: write.coverage.sourceWindowComplete && write.coverage.candidateListComplete
              && write.coverage.missingEvidence.length === 0,
            partial: unexamined.length > 0,
            unexamined,
          }]
        })
        for (const event of events) {
          const ref = `${String(record.handle.agent.session.id)}:${String(event.seq)}`
          if (event.type === 'user/message' && event.data.source.kind === 'user' && !examinedUsers.has(ref)) {
            uncoveredSourceIds.add(ref)
          }
          if (event.type !== 'assistant/message' && event.type !== 'tool/result') continue
          const seq = Number(event.seq)
          const examined = executionWindows.some(window => window.start <= seq && seq <= window.end
            && (window.complete || (window.partial && !window.unexamined.some(source =>
              String(source.sessionId) === String(record.handle.agent.session.id) && Number(source.eventSeq) === seq))))
          if (!examined) uncoveredSourceIds.add(ref)
        }
      }
      const uncoveredSources = uncoveredSourceIds.size
      const incompleteWrites = candidateWrites.some(write => write.status === 'failed'
        || !write.coverage.sourceWindowComplete
        || !write.coverage.candidateListComplete || write.coverage.missingEvidence.length > 0)
        || events.some(event => event.type === 'continuum/memory-write-result'
          && (event.data.missingEvidence.length > 0 || event.data.partialFailures.length > 0))
      const receipt: DebugHistoryReplayResult = {
        replayId: params.replayId,
        sessionId: params.sessionId,
        replayedMessages: params.historyMessages.length,
        replayedTurns: events.filter(event => event.type === 'turn/start').length,
        admittedRecords: candidateResults.filter(result => result.status === 'record_accepted').length,
        deduplicatedRecords: candidateResults.filter(result => result.status === 'already_exists').length,
        rejectedCandidates: candidateResults.filter(result => result.status === 'rejected').length,
        failedCandidates,
        uncoveredSources,
        sourcePersistence,
        indexPersistence,
        historyMode: active ? 'continuum-active' : 'native',
        canPrompt: sourcePersistence === 'durable' && indexPersistence !== 'pending' && indexPersistence !== 'unverified'
          && failedCandidates === 0 && uncoveredSources === 0 && !incompleteWrites,
      }
      record.handle.agent.session.append('debug/history-replay', {
        version: 1, replayId: params.replayId, fingerprint, receipt,
      })
      await this.drainSettled(record.handle.agent, params.sessionId)
      const persisted = await this.sessionEvents(SessionId(params.sessionId))
      const saved = persisted.findLast(event => event.type === 'debug/history-replay'
        && event.data.replayId === params.replayId)
      if (saved?.type !== 'debug/history-replay' || saved.data.fingerprint !== fingerprint
        || JSON.stringify(saved.data.receipt) !== JSON.stringify(receipt)) {
        throw new Error('debug history replay receipt failed its durable readback')
      }
      return parseDebugHistoryReplayResult(saved.data.receipt, params)
    } finally {
      const remaining = (this.activePrompts.get(params.sessionId) ?? 1) - 1
      if (remaining > 0) this.activePrompts.set(params.sessionId, remaining)
      else this.activePrompts.delete(params.sessionId)
      this.releaseReplaySlot()
    }
  }

  /**
   * Queue one identified current user prompt after admitting its optional ordered history.
   * @param params - target session, current user content, and history for a new session.
   * @returns the queued message identity; no storage flush is awaited.
   */
  async prompt(params: SessionPromptParams): Promise<SessionPromptResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    if ('historyMessages' in params) {
      throw new TypeError('session/prompt accepts only current input; use debug/session/replay-history for historyMessages')
    }
    const sessionId = params.sessionId
    if (this.releasingSessions.has(sessionId)) {
      throw new Error(`session "${sessionId}" is being released`)
    }
    this.activePrompts.set(sessionId, (this.activePrompts.get(sessionId) ?? 0) + 1)
    try {
      return await this.promptActive(params)
    } finally {
      const remaining = (this.activePrompts.get(sessionId) ?? 1) - 1
      if (remaining > 0) this.activePrompts.set(sessionId, remaining)
      else this.activePrompts.delete(sessionId)
    }
  }

  private async promptActive(params: SessionPromptParams): Promise<SessionPromptResult> {
    // Snapshot before any await: this prompt owns the generation it arrived in.
    const generation = this.cancelGenerationOf(params.sessionId)
    const rec = await this.getOrCreateSession(params)
    // An agent-loop-only reload disposes the loop's agents while this record
    // survives; a retained agent accepts followup() silently, so validate the
    // record against the live registry before delivery.
    this.assertLiveAgent(rec, params.sessionId)
    const content = await durablePromptContent(this.ctx, params.contentBlocks)
    // Attachment admission crosses an async boundary where shutdown or an
    // agent-loop reload may detach the retained handle.
    this.assertLiveAgent(rec, params.sessionId)
    // Re-read after the last await: a cancel that arrived while this prompt
    // was prepared owns this generation, so the prompt must not start work the
    // caller already stopped. The check and followup below run without an
    // await, so a cancel cannot interleave between them.
    if (this.cancelGenerationOf(params.sessionId) !== generation) {
      throw new Error(`session was cancelled while this prompt was in flight: ${params.sessionId}`)
    }
    const message = createUserMessage({
      content,
      source: { kind: 'user' },
    })
    // Record the endpoint before the prompt starts work, so the first file or
    // command the agent issues already reaches the run's own task service. The
    // check and append run without an await, like the cancel check above.
    if (params.execEndpoint !== undefined) {
      rec.handle.agent.session.append('exec/endpoint', {
        endpoint: params.execEndpoint, requestId: message.id,
      })
    }
    rec.handle.agent.followup(message)
    return { messageId: message.id }
  }

  private cancelGenerationOf(sessionId: string): number {
    return this.cancelGenerations.get(sessionId) ?? 0
  }

  /**
   * Release one SDK session; forced release cancels active work before disposal.
   * Ordinary release still requires an idle session and durable log readback.
   * @param params - identity of the session to release and whether to force disposal.
   * @returns confirmation that no live Agent or Session remains for the identity.
   */
  async release(params: SessionReleaseParams): Promise<SessionReleaseResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    if (this.shuttingDown) throw new Error('SDK server is shutting down')
    const sessionId = params.sessionId
    if (this.releasingSessions.has(sessionId)) {
      throw new Error(`session "${sessionId}" release is already in progress`)
    }
    if ((this.activePrompts.get(sessionId) ?? 0) > 0 && params.force !== true) {
      throw new Error(`session "${sessionId}" has a prompt request in progress`)
    }
    if (!this.sessions.has(sessionId) && !this.sessionCreations.has(sessionId)) {
      return { sessionId, released: true }
    }
    if (!this.canReleaseSessions()) {
      throw new Error('session/release requires session storage, persistence and query services')
    }
    this.releasingSessions.add(sessionId)
    const task = this.releaseSession(sessionId, params.force === true)
    this.releaseTasks.add(task)
    try {
      return await task
    } finally {
      this.releaseTasks.delete(task)
      this.releasingSessions.delete(sessionId)
    }
  }

  private async releaseSession(sessionId: string, force: boolean): Promise<SessionReleaseResult> {
    const pending = this.sessionCreations.get(sessionId)
    if (pending !== undefined) await pending
    const record = this.sessions.get(sessionId)
    if (record === undefined) return { sessionId, released: true }
    this.assertLiveAgent(record, sessionId)
    const agent = record.handle.agent
    if (force) {
      // A failed cancellation cannot satisfy the idle barrier. Refuse any
      // prompt still preparing, then let the handle dispose and await its own
      // work instead of leaving this session registered forever.
      this.cancelGenerations.set(sessionId, this.cancelGenerationOf(sessionId) + 1)
      agent.cancel({ kind: 'user' })
      await record.handle.dispose()
      if (this.sessions.get(sessionId) === record) this.sessions.delete(sessionId)
      return { sessionId, released: true }
    }
    if (agent.status === 'running' || agent.inbox.nextTurn.length > 0 || agent.inbox.nextStep.length > 0) {
      throw new Error(`session "${sessionId}" is running or has pending input`)
    }
    await this.withSettlementDeadline(agent.whenIdle(), sessionId)
    await this.drainSettled(agent, sessionId)

    const live = this.ctx.get('sessions')?.get(SessionId(sessionId))
    if (live === undefined) throw new Error(`session "${sessionId}" disappeared before release`)
    const expectedThrough = Number(live.seq) - 1
    const persisted = await this.sessionEvents(SessionId(sessionId))
    const persistedThrough = Number(persisted[persisted.length - 1]?.seq ?? -1)
    if (persistedThrough !== expectedThrough) {
      throw new Error(
        `session "${sessionId}" is not durable through seq ${expectedThrough} (stored through ${persistedThrough})`,
      )
    }

    await record.handle.dispose()
    if (this.sessions.get(sessionId) === record) this.sessions.delete(sessionId)
    return { sessionId, released: true }
  }

  /**
   * Cancel one session's active and queued work, then wait for it to stop.
   * Other sessions and the surrounding runtime are untouched.
   * @param params - the session whose work must stop.
   * @returns confirmation only after the session reached quiescence.
   */
  async cancel(params: SessionCancelParams): Promise<SessionCancelResult> {
    if (!this.initialized) throw new Error('SDK server is not initialized')
    // Advance before any await: a prompt already preparing re-reads this
    // generation before its synchronous delivery and is refused, while a
    // prompt sent after this call starts a later generation and still runs.
    this.cancelGenerations.set(params.sessionId, this.cancelGenerationOf(params.sessionId) + 1)
    const rec = this.sessions.get(params.sessionId)
    if (rec === undefined) {
      // No live agent means no work to stop. A prompt still awaiting session
      // creation is refused by the generation check, so none can start later.
      return { sessionId: params.sessionId, cancelled: true }
    }
    this.assertLiveAgent(rec, params.sessionId)
    rec.handle.agent.cancel({ kind: 'user' })
    // Settlement, not the request above, is what this method reports. The
    // agent's own idle only drains its turn; observations queued at the last
    // step boundary and their durable flush are the two facts a caller of
    // cancel must be able to read back immediately. The status notification
    // itself stays with the listener, which applies the same barrier.
    await rec.handle.agent.whenIdle()
    await this.drainSettled(rec.handle.agent, params.sessionId)
    return { sessionId: params.sessionId, cancelled: true }
  }

  /** Sessions whose settled-idle notification already went out, until the next running transition. */
  private readonly idleAnnounced = new Set<string>()
  /** Per-session status generation; a later transition makes an older settled-idle stale. */
  private readonly statusEpochs = new Map<string, number>()
  /** One in-flight settle-and-flush per agent, shared by the notification and cancel. */
  private readonly settledDrains = new Map<Agent, Promise<void>>()

  private bumpStatusEpoch(sessionId: string): number {
    const next = (this.statusEpochs.get(sessionId) ?? 0) + 1
    this.statusEpochs.set(sessionId, next)
    return next
  }

  /**
   * The mounted memory service, read structurally: a context that publishes a
   * different implementation under this name (a test stand-in, a stripped
   * composition) has no settlement queue to wait for.
   * @returns the service when it exposes {@link SettledObservations.whenSettled}.
   */
  private settledObservations(): SettledObservations | undefined {
    const candidate = this.ctx.get('continuumMemory') as Partial<SettledObservations> | undefined
    return typeof candidate?.whenSettled === 'function' ? candidate as SettledObservations : undefined
  }

  /** Whether any mounted fact source can still be inserting facts for an idle Agent. */
  private hasSettlementSources(): boolean {
    return this.dispatchRecorder !== undefined || this.settledObservations() !== undefined
  }

  /**
   * Reject when `work` has not settled within this runtime's settlement bound;
   * `settlementTimeoutMs: 0` disables the timer. The timer is unref'd so an
   * otherwise finished process is never held open by a barrier nobody waits on.
   * A rejection of `work` propagates as the same value.
   * @param work - the barrier to bound.
   * @param sessionId - session named in the timeout failure.
   * @returns the barrier's own outcome when it settles in time.
   */
  private withSettlementDeadline<T>(work: Promise<T>, sessionId: string): Promise<T> {
    const timeoutMs = this.options.settlementTimeoutMs ?? 30_000
    if (timeoutMs <= 0) return work
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error(`session "${sessionId}" did not settle and flush within ${timeoutMs}ms`))
      }, timeoutMs)
      timer.unref()
      work.then(
        (value) => { clearTimeout(timer); resolve(value) },
        (error: unknown) => {
          clearTimeout(timer)
          // The barrier's own rejection is the caller-visible failure: it may
          // carry an arbitrary value from a listener, so it is preserved
          // verbatim rather than wrapped.
          reject(error)
        },
      )
    })
  }

  /**
   * Wait for every fact this Agent's last work produced, then make its log
   * durable. Three facts are distinct: the loop stopped, the recorder's
   * scheduled settlement records were inserted, and the queued memory
   * admissions resolved. Only after all three does the Session flush. Concurrent
   * callers (the status listener and `cancel`) share one pass, so a session's
   * observations are never awaited twice.
   * @param agent - the session's live agent.
   * @returns a promise that resolves after settlement and the storage flush.
   * @throws when the recorder, the memory service, or the flush reports failure,
   *   or the barrier exceeds {@link HarnessSdkJsonRpcServerOptions.settlementTimeoutMs}.
   */
  private drainSettled(agent: Agent, sessionId: string): Promise<void> {
    const pending = this.settledDrains.get(agent)
    if (pending !== undefined) return pending
    const drain = (async () => {
      await this.withSettlementDeadline((async () => {
        // Native dispatch settlement records are appended from a microtask
        // after the publishing append unwinds; wait for that queue, not for a
        // scheduler delay.
        await this.dispatchRecorder?.whenSettled(SessionId(sessionId))
        await this.settledObservations()?.whenSettled(agent)
      })(), sessionId)
      // A composition that publishes something else under this name has no
      // live session to flush; only the store's real surface is awaited.
      const sessions = this.ctx.get('sessions')
      const store = typeof sessions?.get === 'function' && typeof sessions.flush === 'function'
        ? sessions as {
          get(id: SessionId): Session | undefined
          flush(session: Session): Promise<boolean>
        }
        : undefined
      const live = store?.get(SessionId(sessionId))
      if (store !== undefined && live !== undefined) {
        // 覆盖范围在 flush 之前固定：等待期间可以有新事件进入内存，
        // 只有这一刻之前的序号才是本次确认真正写进存储的部分。
        const throughSeq = Number(live.seq) - 1
        const participated = await this.withSettlementDeadline(
          Promise.resolve(store.flush(live)), sessionId,
        )
        // `false` 表示没有任何持久化监听器参与：此时没有“已落盘”这件事，
        // 不能凭一次返回就写出成功确认。
        if (participated === true && throughSeq >= 0) {
          live.append('session/flushed', {
            sessionId: SessionId(sessionId),
            throughSeq: SessionSeq(throughSeq),
          })
          // 确认记录本身也必须持久化：它回答“已落盘到哪里”，若重启后这段结论
          // 消失，读者就无法核对。再走一次屏障把它写入存储。
          await this.withSettlementDeadline(Promise.resolve(store.flush(live)), sessionId)
        } else if (participated !== true) {
          // 没有任何持久化监听器参与：这一次没有“已落盘”的事实可报告。
          // 不能静默通过——调用方会看到 settled，却找不到落盘证据。
          this.ctx.logger.warn(
            `session "${sessionId}": flush reported no durability participant; `
            + 'no session/flushed record was written',
          )
        }
      }
    })().finally(() => {
      // Only this pass may retire its own entry: a later turn can have
      // installed a newer pass after a running transition.
      if (this.settledDrains.get(agent) === drain) this.settledDrains.delete(agent)
    })
    this.settledDrains.set(agent, drain)
    return drain
  }

  /**
   * Report one session idle only after its queued facts have settled and the
   * session log is durable. The loop itself already stopped, so the status
   * notification still goes out when the barrier fails — suppressing it would
   * hang a client waiting for quiescence — but the failure is logged at error
   * level and is never reported as settled evidence: `cancel` and `shutdown`
   * surface the same rejection to their callers.
   * @param agent - the session's live agent.
   * @param sessionId - the session whose idle transition this reports.
   * @param epoch - status generation captured when the transition arrived.
   */
  private async announceSettledIdle(agent: Agent, sessionId: string, epoch: number): Promise<void> {
    let settlement: SdkSessionSettlement = 'settled'
    try {
      await this.drainSettled(agent, sessionId)
    } catch (error: unknown) {
      settlement = 'failed'
      this.ctx.logger.error(`sdk session idle settlement failed for "${sessionId}": ${String(error)}`)
    }
    // A later transition owns the current status; a duplicate idle is not sent twice.
    if (this.statusEpochs.get(sessionId) !== epoch) return
    if (this.idleAnnounced.has(sessionId)) return
    this.idleAnnounced.add(sessionId)
    this.transport.notify('session.status', { sessionId, status: 'idle', settlement })
  }

  private assertLiveAgent(rec: SessionRecord, sessionId: string): void {
    if (this.ctx.agents.get(rec.handle.agent.id) !== rec.handle.agent) {
      throw new Error(`session agent was disposed outside the server: ${sessionId}`)
    }
  }

  /**
   * Dispose server-owned agents, adapter, and subscriptions to quiescence.
   * The surrounding context remains running.
   * @returns empty JSON-RPC result.
   */
  shutdown(): Promise<Record<string, never>> {
    this.shutdownTask ??= this.performShutdown()
    return this.shutdownTask
  }

  private async performShutdown(): Promise<Record<string, never>> {
    this.shuttingDown = true
    const pendingCreations = [...this.sessionCreations.values()]
    await Promise.allSettled(pendingCreations)
    this.sessionCreations.clear()
    await Promise.allSettled([...this.releaseTasks])
    const records = [...this.sessions.entries()]
    const failures: unknown[] = []
    // Stop each target Agent's own loop first and let it converge. The Agent's
    // Session, the event channel and the dispatch recorder all stay mounted
    // here: work still running at shutdown is cancelled by this step, and the
    // facts it commits on the way out must still reach storage. Disposal later
    // only re-runs an already-idle agent.
    const stops = await Promise.allSettled(records.map(async ([sessionId, rec]) => {
      const agent = rec.handle.agent
      const runtime = agent as Partial<Pick<Agent, 'status' | 'cancel' | 'whenIdle'>>
      if (runtime.status !== 'running' || runtime.cancel === undefined) return
      runtime.cancel({ kind: 'disposed' })
      if (runtime.whenIdle !== undefined) await this.withSettlementDeadline(runtime.whenIdle(), sessionId)
    }))
    failures.push(...rejectedReasons(stops))
    // Now the queues are quiet: drain the recorder's scheduled settlement
    // records and the memory admissions, then flush, still before unloading.
    const drains = await Promise.allSettled(records.map(([sessionId, rec]) =>
      this.drainSettled(rec.handle.agent, sessionId)))
    failures.push(...rejectedReasons(drains))
    this.settledDrains.clear()
    this.dispatchRecorder?.()
    this.dispatchRecorder = undefined
    this.sessions.clear()
    this.historyReplays.clear()
    for (const waiter of this.replayWaiters.splice(0)) {
      waiter.reject(new Error('SDK server is shutting down'))
    }
    this.cancelGenerations.clear()
    while (this.disposers.length > 0) {
      try {
        this.disposers.pop()?.()
      } catch (error) {
        failures.push(error)
      }
    }
    const teardownResults = await Promise.allSettled([
      ...records.map(([, rec]) => Promise.resolve().then(() => rec.handle.dispose())),
      ...(this.llmFiber === undefined ? [] : [Promise.resolve().then(() => this.llmFiber?.dispose())]),
    ])
    this.llmFiber = undefined
    failures.push(...rejectedReasons(teardownResults))
    if (failures.length === 1) throw failures[0]
    if (failures.length > 1) throw new AggregateError(failures, 'SDK server teardown failed')
    return {}
  }

  /**
   * Dispatch one incoming JSON-RPC request to its typed handler. Throws (→ a
   * JSON-RPC error response) on an unknown method.
   * @param method - the JSON-RPC method name.
   * @param params - the raw params object from the wire.
   * @returns the handler's result, to be serialized as the response.
   */
  async handleRequest(method: string, params: Record<string, unknown> | undefined): Promise<unknown> {
    switch (method) {
      case 'initialize':
        return this.initialize(params as unknown as InitializeParams)
      case 'session/prompt':
        if (params !== undefined && ('history' in params || 'messages' in params || 'historyMessages' in params)) {
          throw new TypeError('session/prompt accepts only current input; use debug/session/replay-history for historyMessages')
        }
        return this.prompt(params as unknown as SessionPromptParams)
      case 'session/open-native-history': {
        const unsupported = Object.keys(params ?? {}).filter(key => !NATIVE_HISTORY_FIELDS.has(key))
        if (unsupported.length > 0) throw new TypeError('native history import has unsupported fields')
        return this.openNativeHistory(historyImportParams(params))
      }
      case 'debug/session/replay-history':
        return this.replayHistory(debugHistoryReplayParams(params))
      case 'session/cancel':
        return this.cancel(cancelParams(params))
      case 'session/release':
        return this.release(sessionReleaseParams(params))
      case 'session/dispatches':
        return this.dispatches(dispatchesParams(params))
      case 'session/request-view':
        return this.requestView(requestViewParams(params))
      case 'shutdown':
        return this.shutdown()
      default:
        throw new Error(`unknown APUS Reflex Harness SDK runtime method: ${method}`)
    }
  }

  private async getOrCreateSession(params: SessionOpenParams): Promise<SessionRecord> {
    if (this.shuttingDown) throw new Error('SDK server is shutting down')
    const { sessionId, cwd, agentPreset } = params
    if (agentPreset !== undefined && (typeof agentPreset !== 'string' || agentPreset.trim() === '')) {
      throw new TypeError('session agentPreset must be a nonempty string')
    }
    if (cwd !== undefined && (typeof cwd !== 'string' || !isAbsolute(cwd))) {
      throw new TypeError('session cwd must be an absolute path')
    }
    const { execEndpoint } = params
    if (execEndpoint !== undefined) {
      if (typeof execEndpoint !== 'string' || execEndpoint.trim() === '') {
        throw new TypeError('session execEndpoint must be a nonempty string')
      }
      const parsed = (() => {
        try {
          return new URL(execEndpoint)
        } catch {
          throw new TypeError('session execEndpoint must be an absolute http(s) URL')
        }
      })()
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new TypeError('session execEndpoint must be an absolute http(s) URL')
      }
      if (parsed.username !== '' || parsed.password !== '' || parsed.search !== '' || parsed.hash !== '') {
        throw new TypeError('session execEndpoint must not carry credentials, a query or a fragment')
      }
    }
    const existing = this.sessions.get(sessionId)
    if (existing !== undefined) return this.assertSessionOptions(existing, params)
    const pending = this.sessionCreations.get(sessionId)
    if (pending !== undefined) return this.assertSessionOptions(await pending, params)
    const creation = this.openSession(sessionId, cwd ?? this.cwd, agentPreset, params.historyMessages ?? [])
    this.sessionCreations.set(sessionId, creation)
    void creation.then(
      () => { this.sessionCreations.delete(sessionId) },
      () => { this.sessionCreations.delete(sessionId) },
    )
    return creation
  }

  /**
   * Open one Session by identity: resume the persisted log when it exists on disk, otherwise create it.
   * The in-memory registry above only covers Sessions this process already opened, so a restarted
   * process would otherwise call `create` against a log that is already there and fail.
   * @param sessionId - requested Session identity.
   * @param cwd - directory the Session must own.
   * @param agentPreset - preset to compose the Agent with, when the request names one.
   * @returns the live handle for this identity.
   */
  private openSession(
    sessionId: string, cwd: string, agentPreset: string | undefined,
    history: readonly SessionHistoryMessage[],
  ): Promise<SessionRecord> {
    // Without a query service there is no persisted log to inspect, and creation stays synchronous
    // so concurrent callers coalesce on the same `sessionCreations` entry before any await.
    if (this.ctx.get('sessionQuery') === undefined) return this.createSession(sessionId, cwd, agentPreset, history)
    return this.reopenOrCreate(sessionId, cwd, agentPreset, history)
  }

  private async reopenOrCreate(
    sessionId: string, cwd: string, agentPreset: string | undefined,
    history: readonly SessionHistoryMessage[],
  ): Promise<SessionRecord> {
    const persisted = await this.persistedSession(sessionId)
    if (persisted !== undefined && history.length > 0) {
      throw new Error(`session "${sessionId}" already has history; history import is creation-only`)
    }
    if (persisted === undefined) return this.createSession(sessionId, cwd, agentPreset, history)
    return this.resumeSession(sessionId, persisted.cwd ?? cwd, agentPreset)
  }

  /**
   * Read a Session's persisted header without opening it.
   * @param sessionId - Session identity to look for.
   * @returns the observed header when a log exists, otherwise undefined.
   */
  private async persistedSession(sessionId: string): Promise<{ cwd?: string } | undefined> {
    const query = this.ctx.get('sessionQuery')
    if (query === undefined) return undefined
    try {
      const observation = await query.observeSession(brandString<SessionId>(sessionId))
      await observation.close?.()
      return observation.header
    } catch {
      // No persisted log for this identity; the caller creates it.
      return undefined
    }
  }

  /**
   * Resume a Session whose log already exists, composing the preset the same way creation does.
   * @param sessionId - persisted Session identity.
   * @param cwd - directory the Session owns.
   * @param agentPreset - preset to compose, when the request names one.
   * @returns the resumed handle.
   */
  private async resumeSession(
    sessionId: string, cwd: string, agentPreset: string | undefined,
  ): Promise<SessionRecord> {
    let setup: AgentSetup | undefined
    if (agentPreset !== undefined) {
      const presets = this.ctx.get('agentPresets')
      if (presets === undefined) throw new Error('session agentPreset requires an Agent preset registry')
      setup = async (agentCtx: Context) => { await presets.mount(agentCtx, agentPreset) }
    }
    const handle = await this.ctx.agents.resume({
      resumeSessionId: brandString<SessionId>(sessionId),
      ...setup === undefined ? {} : { setup },
      agentOptions: {
        provider: this.provider,
        model: this.model,
        ...this.reasoningEffort === undefined ? {} : { reasoningEffort: this.reasoningEffort },
        ...this.maxTokens === undefined ? {} : { maxTokens: this.maxTokens },
      },
    })
    const rec: SessionRecord = { handle, cwd, agentPreset }
    this.sessions.set(sessionId, rec)
    return rec
  }

  private assertSessionOptions(record: SessionRecord, params: SessionOpenParams): SessionRecord {
    if (params.historyMessages !== undefined && params.historyMessages.length > 0) {
      throw new Error(`session "${params.sessionId}" already exists; history import is creation-only`)
    }
    if (params.cwd !== undefined && params.cwd !== record.cwd) {
      throw new Error(`session "${params.sessionId}" already uses cwd "${record.cwd}"`)
    }
    if (params.agentPreset !== undefined && params.agentPreset !== record.agentPreset) {
      throw new Error(`session "${params.sessionId}" already uses preset "${record.agentPreset ?? ''}"`)
    }
    return record
  }

  private async createSession(
    sessionId: string, cwd: string, agentPreset: string | undefined,
    history: readonly SessionHistoryMessage[] = [],
  ): Promise<SessionRecord> {
    let setup: AgentSetup | undefined
    if (agentPreset !== undefined) {
      const presets = this.ctx.get('agentPresets')
      if (presets === undefined) throw new Error('session agentPreset requires an Agent preset registry')
      setup = async (agentCtx: Context) => { await presets.mount(agentCtx, agentPreset) }
    }
    const memory = this.ctx.get('continuumMemory') as HistoryContinuumMemory | undefined
    const started = history.length > 0 && process.env.DSH_HISTORY_DIAGNOSTICS === '1'
      ? performance.now() : undefined
    let seedEvents = 0
    let publishedEvents = 0
    const sample = started === undefined ? undefined : (phase: string): void => {
      const { heapUsed, heapTotal, external, rss } = process.memoryUsage()
      process.stderr.write(`DSH_HISTORY_DIAG_NODE ${JSON.stringify({
        phase, elapsedMs: Math.round(performance.now() - started), historyMessages: history.length,
        seedEvents, publishedEvents, heapUsed, heapTotal, external, rss,
      })}\n`)
    }
    sample?.('seed_start')
    const seed = history.length === 0 ? undefined : buildHistorySeed(history)
    seedEvents = seed?.length ?? 0
    sample?.('seed_end')
    const handle = await this.ctx.agents.create({
      sessionId: brandString<SessionId>(sessionId),
      meta: { cwd, ...agentPreset === undefined ? {} : { agentPreset } },
      ...seed === undefined ? {} : { seed },
      ...setup === undefined ? {} : { setup },
      agentOptions: {
        provider: this.provider,
        model: this.model,
        ...this.reasoningEffort === undefined ? {} : { reasoningEffort: this.reasoningEffort },
        ...this.maxTokens === undefined ? {} : { maxTokens: this.maxTokens },
      },
    })
    sample?.('agent_create_end')
    try {
      // Constructor seeds do not emit session/event. Republish their durable
      // facts for the observation stream before replay creates any memory facts;
      // direct transport notification deliberately does not run live listeners.
      for (const event of seed ?? []) {
        this.transport.notify('session.event', {
          sessionId: String(handle.agent.session.id), event, sourcePhase: 'history_replay',
        })
        if (sample !== undefined && ++publishedEvents % 2048 === 0) sample('publish_progress')
      }
      sample?.('publish_end')
      if (history.length > 0 && memory) {
        sample?.('admission_start')
        await memory.admitReplayedHistory(handle.agent)
        sample?.('admission_end')
      }
    } catch (error) {
      sample?.('replay_failed')
      await handle.dispose()
      throw error
    }
    const rec: SessionRecord = { handle, cwd, agentPreset }
    this.sessions.set(sessionId, rec)
    return rec
  }

  private hasAdapterFor(provider: string): boolean {
    return this.ctx.get('llm')?.listProviders().some(entry => entry.id === provider) ?? false
  }
}

/** Rejection reasons of settled results, in order; fulfilled entries contribute nothing. */
function rejectedReasons(results: PromiseSettledResult<unknown>[]): unknown[] {
  return results
    .filter((result): result is PromiseRejectedResult => result.status === 'rejected')
    .map(result => result.reason as unknown)
}

/**
 * Classify a request-view failure for the wire. Known refusals keep their
 * machine code; an uninterpretable prefix becomes an explicit unsupported
 * projection rather than a generic error. The transport forwards `data`.
 * @param error - the failure raised while rebuilding a request view.
 * @returns the typed refusal payload carried in the JSON-RPC error data.
 */
function refusalOf(error: unknown): SdkRequestViewRefusal {
  if (error instanceof RequestViewError) {
    return { code: error.code, message: error.message }
  }
  if (error instanceof RequestViewUnsupportedError) {
    return { code: 'UNSUPPORTED_PROJECTION', message: error.message }
  }
  throw error
}
