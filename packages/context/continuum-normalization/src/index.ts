/** Run Continuum's Python text ranking worker with one bounded request at a time. */
import { Context, Service } from '@deepseek-ai/cordis'
import type {
  ContinuumHybridTextRanker, ContinuumTextRanker, L1RankedRecord,
} from '@deepseek-ai/dsh-continuum/src/l1.ts'
import type {
  CandidateGroups, DocumentContribution, FusedRecord, FusionResult, HybridDraft, HybridRankingLimits,
  RankedRoute, RankedRouteRow, RecordKey, RouteBudgetDrop, RouteId, SnapshotSelector,
  SourceSpan, UnrankedRecord, UnsettledRange, WindowOrder,
} from '@deepseek-ai/dsh-continuum/src/bm25-types.ts'
import type { MemoryRecord } from '@deepseek-ai/dsh-continuum/src/records.ts'
import { JsonRpcLineTransport } from '@deepseek-ai/dsh-sdk-protocol'
import type { SubprocessHandle } from '@deepseek-ai/dsh-subprocess'
import { LocalSubprocessRuntime } from '@deepseek-ai/dsh-subprocess-local'
import z from '@deepseek-ai/schemastery'
import { tmpdir } from 'node:os'

/** Deployment settings for a trusted Python interpreter with the worker package installed. */
export interface Config {
  /** Python executable that imports the installed Continuum worker in isolated mode. */
  readonly python: string
  /** Complete request and response envelope size limit. */
  readonly maxFrameBytes: number
  /** Maximum total query and document windows in one request. */
  readonly maxGrams: number
  /** Maximum time for queuing, starting and using the worker, in milliseconds. */
  readonly timeoutMs: number
  /** Active and waiting requests combined. One preserves immediate rejection while busy. */
  readonly maxPendingRequests?: number
  /** Maximum number of compensation candidates without comparable tags. */
  readonly untaggedLimit: number
}

const timerMax = 2 ** 31 - 1
const Config = z.object({
  python: z.string().default('python3'),
  maxFrameBytes: z.number().step(1).min(1024).default(4 * 1024 * 1024),
  maxGrams: z.number().step(1).min(1).default(250_000),
  timeoutMs: z.number().step(1).min(1).max(timerMax).default(3_000),
  maxPendingRequests: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(1),
  untaggedLimit: z.number().step(1).min(0).default(2),
})

const directOrders = ['2', '3', '4', '5', '6', '7', '8'] as const
const routeIds: readonly RouteId[] = ['metadata', 'l1', ...directOrders]
const unrankedReasons = ['no-window-match', 'no-fusion-contribution', 'budget-excluded', 'unsettled'] as const
const dropReasons = ['route-capacity', 'query-budget', 'source-span-capacity'] as const

interface Worker {
  readonly handle: SubprocessHandle
  readonly peer: JsonRpcLineTransport
}

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function invalid(message: string): Error {
  return new Error(message)
}

/** Decode one record key, rejecting a missing id, non-integer revision or non-object. */
function decodeKey(value: unknown): RecordKey {
  if (!object(value) || typeof value.recordId !== 'string' || value.recordId.length === 0) throw invalid('Invalid Continuum record key')
  if (typeof value.revision !== 'number' || !Number.isSafeInteger(value.revision) || value.revision < 1) throw invalid('Invalid Continuum record revision')
  return { recordId: value.recordId, revision: value.revision }
}

function decodeSpan(value: unknown): SourceSpan {
  if (!object(value) || typeof value.start !== 'number' || !Number.isSafeInteger(value.start) || value.start < 0
    || typeof value.end !== 'number' || !Number.isSafeInteger(value.end) || value.end <= value.start) throw invalid('Invalid Continuum source span')
  return { start: value.start, end: value.end }
}

/** Decode one ranked row shared by a direct route and, on completion, the metadata/L1 route. */
function decodeMatch(value: unknown): RankedRouteRow {
  if (!object(value) || typeof value.score !== 'number' || !Number.isFinite(value.score) || value.score <= 0) throw invalid('Invalid Continuum rank score')
  if (typeof value.rank !== 'number' || !Number.isSafeInteger(value.rank) || value.rank < 1) throw invalid('Invalid Continuum rank')
  if (!Array.isArray(value.matchedTerms) || !value.matchedTerms.every(term => typeof term === 'string' && term.length > 0)) throw invalid('Invalid Continuum matched terms')
  if (!Array.isArray(value.sourceSpans)) throw invalid('Invalid Continuum source spans')
  return {
    key: decodeKey(value.key), score: value.score, rank: value.rank,
    matchedTerms: value.matchedTerms, sourceSpans: value.sourceSpans.map(decodeSpan),
  }
}

/** Decode one route, accepting only a direct window `2..8` or the internal `metadata`/`l1` route. */
function decodeRoute(value: unknown, allowed: readonly RouteId[]): RankedRoute {
  if (!object(value) || typeof value.routeId !== 'string' || !allowed.includes(value.routeId as RouteId)) throw invalid('Invalid Continuum route id')
  if (!Array.isArray(value.rows)) throw invalid('Invalid Continuum route rows')
  return { routeId: value.routeId as RouteId, rows: value.rows.map(decodeMatch) }
}

/** Decode one record without an effective contribution, keeping the worker's reason. */
function decodeUnranked(value: unknown): UnrankedRecord {
  if (!object(value) || typeof value.reason !== 'string' || !unrankedReasons.includes(value.reason as (typeof unrankedReasons)[number])) throw invalid('Invalid Continuum unranked reason')
  return { key: decodeKey(value.key), reason: value.reason as UnrankedRecord['reason'] }
}

function decodeUnexamined(value: unknown): { readonly start: number; readonly end: number; readonly reason: 'max-grams' | 'max-source-spans' | 'max-frame-bytes' } {
  if (!object(value) || typeof value.reason !== 'string') throw invalid('Invalid Continuum unexamined range')
  const reason = value.reason
  if (reason !== 'max-grams' && reason !== 'max-source-spans' && reason !== 'max-frame-bytes') throw invalid('Invalid Continuum unexamined reason')
  return { ...decodeSpan(value), reason }
}

function decodeDrops(value: unknown): readonly RouteBudgetDrop[] {
  if (!Array.isArray(value)) throw invalid('Invalid Continuum budget drops')
  return value.map((drop: unknown) => {
    if (!object(drop) || typeof drop.reason !== 'string' || !dropReasons.includes(drop.reason as (typeof dropReasons)[number])) throw invalid('Invalid Continuum budget drop reason')
    if (drop.routeId !== undefined && !routeIds.includes(drop.routeId as RouteId)) throw invalid('Invalid Continuum budget drop route')
    const decoded: RouteBudgetDrop = {
      ...(drop.routeId === undefined ? {} : { routeId: drop.routeId as RouteId }),
      ...(drop.key === undefined ? {} : { key: decodeKey(drop.key) }),
      reason: drop.reason as RouteBudgetDrop['reason'],
      ...(drop.unread === undefined ? {} : { unread: decodeUnexamined(drop.unread) }),
    }
    return decoded
  })
}

function decodeUnsettled(value: unknown): readonly UnsettledRange[] {
  if (!Array.isArray(value)) throw invalid('Invalid Continuum unsettled ranges')
  return value.map((range: unknown) => {
    if (!object(range) || typeof range.reason !== 'string' || range.reason.length === 0) throw invalid('Invalid Continuum unsettled reason')
    const decoded: UnsettledRange = {
      ...(typeof range.scope === 'string' ? { scope: range.scope } : {}),
      ...(typeof range.sessionId === 'string' ? { sessionId: range.sessionId as NonNullable<UnsettledRange['sessionId']> } : {}),
      ...(typeof range.fromEventSeq === 'number' ? { fromEventSeq: range.fromEventSeq as NonNullable<UnsettledRange['fromEventSeq']> } : {}),
      ...(typeof range.toEventSeq === 'number' ? { toEventSeq: range.toEventSeq as NonNullable<UnsettledRange['toEventSeq']> } : {}),
      reason: range.reason,
    }
    return decoded
  })
}

function decodeSnapshot(value: unknown): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) throw invalid('Invalid Continuum snapshot version')
  return value
}

/** Decode the hybrid draft, including every direct route and the bookkeeping lists. */
function decodeHybridDraft(value: unknown): HybridDraft {
  if (!object(value) || value.version !== 1) throw invalid('Invalid Continuum stored ranking response')
  if (!Array.isArray(value.directRoutes)) throw invalid('Invalid Continuum direct routes')
  const directRoutes = value.directRoutes.map((route: unknown) => decodeRoute(route, directOrders))
  if (new Set(directRoutes.map(route => route.routeId)).size !== directRoutes.length) throw invalid('Duplicate Continuum direct route')
  const metadataRoute = decodeRoute(value.metadataRoute, ['metadata'])
  const l1Route = value.l1Route === undefined ? undefined : decodeRoute(value.l1Route, ['l1'])
  if (!Array.isArray(value.candidateKeys)) throw invalid('Invalid Continuum candidate keys')
  const candidateKeys = value.candidateKeys.map(decodeKey)
  if (!Array.isArray(value.unranked)) throw invalid('Invalid Continuum unranked records')
  return {
    snapshotVersion: decodeSnapshot(value.snapshotVersion),
    directRoutes,
    metadataRoute,
    ...(l1Route === undefined ? {} : { l1Route }),
    candidateKeys,
    unranked: value.unranked.map(decodeUnranked),
    budgetDrops: decodeDrops(value.budgetDrops),
    unsettled: decodeUnsettled(value.unsettled),
  }
}

/** Decode the fusion result, accepting every external route and keeping the worker's unranked reason. */
function decodeFusion(value: unknown): FusionResult {
  if (!object(value) || value.version !== 1 || !Array.isArray(value.fusedCases) || !Array.isArray(value.unranked)) throw invalid('Invalid Continuum fusion response')
  return {
    fusedCases: value.fusedCases.map((row: unknown) => decodeFusedCase(row, routeIds)),
    unranked: value.unranked.map(decodeUnranked),
  }
}

/** Decode one fused case; `allowed` fixes which route contributions the response may carry. */
function decodeFusedCase(value: unknown, allowed: readonly RouteId[]): FusedRecord {
  if (!object(value) || typeof value.recordId !== 'string' || value.recordId.length === 0 || typeof value.revision !== 'number'
    || !Number.isSafeInteger(value.revision) || value.revision < 1 || typeof value.fusedRank !== 'number'
    || !Number.isSafeInteger(value.fusedRank) || value.fusedRank < 1 || typeof value.fusedScore !== 'number'
    || !Number.isFinite(value.fusedScore) || value.fusedScore <= 0 || !object(value.routeContributions)) throw invalid('Invalid Continuum rank row')
  const routeContributions: Partial<Record<RouteId, number>> = {}
  for (const [routeId, contribution] of Object.entries(value.routeContributions)) {
    if (!routeIds.includes(routeId as RouteId) || !allowed.includes(routeId as RouteId) || typeof contribution !== 'number'
      || contribution <= 0 || !Number.isFinite(contribution)) {
      throw invalid('Invalid Continuum rank contribution')
    }
    routeContributions[routeId as RouteId] = contribution
  }
  if (Object.keys(routeContributions).length === 0) throw invalid('Missing Continuum rank contributions')
  const span = value.matchSpan
  const matchSpan = span === undefined ? {} : {
    matchSpan: (() => {
      if (!object(span) || typeof span.start !== 'number' || !Number.isSafeInteger(span.start) || span.start < 0
        || typeof span.end !== 'number' || !Number.isSafeInteger(span.end) || span.end <= span.start) throw invalid('Invalid Continuum match span')
      return { start: span.start, end: span.end }
    })(),
  }
  return {
    recordId: value.recordId, revision: value.revision, fusedRank: value.fusedRank, fusedScore: value.fusedScore,
    routeContributions, ...matchSpan,
  }
}

/** Decode the legacy L1 ranking response, which keeps only the seven-window contributions. */
function decodeRanking(value: unknown): readonly L1RankedRecord[] {
  if (!object(value) || value.version !== 1 || !Array.isArray(value.fusedCases)) throw invalid('Invalid Continuum ranking response')
  return value.fusedCases.map((row: unknown) => {
    const fused = decodeFusedCase(row, directOrders)
    const contributions = fused.routeContributions
    if (fused.matchSpan === undefined || Object.keys(contributions).length === 0
      || Object.keys(contributions).some(routeId => !directOrders.includes(routeId as (typeof directOrders)[number]))) {
      throw invalid('Invalid Continuum rank contribution')
    }
    return { recordId: fused.recordId, revision: fused.revision, fusedRank: fused.fusedRank, fusedScore: fused.fusedScore,
      routeContributions: contributions, matchSpan: fused.matchSpan }
  })
}

function decodeDocumentContribution(value: unknown): DocumentContribution {
  if (!object(value) || typeof value.algorithmVersion !== 'string' || typeof value.unicodeVersion !== 'string'
    || typeof value.regexVersion !== 'string' || !object(value.lengths)) throw invalid('Invalid Continuum document contribution')
  const lengths = {} as Record<WindowOrder, number>
  for (const order of [2, 3, 4, 5, 6, 7, 8] as const) {
    const count = value.lengths[String(order)]
    if (typeof count !== 'number' || !Number.isSafeInteger(count) || count < 0) throw invalid('Invalid Continuum document length')
    lengths[order] = count
  }
  if (!Array.isArray(value.postings) || typeof value.complete !== 'boolean' || !Array.isArray(value.unexamined)) throw invalid('Invalid Continuum document contribution')
  return {
    algorithmVersion: value.algorithmVersion, unicodeVersion: value.unicodeVersion, regexVersion: value.regexVersion,
    lengths,
    postings: value.postings.map((posting: unknown) => {
      if (!object(posting) || typeof posting.order !== 'number' || !(posting.order >= 2 && posting.order <= 8 && Number.isSafeInteger(posting.order))
        || typeof posting.term !== 'string' || posting.term.length === 0 || typeof posting.tf !== 'number'
        || !Number.isSafeInteger(posting.tf) || posting.tf < 1 || !Array.isArray(posting.spans)) throw invalid('Invalid Continuum posting')
      return { order: posting.order as WindowOrder, term: posting.term, tf: posting.tf, spans: posting.spans.map(decodeSpan) }
    }),
    complete: value.complete,
    unexamined: value.unexamined.map(decodeUnexamined),
  }
}

/** Supply opt-in, local text ranking for Continuum recall. */
export default class ContinuumNormalization extends Service implements ContinuumHybridTextRanker {
  static Config = Config
  static inject = ['subprocess']

  readonly untaggedLimit: number
  private worker: Worker | undefined
  private readonly lifetime = new AbortController()
  private readonly waiting = new Set<() => void>()
  private pending = false

  private get disposed(): boolean { return this.lifetime.signal.aborted }

  constructor(ctx: Context, private readonly config: Config) {
    super(ctx, 'continuumTextRanker')
    this.untaggedLimit = config.untaggedLimit
    ctx.effect(() => async () => {
      this.lifetime.abort()
      const worker = this.worker
      if (worker !== undefined) await this.close(worker)
    })
  }

  async rank(input: Parameters<ContinuumTextRanker['rank']>[0], signal: AbortSignal): Promise<readonly L1RankedRecord[]> {
    const value = await this.request('continuum.rank', { ...input, version: 1 }, signal, 'ranking request')
    return decodeRanking(value)
  }

  async indexDocument(record: MemoryRecord, signal: AbortSignal): Promise<DocumentContribution> {
    const value = await this.request('continuum.indexDocument', {
      version: 1, recordId: record.id, revision: record.revision, content: record.content,
    }, signal, 'document indexing request')
    return decodeDocumentContribution(value)
  }

  async rankStored(
    selector: SnapshotSelector,
    query: string,
    candidateGroups: CandidateGroups,
    limits: HybridRankingLimits,
    signal: AbortSignal,
  ): Promise<HybridDraft> {
    const value = await this.request('continuum.rankStored', {
      version: 1, selector, query, candidateGroups, limits,
    }, signal, 'stored ranking request')
    return decodeHybridDraft(value)
  }

  async fuse(
    selector: SnapshotSelector,
    routes: readonly RankedRoute[],
    limits: HybridRankingLimits,
    signal: AbortSignal,
  ): Promise<FusionResult> {
    const value = await this.request('continuum.fuse', { version: 1, selector, routes, limits }, signal, 'fusion request')
    return decodeFusion(value)
  }

  /**
   * Bound one worker request to the shared single-flight slot, timeout and worker lifetime.
   * @param method - worker method name.
   * @param params - request payload already carrying its protocol version.
   * @param signal - caller cancellation; combined with the configured timeout.
   * @param label - phrase used when the caller cancels, so the failure names the abandoned request.
   * @returns the raw decoded response value; the caller validates its fields.
   */
  private async request(method: string, params: object, signal: AbortSignal, label: string): Promise<unknown> {
    signal.throwIfAborted()
    if (this.disposed) throw new Error('Continuum ranker is closed')
    if (this.pending && this.waiting.size + 1 >= (this.config.maxPendingRequests ?? 1)) throw new Error('Continuum ranker is busy')
    if (Buffer.byteLength(JSON.stringify(params), 'utf8') + 256 > this.config.maxFrameBytes) throw new Error('Authorized corpus exceeds the ranking request limit')
    const deadline = AbortSignal.any([signal, AbortSignal.timeout(this.config.timeoutMs), this.lifetime.signal])
    if (this.pending) {
      try {
        await this.waitForSlot(deadline)
      } catch (error: unknown) {
        throw this.classify(error, signal, label)
      }
    }
    this.pending = true
    try {
      deadline.throwIfAborted()
      const runtime = this.ctx.get('subprocess')
      if (!(runtime instanceof LocalSubprocessRuntime)) throw new Error('Continuum ranking requires the local subprocess provider')
      const worker = this.worker ?? await this.start(runtime, deadline)
      deadline.throwIfAborted()
      return await worker.peer.request(method, params, deadline)
    } catch (error: unknown) {
      if (this.worker !== undefined) await this.close(this.worker)
      throw this.classify(error, signal, label)
    } finally {
      const next = this.waiting.values().next()
      if (next.done) this.pending = false
      else next.value()
    }
  }

  /** Transfer the occupied slot directly to the oldest live request. Cancellation never closes another caller's worker. */
  private waitForSlot(deadline: AbortSignal): Promise<void> {
    return new Promise((resolve, reject) => {
      const enter = () => {
        this.waiting.delete(enter)
        deadline.removeEventListener('abort', cancel)
        resolve()
      }
      const cancel = () => {
        this.waiting.delete(enter)
        reject(deadline.reason instanceof Error ? deadline.reason : new Error('Continuum request cancelled while waiting'))
      }
      this.waiting.add(enter)
      deadline.addEventListener('abort', cancel, { once: true })
    })
  }

  /**
   * Preserve why the request ended so cancellation, timeout, worker exit and protocol
   * failures stay distinguishable to the caller.
   * @param error - failure thrown by the transport or decoder.
   * @param signal - caller signal, used to distinguish caller cancellation.
   * @param label - phrase naming the abandoned request.
   * @returns the error to surface.
   */
  private classify(error: unknown, signal: AbortSignal, label: string): unknown {
    if (this.disposed) return new Error(`Continuum ranker was disposed during the ${label}`, { cause: error })
    if (signal.aborted) return new Error(`Continuum ${label} was cancelled`, { cause: signal.reason })
    if (this.timedOut(error)) return new Error(`Continuum ${label} timed out after ${this.config.timeoutMs} ms`, { cause: error })
    if (error instanceof Error && /worker|input closed|transport closed|protocol/i.test(error.message)) {
      return new Error(`Continuum worker exited during the ${label}`, { cause: error })
    }
    return error
  }

  private timedOut(error: unknown): boolean {
    return error instanceof DOMException && error.name === 'TimeoutError'
  }

  private async start(runtime: LocalSubprocessRuntime, signal: AbortSignal): Promise<Worker> {
    const executable = await runtime.resolveExecutable(this.config.python, undefined, signal)
    signal.throwIfAborted()
    if (this.disposed) throw new Error('Continuum ranker is closed')
    const handle = runtime.spawn({
      argv: [executable, '-I', '-B', '-m', 'dsh_continuum_normalization.worker', '--max-frame-bytes', String(this.config.maxFrameBytes),
        '--max-grams', String(this.config.maxGrams)],
      cwd: tmpdir(), stdio: { stdin: 'pipe', stdout: 'pipe', stderr: { maxBytes: 1024 } }, graceMs: 500,
    })
    if (handle.stdout === undefined || handle.stdin === undefined) {
      handle.terminate()
      await handle.done
      throw new Error('Continuum worker has no protocol pipes')
    }
    const peer = new JsonRpcLineTransport(handle.stdout, handle.stdin)
    const worker = { handle, peer }
    this.worker = worker
    peer.start()
    void handle.done.then(() => { this.onExit(worker) }, () => { this.onExit(worker) })
    const info = await peer.request('continuum.normalizerInfo', { version: 1 }, signal)
    if (!object(info) || info.version !== 1) throw new Error('Unsupported Continuum worker protocol')
    return worker
  }

  private onExit(worker: Worker): void {
    worker.peer.close()
    if (this.worker === worker) this.worker = undefined
  }

  private async close(worker: Worker): Promise<void> {
    this.onExit(worker)
    worker.handle.terminate()
    await worker.handle.done.catch((error: unknown) => {
      this.ctx.logger.warn(`Continuum ranking worker closed without an exit result: ${String(error)}`)
    })
  }
}
