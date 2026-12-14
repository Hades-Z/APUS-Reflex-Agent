import { Context, Service, type Volatile } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/cordis-plugin-loader'
import type {} from '@deepseek-ai/dsh-compaction'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createHash, randomUUID } from 'node:crypto'
import { SessionSeq, type Session, type SessionEvent, type SessionId } from '@deepseek-ai/dsh-session'
import z from '@deepseek-ai/schemastery'
import {
  ContinuumMemoryController, resolveContinuumMemorySwitch, type ContinuumMemorySwitch, type MemoryIndexObservation,
} from './policy.ts'
import {
  appendMemoryIndexEvent, appendMemoryRecordEvent, appendMemoryWriteCandidatesEvent, appendMemoryWriteDecision,
  appendMemoryWriteResultEvent, executionSourceScan, foldMemoryRecordEvents, memorySourceText,
  type MemoryAttemptResultFact, type MemoryCandidateResultFact, type MemoryWriteCandidateFact,
  type MemoryRecordRefFact, type MemoryTaxonomyIdentity, type MemoryWriteCandidatesEventData, type MemoryWriteDecisionEventData,
  type MemoryWriteExclusionFact,
  type MemoryWriteOrigin, type MemoryWriteResultEventData, type MemoryWriteTriggerRef, type MemoryWriteWindowFact,
} from './persistence.ts'
import {
  MemoryId as createMemoryId, MemoryRecordStore,
  type MemoryId, type MemoryRecord, type MemorySourceRef, type NewMemoryRecord,
} from './records.ts'
import {
  installContinuumMemoryControllerContext,
  type ContinuumAdmissionCandidate,
  type ContinuumExecutionCandidate,
  type ContinuumAdmittedMemory,
  type ContinuumMemoryContextConfig,
} from './context.ts'
import { ContinuumRequestHistory } from './request-history.ts'
import type { MemoryCandidatePool } from './retrieval.ts'
import { ContinuumL1Index } from './l1.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** Session-backed Continuum memory service and explicit lifecycle API. */
    continuumMemory: ContinuumMemoryService
  }
}

/** Profile settings accepted by direct service consumers before Loader normalization. */
export interface ContinuumConfig extends ContinuumMemoryContextConfig {
  readonly enabled: boolean
  readonly mode: 'off' | 'shadow' | 'active'
  readonly scopes: string[]
  /**
   * `explicit` admits only caller-created records. `user-message` admits every committed human message.
   * `compaction` indexes the human messages a compaction checkpoint replaces, as selected and tagged by the mounted
   * Reflex admitter; without that admitter it neither indexes nor recalls, so the Session behaves as without Continuum.
   */
  readonly admission?: ContinuumAdmissionMode
  /**
   * `off` records no execution facts. `verified` offers the assistant and tool text each closed step produced to the
   * mounted admitter's `judgeExecution`, which decides what becomes a record; without that method nothing is written.
   */
  readonly executionAdmission?: ContinuumExecutionAdmissionMode
  readonly candidatePool?: MemoryCandidatePool
  readonly maxPool?: number
  /** Maximum recent-history tokens retained by the active request-history view. */
  readonly historyRetainTokens?: number
  /** Maximum independent replay judgements in flight; record commits remain ordered. */
  readonly historyReplayConcurrency?: number
  /** Record retrieval audit events; the schema supplies `false` when omitted. */
  readonly trace?: boolean
}

/** Which human messages become memory records without an explicit caller. */
export type ContinuumAdmissionMode = 'explicit' | 'user-message' | 'compaction'

/** Whether closed steps offer their executed facts to the admitter for verification. */
export type ContinuumExecutionAdmissionMode = 'off' | 'verified'

type ContinuumResolvedConfig = Omit<ContinuumConfig, 'enabled' | 'mode'> & {
  readonly enabled: Volatile<boolean>
  readonly mode: Volatile<'off' | 'shadow' | 'active'>
}

interface MemoryProjection {
  readonly controller: ContinuumMemoryController
  readonly store: MemoryRecordStore
  /** L1 index tags by record ID, derived from `continuum/memory-index` events. */
  readonly tags: ContinuumL1Index
}

interface OpenStep {
  readonly turn: number
  readonly step: number
  readonly seq: number
  readonly signal: AbortSignal
}

/** Identifies the historical source range owned by one SDK replay. */
export interface ReplayAdmissionScope {
  readonly replayId: string
  /** The replay intent's sequence; history starts strictly after it. */
  readonly afterSeq: SessionSeq
}

interface ReplayJudgement {
  readonly writeId: string
  readonly sourceScan: ReturnType<typeof executionSourceScan>
  judge?: () => Promise<readonly ContinuumAdmittedMemory[]>
  candidatesPublished?: boolean
  readonly recoveryEvents?: readonly SessionEvent[]
  readonly recoveryWrites?: ReturnType<typeof replayWriteEvidence>
}

interface ReplayStep extends ReplayJudgement {
  readonly opened: OpenStep
  readonly stepEndSeq: number
  readonly candidates: readonly ContinuumExecutionCandidate[]
}

/** Typed schema fields reusable by profile providers with their own defaults. */
export const ContinuumConfigFields = {
  enabled: z.boolean().default(false).volatile(),
  mode: z.union([z.const('off'), z.const('shadow'), z.const('active')]).default('off').volatile(),
  scopes: z.array(z.string()).default([]),
  admission: z.union([z.const('explicit'), z.const('user-message'), z.const('compaction')]).default('explicit'),
  /** Execution-fact admission; `off` writes no judgement and no record. */
  executionAdmission: z.union([z.const('off'), z.const('verified')]).default('off'),
  candidatePool: z.union([z.const('lexical'), z.const('all')]).default('lexical'),
  /** Refuse recall without the selector required by this deployment. */
  requireSelector: z.boolean().default(false),
  maxCandidates: z.number().step(1).min(1).default(8),
  maxExcerptBytes: z.number().step(1).min(1).default(2048),
  maxTotalBytes: z.number().step(1).min(1).default(8192),
  maxPool: z.number().step(1).min(1).default(8),
  /** Independent token budget for recent history in the active request view. */
  historyRetainTokens: z.number().step(1).min(1).default(8192),
  /** Bounded parallelism for independent replay judgements; commits stay in source order. */
  historyReplayConcurrency: z.number().step(1).min(1).default(4),
  /** Record retrieval audit events; configurable independently of the feature switch, never a numeric budget. */
  trace: z.boolean().default(false),
}

/** Schemastery validation for {@link ContinuumConfig}. */
export const ContinuumConfig = z.object(ContinuumConfigFields)

/** Coverage of one bounded historical classification preparation call. */
export interface ContinuumTaxonomyPreparation {
  readonly taxonomy: MemoryTaxonomyIdentity
  readonly eligible: number
  readonly alreadyComplete: number
  readonly completed: number
  readonly missingSource: number
  readonly failed: number
  readonly pending: number
}

/** Public service seam used by profile consumers and tests. */
export interface ContinuumMemoryService {
  /**
   * Return the current switch decision for this profile.
   * @returns The effective feature switch decision.
   */
  state(): ReturnType<ContinuumMemoryController['state']>
  /**
   * Get the controller associated with one Agent, restoring it from Session events once.
   * @param agent - Agent whose Session owns the memory projection.
   * @returns The controller for the Agent's memory projection.
   */
  controller(agent: Agent): ContinuumMemoryController
  /**
   * Settle missing memory admission for recorded history before its current query.
   * @param agent - Agent whose Session contains the recorded turns.
   * @param scope - owner and lower sequence boundary of a resumable replay, if present.
   * @returns a promise that settles after replay admissions have settled.
   */
  admitReplayedHistory(agent: Agent, scope?: ReplayAdmissionScope): Promise<void>
  /**
   * Admit and persist one source-backed record in the Agent's Session.
   * @param agent - Agent whose Session receives the record event.
   * @param record - Source-backed record to admit.
   * @returns The created immutable record.
   */
  create(agent: Agent, record: NewMemoryRecord): MemoryRecord
  /**
   * Supersede and persist one record correction.
   * @param agent - Agent whose Session receives the correction event.
   * @param id - Existing record identifier.
   * @param expectedRevision - Revision observed by the caller.
   * @param replacement - Source-backed successor record.
   * @returns The created successor record.
   */
  supersede(agent: Agent, id: MemoryId, expectedRevision: number, replacement: NewMemoryRecord): MemoryRecord
  /**
   * Deactivate and persist one record.
   * @param agent - Agent whose Session receives the deactivation event.
   * @param id - Existing record identifier.
   * @param expectedRevision - Revision observed by the caller.
   * @returns The deactivated immutable record.
   */
  deactivate(agent: Agent, id: MemoryId, expectedRevision: number): MemoryRecord
  /**
   * Wait for this Agent's queued admissions, without a cross-Session barrier.
   * @param agent - Agent whose queue to drain.
   * @returns a promise that settles when the Agent's current admissions have settled.
   */
  whenSettled(agent: Agent): Promise<void>
  /** Prepare a secondary classification without activating it or changing the source record.
   * @param agent - Agent whose Session owns the records and classifications.
   * @param maxRecords - Maximum original messages to judge in this call.
   * @param signal - Cancellation for preparation and its provider requests.
   * @returns Coverage of current in-scope records, including missing source or incomplete classifications.
   */
  prepareTaxonomy(agent: Agent, maxRecords: number, signal: AbortSignal): Promise<ContinuumTaxonomyPreparation>
}

/**
 * Session-backed Continuum profile service. It owns one projection per Agent,
 * restores that projection from the Agent Session, and installs the explicit
 * same-step consumer when the profile switch resolves to a usable state.
 * Committed live config changes and Jev removal invalidate pending reads;
 * Agent and service disposal invalidate and release their controllers.
 */
export default class ContinuumMemory extends Service implements ContinuumMemoryService {
  static Config = ContinuumConfig

  private readonly config: ContinuumConfig | ContinuumResolvedConfig
  private readonly projections = new Map<Agent, MemoryProjection>()
  private readonly agentsBySession = new Map<SessionId, Agent>()
  /** Compaction admissions in flight, chained per Agent in checkpoint order. */
  private readonly admissions = new Map<Agent, { readonly settled: Promise<void>; readonly abort: AbortController }>()
  /** Sequence of the `step/start` that opened each Agent's current step, and the turn signal that opened it. */
  private readonly openSteps = new Map<Agent, {
    readonly seq: number
    readonly turn: number
    readonly step: number
    readonly signal: AbortSignal
  }>()
  /** Agents whose projection was disposed; their Session may already be detached, so no event may be appended. */
  private readonly disposedAgents = new WeakSet<Agent>()
  /** Cancellation signal of each Agent's current turn, captured at its pre-step. */
  private readonly turnSignals = new WeakMap<Agent, AbortSignal>()

  constructor(ctx: Context, config: ContinuumConfig | ContinuumResolvedConfig) {
    super(ctx, 'continuumMemory')
    this.config = config
    if (ctx.get('requestHistory') === undefined) new ContinuumRequestHistory(ctx, this, config)
    ctx.on('loader/volatile-update', () => { this.synchronizeControllers() })
    ctx.on('internal/service', (name) => {
      if (name === 'jev' || name === 'continuumMemoryAdmitter') this.synchronizeControllers()
    })
    ctx.effect(() => () => {
      for (const { controller } of this.projections.values()) controller.setSwitch({ enabled: false, mode: 'off', reflexMounted: false })
      for (const { abort } of this.admissions.values()) abort.abort()
      this.admissions.clear()
      this.projections.clear()
      this.agentsBySession.clear()
      this.openSteps.clear()
    })
    ctx.inject(['agents'], (ctx) => {
      const principal = { scopes: [...config.scopes] }
      const retrievalConfig = {
        maxCandidates: config.maxCandidates, maxExcerptBytes: config.maxExcerptBytes, maxTotalBytes: config.maxTotalBytes,
        candidatePool: config.candidatePool, maxPool: config.maxPool, admission: config.admission ?? 'explicit',
        trace: config.trace, requireSelector: config.requireSelector,
      }
      installContinuumMemoryControllerContext(ctx, agent => this.reflexReady() ? this.projectionFor(agent, {
        enabled: readSetting(config.enabled), mode: readSetting(config.mode), reflexMounted: ctx.get('jev') !== undefined,
      }).controller : undefined, () => principal, retrievalConfig, () => ctx.get('continuumMemorySelector'),
      agent => this.admissions.get(agent)?.settled, (agent, id, revision, taxonomy) => {
        const entry = this.projections.get(agent)?.tags.lookup(id, revision, taxonomy)
        if (entry === undefined) return { tags: [] }
        return { tags: entry.tags, ...(entry.taxonomy === undefined ? {} : { taxonomy: entry.taxonomy }) }
      }, (agent, categories) => this.projections.get(agent)?.tags.ids(categories))
    })
    ctx.on('agent/created', ({ agent }) => { this.agentsBySession.set(agent.session.id, agent) })
    ctx.on('agent/pre-step', ({ agent, signal }, next) => {
      // The turn signal outlives this pre-step; a step it opens is cancelled with the same signal.
      this.turnSignals.set(agent, signal)
      return next()
    })
    ctx.on('agent/disposed', ({ agent }) => {
      this.projections.get(agent)?.controller.setSwitch({ enabled: false, mode: 'off', reflexMounted: false })
      this.projections.delete(agent)
      this.admissions.get(agent)?.abort.abort()
      this.admissions.delete(agent)
      this.openSteps.delete(agent)
      this.agentsBySession.delete(agent.session.id)
      this.disposedAgents.add(agent)
    })
    ctx.on('session/event', (session, event) => {
      if (event.type === 'compaction/summary') {
        this.admitCompacted(session, event)
        return
      }
      if (event.type === 'step/start' || event.type === 'step/end') {
        this.observeStep(session, event)
        return
      }
      if (event.type !== 'user/message') return
      // Session rejects re-entrant append calls while publishing this event;
      // defer admission until the source append has completed.
      queueMicrotask(() => {
        try {
          this.admitUserMessage(session, event, undefined, undefined, (agent, classify) => this.queueUserClassification(agent, classify))
        } catch (error: unknown) {
          this.ctx.logger.warn(`continuum memory admission failed: ${String(error)}`)
        }
      })
    })
    ctx.on('agent/turn-stopping', async ({ agent, signal }) => {
      // The turn's own boundary cancels the wait, so a pending judgement cannot delay a cancelled turn.
      await settledOrAborted(this.whenSettled(agent), signal)
    })
  }

  state(): ReturnType<ContinuumMemoryController['state']> {
    return resolveContinuumMemorySwitch(this.switchConfig())
  }

  /** @returns The effective switch and the admission and history settings used by this plugin. */
  runtimeConfiguration() {
    const { enabled, mode } = this.state()
    return {
      enabled, mode,
      admission: this.config.admission ?? 'explicit',
      executionAdmission: this.config.executionAdmission ?? 'off',
      historyRetainTokens: this.config.historyRetainTokens ?? null,
    }
  }

  controller(agent: Agent): ContinuumMemoryController {
    return this.projectionFor(agent, this.switchConfig()).controller
  }

  async admitReplayedHistory(agent: Agent, scope?: ReplayAdmissionScope): Promise<void> {
    const previous = this.admissions.get(agent)
    const abort = previous?.abort ?? new AbortController()
    const settled = Promise.resolve(previous?.settled).then(() => this.replayHistory(agent, abort.signal, scope))
    this.admissions.set(agent, { settled, abort })
    await settled
  }

  private async replayHistory(agent: Agent, signal: AbortSignal, scope?: ReplayAdmissionScope): Promise<void> {
    const session = agent.session
    // Constructor seeds do not publish session/event. Replay their source facts
    // through the same admission methods used by live events, before the current
    // query is delivered; memory events appended during replay are not sources.
    // oxlint-disable-next-line typescript/no-deprecated -- Replay reads the newly created Agent's durable seed.
    const log = session.snapshotEvents()
    const sources = scope === undefined ? log : log.filter(event => event.seq > scope.afterSeq)
    const writes = replayWriteEvidence(session.id, sources)
    const started = process.env.DSH_HISTORY_DIAGNOSTICS === '1' ? performance.now() : undefined
    const sample = started === undefined ? undefined : (phase: string, processed: number, total: number): void => {
      const { heapUsed, heapTotal, external, rss } = process.memoryUsage()
      process.stderr.write(`DSH_HISTORY_DIAG_ADMISSION ${JSON.stringify({
        phase, processed, total, elapsedMs: Math.round(performance.now() - started), heapUsed, heapTotal, external, rss,
      })}\n`)
    }
    sample?.('user_messages_start', 0, sources.length)
    let users = 0
    for (const event of writes.userSources) {
      const prior = writes.userMessages.get(event.seq)
      try {
        if (prior !== undefined && replayWriteComplete(prior, writes.results)) {
          this.resumeSettledIndexes(agent, prior, writes)
          continue
        }
        this.admitUserMessage(session, event, prior?.writeId ?? replayWriteId(scope, event.seq), writes)
      } catch (error: unknown) {
        this.ctx.logger.warn(`continuum replay admission failed: ${String(error)}`)
      }
      if (sample !== undefined && ++users % 256 === 0) sample('user_messages_progress', users, sources.length)
    }
    sample?.('user_messages_end', users, sources.length)
    await this.replayExecutionFacts(agent, sources, signal, sample, writes, scope)
  }

  private async replayExecutionFacts(
    agent: Agent,
    sources: readonly SessionEvent[],
    signal: AbortSignal,
    sample: ((phase: string, processed: number, total: number) => void) | undefined,
    writes: ReturnType<typeof replayWriteEvidence>,
    replayScope?: ReplayAdmissionScope,
  ): Promise<void> {
    if ((this.config.executionAdmission ?? 'off') !== 'verified' || !this.state().enabled) return
    sample?.('execution_scan_start', 0, sources.length)
    const scope = this.config.scopes[0]
    const admitter = this.ctx.get('continuumMemoryAdmitter')
    const judgeExecution = admitter?.judgeExecution?.bind(admitter)
    const limit = this.config.historyReplayConcurrency ?? 4
    const steps: ReplayStep[] = []
    let scannedSteps = 0
    let candidatesPublished = 0
    let judgedSteps = 0
    let committedSteps = 0
    let windowNumber = 0
    let firstStepReadyAt = 0
    const settleWindow = async (): Promise<void> => {
      let judgementsStarted = 0
      let judgementsRejected = 0
      let judgementsCancelled = 0
      let dispatchAt = 0
      if (scope !== undefined && judgeExecution !== undefined) {
        const eligible = steps.filter(step => !signal.aborted && !step.opened.signal.aborted && step.candidates.length > 0)
        // Each candidate fact must precede its own prepared and settled receipts.
        for (const step of eligible) {
          if (step.candidatesPublished) continue
          const session = agent.session
          const triggerRef: MemoryWriteTriggerRef = {
            sessionId: session.id, eventSeq: SessionSeq(step.stepEndSeq), eventType: 'step/end',
          }
          const window: MemoryWriteWindowFact = {
            kind: 'execution', stepStartSeq: SessionSeq(step.opened.seq), stepEndSeq: SessionSeq(step.stepEndSeq),
          }
          step.candidatesPublished = this.writeExecutionCandidates(
            agent, session, step.writeId, triggerRef, window, 'candidates_ready', undefined,
            executionCandidateFacts(session, step.candidates), [], step.sourceScan,
          )
          if (++candidatesPublished % 256 === 0) sample?.('execution_candidates_progress', candidatesPublished, scannedSteps)
        }
        if (sample !== undefined) dispatchAt = performance.now()
        await Promise.all(eligible.map(async (step) => {
          if (signal.aborted || step.opened.signal.aborted) return
          const resumed = this.indexOnlyJudgement(agent, step)
          if (resumed !== undefined) {
            step.judge = () => Promise.resolve(resumed)
            return
          }
          judgementsStarted += 1
          try {
            const judged = await judgeExecution(agent, {
              candidates: step.candidates,
              isCurrent: () => !signal.aborted && !step.opened.signal.aborted
                && !this.disposedAgents.has(agent) && this.state().enabled,
              writeId: step.writeId,
              ...(step.recoveryEvents === undefined ? {} : { recoveryEvents: step.recoveryEvents }),
            }, signal)
            step.judge = () => Promise.resolve(judged)
          } catch (error: unknown) {
            if (signal.aborted || step.opened.signal.aborted) judgementsCancelled += 1
            else judgementsRejected += 1
            step.judge = () => Promise.reject(error instanceof Error ? error : new Error(String(error)))
          }
          if (++judgedSteps % 256 === 0) sample?.('execution_judges_progress', judgedSteps, scannedSteps)
        }))
      }
      const commitAt = sample === undefined ? 0 : performance.now()
      // A later window cannot prepare or judge until this one has committed in source order.
      for (const step of steps) {
        await this.admitStepFacts(agent, step.opened, step.stepEndSeq, scope, signal, step)
        if (++committedSteps % 256 === 0) sample?.('execution_commit_progress', committedSteps, scannedSteps)
      }
      if (sample !== undefined) {
        process.stderr.write(`DSH_HISTORY_DIAG_WINDOW ${JSON.stringify({
          window: ++windowNumber, steps: steps.length, judgementsStarted, judgementsRejected, judgementsCancelled,
          preDispatchMs: judgementsStarted === 0 ? 0 : Math.round(dispatchAt - firstStepReadyAt),
          admitterMs: judgementsStarted === 0 ? 0 : Math.round(commitAt - dispatchAt),
          commitMs: Math.round(performance.now() - commitAt),
        })}\n`)
      }
      steps.length = 0
    }

    let opened: OpenStep | undefined
    let sourceStart = 0
    for (const [sourceIndex, event] of sources.entries()) {
      if (signal.aborted) break
      if (event.type === 'step/start') {
        sourceStart = sourceIndex
        opened = {
          seq: Number(event.seq), turn: event.data.turn, step: event.data.step,
          signal: this.turnSignals.get(agent) ?? new AbortController().signal,
        }
        continue
      }
      if (event.type !== 'step/end' || opened === undefined) continue
      const stepEndSeq = Number(event.seq)
      const prior = writes.execution.get(event.seq)
      if (prior !== undefined && replayWriteComplete(prior, writes.results)) {
        this.resumeSettledIndexes(agent, prior, writes)
        opened = undefined
        continue
      }
      const sourceScan = executionSourceScan(sources.slice(sourceStart, sourceIndex + 1), opened.seq, stepEndSeq)
      if (steps.length === 0 && sample !== undefined) firstStepReadyAt = performance.now()
      steps.push({
        opened, stepEndSeq, writeId: prior?.writeId ?? replayWriteId(replayScope, event.seq) ?? randomUUID(),
        sourceScan, candidates: sourceScan.candidates,
        ...(prior?.status === 'candidates_ready' ? { candidatesPublished: true, recoveryEvents: sources, recoveryWrites: writes } : {}),
      })
      opened = undefined
      if (++scannedSteps % 256 === 0) sample?.('execution_scan_progress', scannedSteps, sources.length)
      if (steps.length === limit) await settleWindow()
    }
    if (steps.length > 0 && !signal.aborted) await settleWindow()
    sample?.('execution_scan_end', scannedSteps, sources.length)
    sample?.('execution_candidates_end', candidatesPublished, scannedSteps)
    sample?.('execution_judges_end', judgedSteps, scannedSteps)
    sample?.('execution_commit_end', committedSteps, scannedSteps)
  }

  create(agent: Agent, record: NewMemoryRecord): MemoryRecord {
    // A caller-owned transition is its own trigger: no automatic entry, and no candidate or result event to write.
    const attempt = this.createAttempt(agent, record, { writeId: randomUUID(), origin: 'explicit', attemptId: randomUUID() })
    return attempt.created
  }

  supersede(agent: Agent, id: MemoryId, expectedRevision: number, replacement: NewMemoryRecord): MemoryRecord {
    const store = this.storeFor(agent)
    const previous = store.get(id)
    const next = store.supersede(id, expectedRevision, replacement)
    appendMemoryRecordEvent(agent.session, 'supersede', next, previous)
    this.controller(agent).supersede(next)
    return next
  }

  deactivate(agent: Agent, id: MemoryId, expectedRevision: number): MemoryRecord {
    const previous = this.storeFor(agent).get(id)
    const next = this.controller(agent).deactivate(id, expectedRevision)
    appendMemoryRecordEvent(agent.session, 'deactivate', next, previous)
    return next
  }

  whenSettled(agent: Agent): Promise<void> {
    return this.admissions.get(agent)?.settled ?? Promise.resolve()
  }

  async prepareTaxonomy(agent: Agent, maxRecords: number, signal: AbortSignal): Promise<ContinuumTaxonomyPreparation> {
    if (!Number.isSafeInteger(maxRecords) || maxRecords < 1) throw new RangeError('maxRecords must be a positive integer')
    signal.throwIfAborted()
    const previous = this.admissions.get(agent)
    const abort = previous?.abort ?? new AbortController()
    const operation = AbortSignal.any([signal, abort.signal])
    const done = Promise.resolve(previous?.settled).then(() => this.prepareHistoricalMessages(agent, maxRecords, operation))
    this.admissions.set(agent, { abort, settled: done.then(() => undefined, () => undefined) })
    return done
  }

  private async prepareHistoricalMessages(agent: Agent, maxRecords: number, signal: AbortSignal): Promise<ContinuumTaxonomyPreparation> {
    signal.throwIfAborted()
    const admitter = this.ctx.get('continuumMemoryAdmitter')
    const taxonomy = admitter?.preparationTaxonomy?.()
    if (admitter === undefined || taxonomy === undefined || admitter.prepareStoredMessage === undefined) {
      throw new Error('Continuum has no prepared taxonomy configured')
    }
    const projection = this.projectionFor(agent, this.switchConfig())
    const ticket = projection.controller.beginRead({ scopes: this.config.scopes })
    const records = ticket === undefined ? undefined : projection.controller.authorizedCorpus(ticket)
    if (ticket === undefined || records === undefined || this.disposedAgents.has(agent)) throw new Error('Continuum memory is not available')
    const session = agent.session
    const sources = new Map(session.snapshotEvents().map(event => [event.seq, event]))
    const result = { taxonomy, eligible: records.length, alreadyComplete: 0, completed: 0, missingSource: 0, failed: 0, pending: 0 }
    let attempted = 0
    for (const record of records.toReversed()) {
      signal.throwIfAborted()
      if (!projection.controller.isCurrent(ticket) || this.ctx.get('continuumMemoryAdmitter') !== admitter) {
        throw new Error('Continuum preparation lost its current taxonomy or read authorization')
      }
      const known = projection.tags.lookup(record.id, record.revision, taxonomy)?.taxonomy
      if (known?.version === taxonomy.version && known.sha256 === taxonomy.sha256) { result.alreadyComplete += 1; continue }
      const source = record.sourceRefs.find((ref) => {
        if (ref.sessionId !== session.id) return false
        const event = sources.get(ref.eventSeq)
        return event?.type === 'user/message' && event.data.source.kind === 'user' && memorySourceText(event) === record.content
      })
      if (source === undefined) { result.missingSource += 1; continue }
      if (attempted >= maxRecords) { result.pending += 1; continue }
      attempted += 1
      const isCurrent = (): boolean => !signal.aborted && projection.controller.isCurrent(ticket)
        && this.ctx.get('continuumMemoryAdmitter') === admitter && projection.store.get(record.id) === record
      try {
        const writeId = randomUUID()
        const classified = await admitter.prepareStoredMessage(agent, { id: record.id, content: record.content }, writeId, isCurrent, signal)
        signal.throwIfAborted()
        if (!isCurrent() || classified?.id !== record.id || classified.taxonomy?.version !== taxonomy.version
          || classified.taxonomy.sha256 !== taxonomy.sha256) { result.failed += 1; continue }
        const event = appendMemoryIndexEvent(session, { id: record.id, scope: record.scope, source, ...indexClassification(record, classified) },
          { source: 'user-message', tagSource: 'reflex' })
        projection.tags.add(event.data.entry)
        result.completed += 1
      } catch (error: unknown) {
        signal.throwIfAborted()
        result.failed += 1
        this.ctx.logger.warn(`Continuum taxonomy preparation failed: ${errorMessage(error)}`)
      }
    }
    return result
  }

  private synchronizeControllers(): void {
    const switchConfig = this.switchConfig()
    for (const { controller } of this.projections.values()) controller.setSwitch(switchConfig)
  }

  private switchConfig(): ContinuumMemorySwitch {
    return { enabled: readSetting(this.config.enabled), mode: readSetting(this.config.mode), reflexMounted: this.ctx.get('jev') !== undefined }
  }

  /**
   * One real create attempt: store mutation, record event, lexical index observation. Each stage keeps its own result
   * because they are not atomic — a later failure does not undo an earlier success.
   * @param agent - Agent whose Session receives the record and index events.
   * @param record - proposed record fields from the source-backed caller.
   * @param attribution - the write trigger and attempt this call belongs to.
   * @returns the created record, the append/index evidence, and any stage failure.
   */
  private createAttempt(
    agent: Agent,
    record: NewMemoryRecord,
    attribution: { readonly writeId: string; readonly origin: MemoryWriteOrigin; readonly attemptId: string },
  ): MemoryCreateAttempt {
    const store = this.storeFor(agent)
    const created = store.create(record)
    let recordEvent: SessionEvent<'continuum/memory-record'> | undefined
    try {
      recordEvent = appendMemoryRecordEvent(agent.session, 'create', created, undefined, attribution)
    } catch (error: unknown) {
      // The store already holds the record; returning here would hide that partial success.
      this.ctx.logger.warn(`continuum memory record event was not recorded: ${errorMessage(error)}`)
      return {
        created,
        attempt: {
          attemptId: attribution.attemptId, proposedRecordId: String(created.id), origin: attribution.origin,
          storeStatus: 'created', appendStatus: 'rejected', indexStatus: 'not_attempted', l1Status: 'unverifiable',
          failure: { stage: 'append', message: errorMessage(error) },
        },
        indexEvents: [],
      }
    }
    let observed: MemoryIndexObservation = []
    let indexStatus: MemoryAttemptResultFact['indexStatus'] = 'observed'
    let failure: MemoryAttemptResultFact['failure']
    try {
      observed = this.controller(agent).observe(created, agent.session, attribution)
    } catch (error: unknown) {
      // The record and its log event already exist; the derived index did not observe this snapshot.
      indexStatus = 'unverifiable'
      failure = { stage: 'index', message: errorMessage(error) }
      this.ctx.logger.warn(`continuum memory index observation failed: ${errorMessage(error)}`)
    }
    return {
      created,
      attempt: {
        attemptId: attribution.attemptId, proposedRecordId: String(created.id), origin: attribution.origin,
        storeStatus: 'created', appendStatus: 'accepted', indexStatus, l1Status: 'unverifiable',
        recordEventRef: { sessionId: agent.session.id, seq: recordEvent.seq },
        ...(failure === undefined ? {} : { failure }),
      },
      // A cold-start `full` report describes the construction-time snapshot, not this record; it stays in the log
      // but is not attributed to this attempt.
      indexEvents: observed.filter(event => event.type !== 'continuum/memory-index-rebuilt' || event.data.scope !== 'full'),
    }
  }

  private storeFor(agent: Agent): MemoryRecordStore {
    return this.projectionFor(agent, this.switchConfig()).store
  }

  private projectionFor(agent: Agent, switchConfig: ContinuumMemorySwitch): MemoryProjection {
    const existing = this.projections.get(agent)
    if (existing !== undefined) {
      existing.controller.setSwitch(switchConfig)
      return existing
    }
    const tags = new ContinuumL1Index()
    // oxlint-disable-next-line typescript/no-deprecated -- Existing Session history read; migration deferred.
    const store = foldMemoryRecordEvents(
      agent.session.snapshotEvents(), new MemoryRecordStore(), undefined, agent.session.id, entry => tags.add(entry),
    )
    const controller = new ContinuumMemoryController(store, switchConfig)
    const projection = { controller, store, tags }
    this.projections.set(agent, projection)
    return projection
  }

  /**
   * Queue admission of the human messages one committed checkpoint replaced. The queue entry is registered before
   * this event's publication returns, so a read that follows the compaction waits for its records.
   */
  private admitCompacted(session: Session, event: SessionEvent<'compaction/summary'>): void {
    if (this.config.admission !== 'compaction' || !this.state().enabled || !this.reflexReady()) return
    const agent = this.agentsBySession.get(session.id) ?? this.ctx.get('agents')?.currentInitiator()
    const scope = this.config.scopes[0]
    if (agent === undefined || agent.session.id !== session.id || scope === undefined) return
    const previous = this.admissions.get(agent)
    const abort = previous?.abort ?? new AbortController()
    const settled = (previous?.settled ?? Promise.resolve()).then(async () => {
      // Session rejects re-entrant append calls while publishing this event.
      await Promise.resolve()
      await this.admitCandidates(agent, event, scope, abort.signal)
    }).catch((error: unknown) => {
      if (!abort.signal.aborted) this.ctx.logger.warn(`continuum compaction admission failed: ${String(error)}`)
    })
    this.admissions.set(agent, { settled, abort })
  }

  private async admitCandidates(agent: Agent, event: SessionEvent<'compaction/summary'>, scope: string, signal: AbortSignal): Promise<void> {
    const session: Session = agent.session
    const writeId = randomUUID()
    const triggerRef: MemoryWriteTriggerRef = { sessionId: session.id, eventSeq: event.seq, eventType: 'compaction/summary' }
    const window: MemoryWriteWindowFact = {
      kind: 'compaction', summarySeq: event.seq, shadowedSeqs: [...event.data.shadowedSeqs],
    }
    const shadowed = new Set<number>(event.data.shadowedSeqs)
    const projection = this.projectionFor(agent, this.switchConfig())
    const store = projection.store
    // oxlint-disable-next-line typescript/no-deprecated -- Existing Session history read; migration deferred.
    const sourceEvents = session.snapshotEvents().filter(source => shadowed.has(source.seq))
    const candidates: (ContinuumAdmissionCandidate & { readonly seq: SessionEvent['seq'] })[] = []
    const exclusions: MemoryWriteExclusionFact[] = []
    for (const source of sourceEvents) {
      const content = memorySourceText(source)
      const id = `${String(session.id)}:${String(source.seq)}`
      if (content.length === 0) { exclusions.push({ sourceRefs: [sourceRefOf(session.id, source.seq)], reason: 'not-human-text' }); continue }
      if (store.get(createMemoryId(id)) !== undefined) {
        exclusions.push({ sourceRefs: [sourceRefOf(session.id, source.seq)], reason: 'existing-record' }); continue
      }
      candidates.push({ id, content, seq: source.seq })
    }
    const offered: MemoryWriteCandidateFact[] = candidates.map(candidate => ({
      candidateId: candidate.id,
      sourceRefs: [sourceRefOf(session.id, candidate.seq)],
      normalization: { textBlocksOnly: true, joinSeparator: '\n', trim: true, sourceChars: candidate.content.length, candidateChars: candidate.content.length, truncated: false },
      targetRecordId: candidate.id,
    }))
    appendMemoryWriteCandidatesEvent(session, {
      version: 1, writeId, origin: 'compaction',
      status: candidates.length === 0 ? 'skipped' : 'candidates_ready',
      ...(candidates.length === 0 ? { reason: 'no-candidates' } : {}),
      triggerRef, window, candidates: offered, exclusions,
      coverage: { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
    }, warn(this.ctx))
    if (candidates.length === 0) {
      // The exclusions live on the candidates event; this result states that no attempt followed them.
      appendMemoryWriteResultEvent(session, writeResultOf(writeId, 'compaction', triggerRef, offered, [], [], [], [], []), warn(this.ctx))
      return
    }
    const judged = await this.admitted(agent, candidates, signal, writeId)
    const admitted = new Map(judged.admitted.map(memory => [memory.id, memory]))
    if (!this.state().enabled) {
      appendMemoryWriteResultEvent(session, writeResultOf(writeId, 'compaction', triggerRef, offered, [], [], [], [], ['consumer disabled before any record was written']), warn(this.ctx))
      return
    }
    const candidateResults: MemoryCandidateResultFact[] = []
    const attemptResults: MemoryAttemptResultFact[] = []
    const recordEventRefs: { sessionId: SessionId; seq: SessionSeq }[] = []
    const indexEventRefs: { sessionId: SessionId; seq: SessionSeq; kind: 'l1' | 'lexical' }[] = []
    for (const candidate of candidates) {
      const id = createMemoryId(candidate.id)
      const classification = admitted.get(candidate.id)
      if (classification === undefined) { candidateResults.push({ candidateId: candidate.id, status: 'rejected', reason: 'not-admitted' }); continue }
      if (store.get(id) !== undefined) { candidateResults.push({ candidateId: candidate.id, status: 'already_exists', reason: 'existing-record' }); continue }
      const source = { sessionId: session.id, eventSeq: candidate.seq }
      const attemptId = randomUUID()
      let attempt: MemoryCreateAttempt
      try {
        attempt = this.createAttempt(agent, { id, kind: 'fact', scope, content: candidate.content, sourceRefs: [source] }, { writeId, origin: 'compaction', attemptId })
      } catch (error: unknown) {
        // Storing one record can fail on its own. Letting it escape would abandon
        // the whole batch after its candidates were already logged, leaving a
        // write that says what it meant to do and never what happened.
        this.ctx.logger.warn(`continuum compaction record was not written: ${errorMessage(error)}`)
        candidateResults.push({ candidateId: candidate.id, status: 'failed', reason: 'store-rejected', attemptId })
        attemptResults.push({
          attemptId, proposedRecordId: String(id), candidateId: candidate.id, origin: 'compaction',
          storeStatus: 'rejected', appendStatus: 'unverifiable', indexStatus: 'not_attempted', l1Status: 'not_applicable',
          failure: { stage: 'store', message: errorMessage(error) },
        })
        continue
      }
      recordEventRefs.push(...(attempt.attempt.recordEventRef === undefined ? [] : [attempt.attempt.recordEventRef]))
      indexEventRefs.push(...attempt.indexEvents.map(event => indexRef(agent.session.id, event)))
      // The L1 entry is appended after the attempt, so its own outcome settles the candidate and the L1 status.
      let candidateResult: MemoryCandidateResultFact
      let l1Status: MemoryAttemptResultFact['l1Status'] = 'unverifiable'
      if (attempt.attempt.appendStatus !== 'accepted') {
        candidateResult = { candidateId: candidate.id, status: 'failed', reason: 'record-append-rejected', record: recordRefOf(attempt.created), attemptId }
      } else {
        try {
          const indexEvent = appendMemoryIndexEvent(session, { id, scope, source, ...indexClassification(attempt.created, classification) },
            { source: 'compaction', tagSource: judged.tagSource }, { writeId, origin: 'compaction', attemptId })
          indexEventRefs.push({ sessionId: session.id, seq: indexEvent.seq, kind: 'l1' })
          projection.tags.add(indexEvent.data.entry)
          l1Status = 'added'
          candidateResult = { candidateId: candidate.id, status: 'record_accepted', record: recordRefOf(attempt.created), attemptId }
        } catch (error: unknown) {
          this.ctx.logger.warn(`continuum L1 index entry was not written: ${String(error)}`)
          l1Status = 'failed'
          candidateResult = { candidateId: candidate.id, status: 'record_accepted', reason: 'l1-index-rejected', record: recordRefOf(attempt.created), attemptId }
        }
      }
      attemptResults.push({ ...attempt.attempt, candidateId: candidate.id, l1Status })
      candidateResults.push(candidateResult)
    }
    appendMemoryWriteResultEvent(session, writeResultOf(
      writeId, 'compaction', triggerRef, offered, candidateResults, attemptResults, recordEventRefs, indexEventRefs,
      writeStagesNotCompleted(attemptResults),
    ), warn(this.ctx))
  }

  /**
   * Track one step boundary. `step/start` records the window; `step/end` queues the execution-fact judgement for the
   * window it closes, so a read after the step waits for that judgement.
   */
  private observeStep(session: Session, event: SessionEvent<'step/start' | 'step/end'>): void {
    const agent = this.agentsBySession.get(session.id)
    if (agent === undefined || agent.session.id !== session.id) return
    if (event.type === 'step/start') {
      this.openSteps.set(agent, {
        seq: Number(event.seq), turn: event.data.turn, step: event.data.step,
        signal: this.turnSignals.get(agent) ?? new AbortController().signal,
      })
      return
    }
    const opened = this.openSteps.get(agent)
    this.openSteps.delete(agent)
    if (opened === undefined) return
    this.admitExecutionFacts(agent, opened, Number(event.seq))
  }

  /** Queue the execution-fact judgement for one closed step, chained after the Agent's earlier admissions. */
  private admitExecutionFacts(
    agent: Agent,
    opened: OpenStep,
    stepEndSeq: number,
  ): void {
    if ((this.config.executionAdmission ?? 'off') !== 'verified' || !this.state().enabled) return
    const scope = this.config.scopes[0]
    const previous = this.admissions.get(agent)
    const abort = previous?.abort ?? new AbortController()
    const settled = (previous?.settled ?? Promise.resolve()).then(async () => {
      // Session rejects re-entrant append calls while publishing this event.
      await Promise.resolve()
      await this.admitStepFacts(agent, opened, stepEndSeq, scope, abort.signal)
    }).catch((error: unknown) => {
      if (!abort.signal.aborted) this.ctx.logger.warn(`continuum execution admission failed: ${String(error)}`)
    })
    this.admissions.set(agent, { settled, abort })
  }

  /**
   * Offer one closed step's executed text to the admitter and write the records it keeps. A cancelled turn, a
   * disposed Agent, a switched-off projection, or a failed judgement writes no record; the cancelled-turn check
   * reads the turn signal captured when the step opened, because the admission controller outlives the turn.
   */
  /** Append one execution candidate receipt and report whether it was persisted. */
  private writeExecutionCandidates(
    agent: Agent,
    session: Session,
    writeId: string,
    triggerRef: MemoryWriteTriggerRef,
    window: MemoryWriteWindowFact,
    status: MemoryWriteCandidatesEventData['status'],
    reason: string | undefined,
    candidateFacts: readonly MemoryWriteCandidateFact[],
    exclusions: readonly MemoryWriteExclusionFact[],
    scanned: ReturnType<typeof executionSourceScan> | undefined,
  ): boolean {
    // A disposed Agent's Session may already be detached; appending then would fork the log.
    if (this.disposedAgents.has(agent) || !this.agentsBySession.has(session.id)) return false
    // Coverage follows whether the scan ran, not the entry's status: a read window with no candidates is
    // complete, while a branch that returned before reading must not claim either list is complete.
    const unexamined = scanned?.unexaminedSourceSeqs ?? []
    const coverage = scanned === undefined
      ? { sourceWindowComplete: false, candidateListComplete: false, missingEvidence: [`${reason ?? status}: source window not inspected`] }
      : unexamined.length === 0
        ? { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] }
        : {
          sourceWindowComplete: false, candidateListComplete: false,
          missingEvidence: ['execution candidate limit stopped the scan before the window ended'],
        }
    return appendMemoryWriteCandidatesEvent(session, {
      version: 1, writeId, origin: 'execution', status,
      ...(reason === undefined ? {} : { reason }),
      triggerRef, window, candidates: candidateFacts, exclusions,
      ...(unexamined.length === 0 ? {} : {
        unexaminedSourceRefs: unexamined.map(seq => sourceRefOf(session.id, SessionSeq(seq))),
      }),
      coverage,
    }, warn(this.ctx)) !== undefined
  }

  private async admitStepFacts(
    agent: Agent,
    opened: OpenStep,
    stepEndSeq: number,
    scope: string | undefined,
    signal: AbortSignal,
    replay?: ReplayJudgement,
  ): Promise<void> {
    const session: Session = agent.session
    const writeId = replay?.writeId ?? randomUUID()
    const triggerRef: MemoryWriteTriggerRef = { sessionId: session.id, eventSeq: SessionSeq(stepEndSeq), eventType: 'step/end' }
    const window: MemoryWriteWindowFact = { kind: 'execution', stepStartSeq: SessionSeq(opened.seq), stepEndSeq: SessionSeq(stepEndSeq) }
    // Defined before the closures so an early-return branch can never observe a binding in its temporal dead zone.
    // Reading stays lazy: a step that returns before offering has not inspected its window and must not claim it did.
    let scanned: ReturnType<typeof executionSourceScan> | undefined
    const sourceScan = (): ReturnType<typeof executionSourceScan> => {
      // oxlint-disable-next-line typescript/no-deprecated -- The live path reads the source window on demand.
      scanned ??= replay?.sourceScan ?? executionSourceScan(session.snapshotEvents(), opened.seq, stepEndSeq)
      return scanned
    }
    const candidatesEvent = (
      status: MemoryWriteCandidatesEventData['status'],
      reason: string | undefined,
      candidateFacts: readonly MemoryWriteCandidateFact[],
      exclusions: readonly MemoryWriteExclusionFact[],
    ): void => {
      // A disposed Agent's Session may already be detached; appending then would fork the log.
      if (this.disposedAgents.has(agent) || !this.agentsBySession.has(session.id)) return
      // Coverage follows whether the scan ran, not the entry's status: a read window with no candidates is
      // complete, while a branch that returned before reading must not claim either list is complete.
      const inspected = scanned
      const unexamined = inspected?.unexaminedSourceSeqs ?? []
      const coverage = inspected === undefined
        ? { sourceWindowComplete: false, candidateListComplete: false, missingEvidence: [`${reason ?? status}: source window not inspected`] }
        : unexamined.length === 0
          ? { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] }
          : {
            sourceWindowComplete: false,
            candidateListComplete: false,
            missingEvidence: ['execution candidate limit stopped the scan before the window ended'],
          }
      appendMemoryWriteCandidatesEvent(session, {
        version: 1, writeId, origin: 'execution', status,
        ...(reason === undefined ? {} : { reason }),
        triggerRef, window, candidates: candidateFacts, exclusions,
        ...(unexamined.length === 0 ? {} : {
          unexaminedSourceRefs: unexamined.map(seq => sourceRefOf(session.id, SessionSeq(seq))),
        }),
        coverage,
      }, warn(this.ctx))
    }
    const finish = (
      decision: MemoryWriteDecisionEventData,
      result: Omit<MemoryWriteResultEventData, 'version' | 'writeId' | 'origin' | 'triggerRef' | 'nativeWriteDecisionRef' | 'reportedCounts'>,
    ): void => {
      if (this.disposedAgents.has(agent) || !this.agentsBySession.has(session.id)) return
      const decisionEvent = appendMemoryWriteDecision(session, decision, warn(this.ctx))
      appendMemoryWriteResultEvent(session, {
        version: 1, writeId, origin: 'execution', triggerRef, ...result,
        ...(decisionEvent === undefined ? {} : { nativeWriteDecisionRef: { sessionId: session.id, seq: decisionEvent.seq } }),
        reportedCounts: {
          candidateRecords: decision.candidateRecords,
          ...(decision.writtenRecords === undefined ? {} : { writtenRecords: decision.writtenRecords }),
        },
      }, warn(this.ctx))
    }
    const empty = {
      candidateResults: [], attemptResults: [], recordEventRefs: [], indexEventRefs: [],
      partialFailures: [], missingEvidence: [],
    }
    if (signal.aborted || opened.signal.aborted) {
      candidatesEvent('skipped', 'cancelled', [], [])
      finish({ turn: opened.turn, step: opened.step, outcome: 'failed', reason: 'cancelled', candidateRecords: 0 }, empty)
      return
    }
    if (scope === undefined) {
      candidatesEvent('skipped', 'no-scope', [], [])
      finish({ turn: opened.turn, step: opened.step, outcome: 'skipped', reason: 'no-scope', candidateRecords: 0 }, empty)
      return
    }
    const admitter = this.ctx.get('continuumMemoryAdmitter')
    if (admitter?.judgeExecution === undefined) {
      candidatesEvent('skipped', 'no-admitter', [], [])
      finish({ turn: opened.turn, step: opened.step, outcome: 'skipped', reason: 'no-admitter', candidateRecords: 0 }, empty)
      return
    }
    const candidates = sourceScan().candidates
    const offered: MemoryWriteCandidateFact[] = executionCandidateFacts(session, candidates)
    if (candidates.length === 0) {
      candidatesEvent('skipped', 'no-candidates', [], [])
      finish({ turn: opened.turn, step: opened.step, outcome: 'skipped', reason: 'no-new-facts', candidateRecords: 0 }, empty)
      return
    }
    if (replay?.candidatesPublished !== true) candidatesEvent('candidates_ready', undefined, offered, [])
    // The projection's generation invalidates a proposal judged across a disable and re-enable.
    const projection = this.projectionFor(agent, this.switchConfig())
    const ticket = projection.controller.beginRead({ scopes: [scope] })
    const isCurrent = (): boolean =>
      !signal.aborted && !opened.signal.aborted && ticket !== undefined && projection.controller.isCurrent(ticket)
    let kept: readonly ContinuumAdmittedMemory[]
    try {
      kept = replay?.judge === undefined
        ? await admitter.judgeExecution(agent, {
          candidates, isCurrent, writeId,
        }, signal)
        : await replay.judge()
    } catch (error: unknown) {
      if (isCurrent()) {
        this.ctx.logger.warn(`continuum execution judge failed: ${String(error)}`)
        finish(
          { turn: opened.turn, step: opened.step, outcome: 'failed', reason: 'error', candidateRecords: candidates.length },
          { ...empty, candidateResults: offered.map(entry => ({ candidateId: entry.candidateId, status: 'failed', reason: 'judge-error' })), partialFailures: ['judge-error'] },
        )
      } else {
        finish(
          { turn: opened.turn, step: opened.step, outcome: 'failed', reason: 'cancelled', candidateRecords: candidates.length },
          { ...empty, candidateResults: offered.map(entry => ({ candidateId: entry.candidateId, status: 'cancelled' })) },
        )
      }
      return
    }
    if (!isCurrent()) {
      finish(
        { turn: opened.turn, step: opened.step, outcome: 'skipped', reason: 'stale', candidateRecords: candidates.length },
        { ...empty, candidateResults: offered.map(entry => ({ candidateId: entry.candidateId, status: 'cancelled', reason: 'stale' })) },
      )
      return
    }
    const keptById = new Map(kept.map(memory => [memory.id, memory]))
    const candidateResults: MemoryCandidateResultFact[] = []
    const attemptResults: MemoryAttemptResultFact[] = []
    const recordEventRefs: { sessionId: SessionId; seq: SessionSeq }[] = []
    const indexEventRefs: { sessionId: SessionId; seq: SessionSeq; kind: 'l1' | 'lexical' }[] = []
    for (const candidate of candidates) {
      const memory = keptById.get(candidate.id)
      if (memory === undefined) {
        candidateResults.push({ candidateId: candidate.id, status: 'rejected', reason: 'judge-rejected' })
        continue
      }
      const id = createMemoryId(`${String(session.id)}:execution:${String(stepEndSeq)}:${candidate.id}`)
      if (projection.store.get(id) !== undefined) {
        const recovered = replay?.recoveryWrites === undefined ? undefined : this.restoreRecordIndex(
          agent, id, writeId, 'execution', sourceRefOf(session.id, SessionSeq(candidate.seq)), memory, replay.recoveryWrites,
        )
        if (recovered === undefined) {
          candidateResults.push({ candidateId: candidate.id, status: 'already_exists', reason: 'existing-record' })
          continue
        }
        recordEventRefs.push(recovered.record)
        indexEventRefs.push(...recovered.indexes)
        attemptResults.push({ ...recovered.attempt, candidateId: candidate.id })
        candidateResults.push({ candidateId: candidate.id, status: 'record_accepted', record: recordRefOf(recovered.value),
          attemptId: recovered.attempt.attemptId })
        continue
      }
      const attemptId = randomUUID()
      let attempt: MemoryCreateAttempt
      try {
        attempt = this.createAttempt(agent, {
          id, kind: 'fact', scope,
          content: candidate.content,
          // The source is the message that carries the text, so history readback resolves it.
          sourceRefs: [{ sessionId: session.id, eventSeq: SessionSeq(candidate.seq) }],
        }, { writeId, origin: 'execution', attemptId })
      } catch (error: unknown) {
        this.ctx.logger.warn(`continuum execution record was not written: ${String(error)}`)
        candidateResults.push({ candidateId: candidate.id, status: 'failed', reason: 'store-rejected', attemptId })
        attemptResults.push({
          attemptId, proposedRecordId: String(id), candidateId: candidate.id, origin: 'execution',
          storeStatus: 'rejected', appendStatus: 'unverifiable', indexStatus: 'not_attempted', l1Status: 'not_applicable',
          failure: { stage: 'store', message: errorMessage(error) },
        })
        continue
      }
      recordEventRefs.push(...(attempt.attempt.recordEventRef === undefined ? [] : [attempt.attempt.recordEventRef]))
      indexEventRefs.push(...attempt.indexEvents.map(event => indexRef(session.id, event)))
      // The L1 entry is appended after the record attempt, so its own outcome settles the candidate and the L1 status.
      let candidateResult: MemoryCandidateResultFact
      let l1Status: MemoryAttemptResultFact['l1Status'] = attempt.attempt.l1Status
      if (attempt.attempt.appendStatus !== 'accepted') {
        candidateResult = { candidateId: candidate.id, status: 'failed', reason: 'record-append-rejected', record: recordRefOf(attempt.created), attemptId }
      } else {
        try {
          // `origin: 'execution'` names this path. The admission source union covers compaction and human messages
          // only, and execution has no untagged fallback because the admitter must return `judgeExecution`, so no
          // separate tag source is recorded here.
          const indexEvent = appendMemoryIndexEvent(session, {
            id, scope, ...indexClassification(attempt.created, memory),
            source: { sessionId: session.id, eventSeq: SessionSeq(candidate.seq) },
          }, undefined, { writeId, origin: 'execution', attemptId })
          indexEventRefs.push({ sessionId: session.id, seq: indexEvent.seq, kind: 'l1' })
          projection.tags.add(indexEvent.data.entry)
          l1Status = 'added'
          candidateResult = { candidateId: candidate.id, status: 'record_accepted', record: recordRefOf(attempt.created), attemptId }
        } catch (error: unknown) {
          this.ctx.logger.warn(`continuum L1 index entry was not written: ${String(error)}`)
          l1Status = 'failed'
          candidateResult = { candidateId: candidate.id, status: 'record_accepted', reason: 'l1-index-rejected', record: recordRefOf(attempt.created), attemptId }
        }
      }
      attemptResults.push({ ...attempt.attempt, candidateId: candidate.id, l1Status })
      candidateResults.push(candidateResult)
    }
    const written = candidateResults.filter(entry => entry.status === 'record_accepted').length
    const partialFailures = writeStagesNotCompleted(attemptResults)
    // A zero-write batch that also failed a stage is not the same as one where the admitter kept nothing.
    const failed = written === 0 && partialFailures.length > 0
    finish(written === 0
      ? failed
        ? { turn: opened.turn, step: opened.step, outcome: 'failed', reason: 'error', candidateRecords: candidates.length }
        : { turn: opened.turn, step: opened.step, outcome: 'skipped', reason: 'no-new-facts', candidateRecords: candidates.length }
      : {
        turn: opened.turn, step: opened.step, outcome: 'admitted', reason: 'admitted',
        candidateRecords: candidates.length, writtenRecords: written,
      }, {
      candidateResults, attemptResults, recordEventRefs, indexEventRefs,
      partialFailures,
      missingEvidence: [],
    })
  }

  /** Compaction admission needs a mounted Reflex admitter; the other modes do not depend on it. */
  private reflexReady(): boolean {
    return this.config.admission !== 'compaction' || this.ctx.get('continuumMemoryAdmitter') !== undefined
  }

  /** Candidates the mounted admitter keeps, with tags; every candidate untagged when it fails, none when it was removed. */
  private async admitted(
    agent: Agent, candidates: readonly ContinuumAdmissionCandidate[], signal: AbortSignal, writeId?: string,
  ): Promise<{ readonly admitted: readonly ContinuumAdmittedMemory[]; readonly tagSource: 'reflex' | 'fallback-untagged' | 'unjudged' }> {
    const all = candidates.map(candidate => ({ id: candidate.id, tags: [] }))
    const admitter = this.ctx.get('continuumMemoryAdmitter')
    if (admitter === undefined) return { admitted: [], tagSource: 'unjudged' }
    try {
      const admission = await admitter.admit(agent, {
        candidates: candidates.map(({ id, content }) => ({ id, content })),
        isCurrent: () => !signal.aborted && this.state().enabled,
        ...(writeId === undefined ? {} : { writeId }),
      }, signal)
      return { admitted: admission.admitted, tagSource: 'reflex' }
    } catch (error: unknown) {
      signal.throwIfAborted()
      // Losing a compacted message is worse than keeping one that is not needed.
      this.ctx.logger.warn(`continuum admitter failed; admitting every compacted message: ${String(error)}`)
      return { admitted: all, tagSource: 'fallback-untagged' }
    } finally {
      signal.throwIfAborted()
    }
  }

  /** Reuse the persisted decision when only its derived indexes failed. */
  private indexOnlyJudgement(agent: Agent, step: ReplayStep): ContinuumAdmittedMemory[] | undefined {
    const writes = step.recoveryWrites
    const result = writes?.results.get(step.writeId)
    if (writes === undefined || result === undefined || result.partialFailures.length === 0
      || result.missingEvidence.length > 0 || result.candidateResults.length !== step.candidates.length
      || result.attemptResults.some(attempt => attempt.appendStatus !== 'accepted'
        || (attempt.failure !== undefined && attempt.failure.stage !== 'index'))) return undefined
    const byId = new Map(result.candidateResults.map(entry => [entry.candidateId, entry]))
    const kept: ContinuumAdmittedMemory[] = []
    for (const candidate of step.candidates) {
      const entry = byId.get(candidate.id)
      if (entry?.status === 'rejected') continue
      if (entry?.status !== 'record_accepted' || entry.record === undefined) return undefined
      const id = createMemoryId(entry.record.recordId)
      const stored = writes.records.get(id)
      if (stored === undefined || stored.data.writeId !== step.writeId || stored.data.origin !== 'execution'
        || !stored.data.record.sourceRefs.some(ref => ref.sessionId === agent.session.id && ref.eventSeq === candidate.seq)
      ) return undefined
      const indexed = writes.l1.get(id)
      if (indexed === undefined || indexed.data.writeId !== step.writeId) return undefined
      const { tags, taxonomy, judgementSeq } = indexed.data.entry
      kept.push({ id: candidate.id, tags, ...(taxonomy === undefined ? {} : { taxonomy }),
        ...(judgementSeq === undefined ? {} : { judgementSeq }) })
    }
    return kept
  }

  /** Rebuild missing lexical entries without repeating a settled admission. */
  private resumeSettledIndexes(
    agent: Agent, candidate: MemoryWriteCandidatesEventData, writes: ReturnType<typeof replayWriteEvidence>,
  ): void {
    const result = writes.results.get(candidate.writeId)
    for (const entry of result?.candidateResults ?? []) {
      if (entry.status !== 'record_accepted' || entry.record === undefined) continue
      const id = createMemoryId(entry.record.recordId)
      const stored = writes.records.get(id)
      if (stored === undefined || stored.data.writeId !== candidate.writeId || stored.data.origin !== candidate.origin
        || stored.data.attemptId === undefined || stored.data.record.revision !== entry.record.revision
        || writes.applied.has(recordIndexKey(id, entry.record.revision))) continue
      const record = this.projectionFor(agent, this.switchConfig()).store.get(id)
      if (record === undefined || record.revision !== entry.record.revision) continue
      this.controller(agent).observe(record, agent.session, {
        writeId: candidate.writeId, origin: candidate.origin, attemptId: stored.data.attemptId,
      }, writes.queued.has(recordIndexKey(id, record.revision)))
    }
  }

  /** Restore only the missing index facts of an accepted record. */
  private restoreRecordIndex(
    agent: Agent, id: MemoryId, writeId: string, origin: 'execution' | 'user-message',
    source: MemorySourceRef, classification: Omit<ContinuumAdmittedMemory, 'id'>, evidence: ReturnType<typeof replayWriteEvidence>,
  ) {
    const stored = evidence.records.get(id)
    if (stored === undefined || stored.data.writeId !== writeId || stored.data.origin !== origin
      || stored.data.attemptId === undefined || !stored.data.record.sourceRefs.some(ref =>
      ref.sessionId === source.sessionId && ref.eventSeq === source.eventSeq)) return undefined
    const session = agent.session
    const value = stored.data.record
    if (this.projectionFor(agent, this.switchConfig()).store.get(id)?.revision !== value.revision) return undefined
    const attemptId = stored.data.attemptId
    const attribution = { writeId, origin, attemptId }
    const key = recordIndexKey(id, value.revision)
    const queued = evidence.queued.get(key)
    const applied = evidence.applied.get(key)
    const indexes: { sessionId: SessionId; seq: SessionSeq; kind: 'l1' | 'lexical' }[] = []
    if (queued !== undefined) indexes.push(indexRef(session.id, queued))
    if (applied !== undefined) indexes.push(indexRef(session.id, applied))
    if (queued === undefined || applied === undefined) {
      const recovered = this.controller(agent).observe(value, session, attribution, queued !== undefined)
      indexes.push(...recovered.filter(event => event.type !== 'continuum/memory-index-rebuilt' || event.data.scope === 'bounded')
        .map(event => indexRef(session.id, event)))
    }
    const currentL1 = evidence.l1.get(id)
    const l1 = currentL1 !== undefined && currentL1.data.writeId === writeId ? currentL1 : appendMemoryIndexEvent(
      session, { id, scope: value.scope, source, ...indexClassification(value, classification) },
      origin === 'user-message' ? { source: 'user-message', tagSource: 'unjudged' } : undefined, attribution,
    )
    this.projectionFor(agent, this.switchConfig()).tags.add(l1.data.entry)
    indexes.push({ sessionId: session.id, seq: l1.seq, kind: 'l1' })
    const record = { sessionId: session.id, seq: stored.seq }
    const attempt: MemoryAttemptResultFact = {
      attemptId, origin, proposedRecordId: id, storeStatus: 'created', appendStatus: 'accepted',
      indexStatus: 'observed', l1Status: 'added', recordEventRef: record,
    }
    return { record, value, indexes, attempt }
  }

  /** Admit one committed human message when the protected automatic mode is enabled. */
  private admitUserMessage(
    session: Session, event: SessionEvent, replayWrite?: string, recovery?: ReturnType<typeof replayWriteEvidence>,
    classify?: (agent: Agent, run: (signal: AbortSignal) => Promise<void>) => void,
  ): void {
    if ((this.config.admission ?? 'explicit') !== 'user-message' || !this.state().enabled || event.type !== 'user/message') return
    // Recall output and runtime context ride the user role but no person wrote
    // them; admission only describes human input, so they get no candidate and
    // no writeId of their own.
    if (event.data.source.kind !== 'user') return
    const content = memorySourceText(event)
    const scope = this.config.scopes[0]
    const writeId = replayWrite ?? randomUUID()
    const triggerRef: MemoryWriteTriggerRef = { sessionId: session.id, eventSeq: event.seq, eventType: event.type }
    const sourceRefs: [MemorySourceRef, ...MemorySourceRef[]] = [sourceRefOf(session.id, event.seq)]
    if (content.length === 0 || scope === undefined) {
      appendMemoryWriteCandidatesEvent(session, {
        version: 1, writeId, origin: 'user-message', status: 'skipped',
        reason: scope === undefined ? 'no-scope' : 'empty-text', triggerRef,
        window: { kind: 'user-message', messageSeq: event.seq },
        candidates: [], exclusions: [{ sourceRefs, reason: scope === undefined ? 'not-human-text' : 'empty-text' }],
        coverage: { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
      }, warn(this.ctx))
      return
    }
    const agent = this.agentsBySession.get(session.id) ?? this.ctx.get('agents')?.currentInitiator()
    if (agent === undefined || agent.session.id !== session.id) {
      appendMemoryWriteCandidatesEvent(session, {
        version: 1, writeId, origin: 'user-message', status: 'skipped', reason: 'no-agent', triggerRef,
        window: { kind: 'user-message', messageSeq: event.seq }, candidates: [],
        exclusions: [{ sourceRefs, reason: 'out-of-window' }],
        coverage: { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
      }, warn(this.ctx))
      return
    }
    const id = createMemoryId(`${String(session.id)}:${String(event.seq)}`)
    const store = this.storeFor(agent)
    const candidateText = event.data.content
      .filter((block): block is { readonly type: 'text'; readonly text: string } => block.type === 'text')
      .map(block => block.text).join('\n')
    const offered: MemoryWriteCandidateFact[] = [{
      candidateId: String(id), sourceRefs,
      normalization: {
        textBlocksOnly: true, joinSeparator: '\n', trim: true,
        sourceChars: candidateText.length, candidateChars: content.length, truncated: false,
      },
      targetRecordId: String(id),
    }]
    if (store.get(id) !== undefined) {
      const recovered = recovery === undefined ? undefined : this.restoreRecordIndex(
        agent, id, writeId, 'user-message', sourceRefs[0], { tags: [] }, recovery,
      )
      if (recovered !== undefined) {
        appendMemoryWriteResultEvent(session, writeResultOf(
          writeId, 'user-message', triggerRef, offered, [{
            candidateId: id, status: 'record_accepted', record: recordRefOf(recovered.value), attemptId: recovered.attempt.attemptId,
          }], [{ ...recovered.attempt, candidateId: id }], [recovered.record], recovered.indexes, [],
        ), warn(this.ctx))
        return
      }
      appendMemoryWriteCandidatesEvent(session, {
        version: 1, writeId, origin: 'user-message', status: 'skipped', reason: 'existing-record', triggerRef,
        window: { kind: 'user-message', messageSeq: event.seq }, candidates: [],
        exclusions: [{ sourceRefs, reason: 'existing-record' }],
        coverage: { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
      }, warn(this.ctx))
      appendMemoryWriteResultEvent(session, writeResultOf(writeId, 'user-message', triggerRef, [], [], [], [], [], []), warn(this.ctx))
      return
    }
    appendMemoryWriteCandidatesEvent(session, {
      version: 1, writeId, origin: 'user-message', status: 'candidates_ready', triggerRef,
      window: { kind: 'user-message', messageSeq: event.seq }, candidates: offered, exclusions: [],
      coverage: { sourceWindowComplete: true, candidateListComplete: true, missingEvidence: [] },
    }, warn(this.ctx))
    const attemptId = randomUUID()
    const attempt = this.createAttempt(agent, {
      id, kind: 'fact', scope, content, sourceRefs,
    }, { writeId, origin: 'user-message', attemptId })
    const indexEventRefs: { sessionId: SessionId; seq: SessionSeq; kind: 'l1' | 'lexical' }[] =
      attempt.indexEvents.map(indexed => ({ sessionId: session.id, seq: indexed.seq, kind: 'lexical' as const }))
    let result: MemoryCandidateResultFact
    let l1Status: 'added' | 'failed' | 'unverifiable' = 'unverifiable'
    if (attempt.attempt.appendStatus !== 'accepted') {
      result = { candidateId: String(id), status: 'failed', reason: 'record-append-rejected', record: recordRefOf(attempt.created), attemptId }
    } else {
      // The record says the content was stored; the index says it became findable. `user-message` admission runs no
      // tag judgement, so the entry is written untagged rather than borrowing the compaction path's tags.
      try {
        const indexEvent = appendMemoryIndexEvent(session, {
          id, scope, tags: [], source: { sessionId: session.id, eventSeq: event.seq },
        }, { source: 'user-message', tagSource: 'unjudged' }, { writeId, origin: 'user-message', attemptId })
        indexEventRefs.push({ sessionId: session.id, seq: indexEvent.seq, kind: 'l1' })
        this.projectionFor(agent, this.switchConfig()).tags.add(indexEvent.data.entry)
        l1Status = 'added'
        result = { candidateId: String(id), status: 'record_accepted', record: recordRefOf(attempt.created), attemptId }
      } catch (error: unknown) {
        this.ctx.logger.warn(`continuum L1 index entry was not written: ${String(error)}`)
        l1Status = 'failed'
        result = { candidateId: String(id), status: 'record_accepted', reason: 'l1-index-rejected', record: recordRefOf(attempt.created), attemptId }
      }
    }
    appendMemoryWriteResultEvent(session, writeResultOf(
      writeId, 'user-message', triggerRef, offered, [result], [{ ...attempt.attempt, candidateId: String(id), l1Status }],
      attempt.attempt.recordEventRef === undefined ? [] : [attempt.attempt.recordEventRef], indexEventRefs,
      writeStagesNotCompleted([{ ...attempt.attempt, candidateId: String(id), l1Status }]),
    ), warn(this.ctx))
    const admitter = this.ctx.get('continuumMemoryAdmitter')
    const classifyMessage = admitter?.classifyStoredMessage?.bind(admitter)
    if (classify === undefined || classifyMessage === undefined || attempt.attempt.appendStatus !== 'accepted' || l1Status !== 'added') return
    const record = attempt.created
    classify(agent, async (signal) => {
      const isCurrent = (): boolean => !signal.aborted && !this.disposedAgents.has(agent) && this.state().enabled
        && this.ctx.get('continuumMemoryAdmitter') === admitter && store.get(id) === record
      if (!isCurrent()) return
      const judged = await classifyMessage(agent, { id, content: record.content }, writeId, isCurrent, signal)
      if (!isCurrent() || judged?.id !== id || judged.taxonomy === undefined) return
      const index = appendMemoryIndexEvent(session, { id, scope, source: sourceRefs[0], ...indexClassification(record, judged) },
        { source: 'user-message', tagSource: 'reflex' }, { writeId, origin: 'user-message', attemptId })
      this.projectionFor(agent, this.switchConfig()).tags.add(index.data.entry)
    })
  }

  private queueUserClassification(agent: Agent, classify: (signal: AbortSignal) => Promise<void>): void {
    const previous = this.admissions.get(agent)
    const abort = previous?.abort ?? new AbortController()
    const settled = Promise.resolve(previous?.settled).then(() => classify(abort.signal)).catch((error: unknown) => {
      if (!abort.signal.aborted) this.ctx.logger.warn(`continuum user-message classification failed: ${String(error)}`)
    })
    this.admissions.set(agent, { settled, abort })
  }
}

function indexClassification(record: MemoryRecord, classification: Omit<ContinuumAdmittedMemory, 'id'>) {
  return { tags: [...classification.tags],
    ...(classification.taxonomy === undefined ? {} : { revision: record.revision, taxonomy: classification.taxonomy }),
    ...(classification.judgementSeq === undefined ? {} : { judgementSeq: classification.judgementSeq }) }
}

function recordIndexKey(id: MemoryId, revision: number): string {
  return JSON.stringify([id, revision])
}

function replayWriteEvidence(sessionId: SessionId, events: readonly SessionEvent[]) {
  const userMessages = new Map<SessionSeq, MemoryWriteCandidatesEventData>()
  const execution = new Map<SessionSeq, MemoryWriteCandidatesEventData>()
  const results = new Map<string, MemoryWriteResultEventData>()
  const userSources: SessionEvent<'user/message'>[] = []
  const records = new Map<MemoryId, SessionEvent<'continuum/memory-record'>>()
  const queued = new Map<string, SessionEvent<'continuum/memory-index-queued'>>()
  const applied = new Map<string, SessionEvent<'continuum/memory-index-rebuilt'>>()
  const l1 = new Map<MemoryId, SessionEvent<'continuum/memory-index'>>()
  for (const event of events) {
    if (event.type === 'continuum/memory-record' && event.data.operation === 'create') records.set(event.data.record.id, event)
    if (event.type === 'continuum/memory-index' && event.data.writeId !== undefined) l1.set(event.data.entry.id, event)
    if (event.type === 'continuum/memory-index-queued' && event.data.revision !== undefined) {
      queued.set(recordIndexKey(event.data.recordId, event.data.revision), event)
    }
    if (event.type === 'continuum/memory-index-rebuilt' && event.data.scope === 'bounded') {
      for (const record of event.data.appliedRecords ?? []) applied.set(recordIndexKey(record.recordId, record.revision), event)
    }
    if (event.type === 'user/message') userSources.push(event)
    if (event.type === 'continuum/memory-write-result') {
      if (event.data.triggerRef?.sessionId === sessionId) results.set(event.data.writeId, event.data)
      continue
    }
    if (event.type !== 'continuum/memory-write-candidates' || event.data.triggerRef?.sessionId !== sessionId) continue
    if (event.data.origin === 'user-message') userMessages.set(event.data.triggerRef.eventSeq, event.data)
    if (event.data.origin === 'execution') execution.set(event.data.triggerRef.eventSeq, event.data)
  }
  return { userMessages, userSources, execution, results, records, queued, applied, l1 }
}

function replayWriteComplete(candidate: MemoryWriteCandidatesEventData, results: ReadonlyMap<string, MemoryWriteResultEventData>): boolean {
  const result = results.get(candidate.writeId)
  if (!candidate.coverage.sourceWindowComplete || !candidate.coverage.candidateListComplete
    || candidate.coverage.missingEvidence.length > 0) return false
  if (candidate.origin === 'user-message' && candidate.status === 'skipped'
    && (candidate.reason === 'empty-text' || candidate.reason === 'no-scope')) return true
  if (result === undefined || result.partialFailures.length > 0 || result.missingEvidence.length > 0) return false
  const settled = new Set(result.candidateResults.filter(entry => entry.status === 'record_accepted'
    || entry.status === 'already_exists' || entry.status === 'rejected').map(entry => entry.candidateId))
  return result.candidateResults.length === settled.size && candidate.candidates.every(entry => settled.has(entry.candidateId))
}

function replayWriteId(scope: ReplayAdmissionScope | undefined, source: SessionSeq): string | undefined {
  if (scope === undefined) return undefined
  return createHash('sha256').update(JSON.stringify([scope.replayId, Number(source)])).digest('hex')
}

/** One create attempt's completed boundary, with the index events it appended. */
interface MemoryCreateAttempt {
  readonly created: MemoryRecord
  readonly attempt: MemoryAttemptResultFact
  readonly indexEvents: MemoryIndexObservation
}

/** Message text of an error without assuming its concrete class. */
function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Source reference for one Session event. */
function sourceRefOf(sessionId: SessionId, seq: SessionSeq): MemorySourceRef {
  return { sessionId, eventSeq: seq }
}

/** Record identity without an event reference; callers add the reference when they resolved it. */
function recordRefOf(record: MemoryRecord): MemoryRecordRefFact {
  return { recordId: String(record.id), revision: record.revision }
}

/** Index event reference plus its kind, so L1 and lexical events stay distinguishable. */
function indexRef(sessionId: SessionId, event: SessionEvent<'continuum/memory-index-rebuilt' | 'continuum/memory-index-queued'>): { sessionId: SessionId; seq: SessionSeq; kind: 'lexical' } {
  return { sessionId, seq: event.seq, kind: 'lexical' }
}

/** Warning sink from the service context. */
function warn(ctx: Context): (message: string) => void {
  return (message) => { ctx.logger.warn(message) }
}

/**
 * Stages a create left unfinished, named for the settlement's `partialFailures`.
 *
 * A record can be created while a later stage failed: the append did not land,
 * the index observer did not report, or the L1 entry was rejected. Every such
 * stage belongs in the summary — `l1Status: 'failed'` alone leaves the batch
 * reading as a clean success, and reconciliation reads that as a hidden
 * partial commit.
 * @param attempts - the attempts this write settled.
 * @returns one entry per attempt and unfinished stage, in attempt order.
 */
function writeStagesNotCompleted(attempts: readonly MemoryAttemptResultFact[]): string[] {
  const failures: string[] = []
  for (const attempt of attempts) {
    if (attempt.failure !== undefined) failures.push(`${attempt.proposedRecordId}: ${attempt.failure.stage}`)
    if (attempt.l1Status === 'failed') failures.push(`${attempt.proposedRecordId}: l1`)
  }
  return failures
}

/** One write result built from the candidate and attempt evidence collected so far. */
function writeResultOf(
  writeId: string,
  origin: MemoryWriteOrigin,
  triggerRef: MemoryWriteTriggerRef,
  offered: readonly MemoryWriteCandidateFact[],
  candidateResults: readonly MemoryCandidateResultFact[],
  attemptResults: readonly MemoryAttemptResultFact[],
  recordEventRefs: MemoryWriteResultEventData['recordEventRefs'],
  indexEventRefs: MemoryWriteResultEventData['indexEventRefs'],
  partialFailures: readonly string[],
): MemoryWriteResultEventData {
  const reported = candidateResults.map(result => result.candidateId)
  return {
    version: 1, writeId, origin, triggerRef,
    candidateResults, attemptResults, recordEventRefs, indexEventRefs,
    partialFailures,
    missingEvidence: offered.map(candidate => candidate.candidateId).filter(id => !reported.includes(id)),
  }
}

/** Normalize the execution candidates offered by either live or replay admission. */
function executionCandidateFacts(
  session: Session, candidates: readonly ContinuumExecutionCandidate[],
): MemoryWriteCandidateFact[] {
  return candidates.map((candidate) => {
    const seq = SessionSeq(candidate.seq)
    const sourceChars = sourceTextLength(session, seq) ?? candidate.content.length
    return {
      candidateId: candidate.id,
      sourceRefs: [sourceRefOf(session.id, seq)],
      normalization: {
        textBlocksOnly: true, joinSeparator: '\n', trim: true,
        sourceChars, candidateChars: candidate.content.length,
        truncated: sourceChars > candidate.content.length,
      },
    }
  })
}

/** Complete text length of the event that carries one execution candidate, or undefined when absent. */
function sourceTextLength(session: Session, seq: SessionSeq): number | undefined {
  const event = session.eventAt(seq)
  if (event === undefined) return undefined
  const content = event.type === 'assistant/message'
    ? event.data.message.content
    : event.type === 'tool/result' ? event.data.message.content : []
  return content
    .filter((block): block is { readonly type: 'text'; readonly text: string } => block.type === 'text')
    .map(block => block.text).join('\n').trim().length
}

function readSetting<T extends boolean | 'off' | 'shadow' | 'active'>(value: T | Volatile<T>): T {
  if (typeof value === 'object') return value.get() as T
  return value
}

/** Wait for a promise, or resolve early once the boundary signal aborts. */
async function settledOrAborted(settled: Promise<void>, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return
  const aborted = Promise.withResolvers<never>()
  const cancel = (): void => { aborted.resolve(undefined as never) }
  signal.addEventListener('abort', cancel, { once: true })
  try {
    await Promise.race([settled, aborted.promise])
  } finally {
    signal.removeEventListener('abort', cancel)
  }
}
