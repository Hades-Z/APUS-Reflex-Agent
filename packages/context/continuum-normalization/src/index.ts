/** Run Continuum's Python text ranking worker with one bounded request at a time. */
import { Context, Service } from '@deepseek-ai/cordis'
import type { ContinuumTextRanker, L1RankedRecord } from '@deepseek-ai/dsh-continuum'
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
  /** Maximum time for starting and using the worker, in milliseconds. */
  readonly timeoutMs: number
  /** Maximum number of compensation candidates without comparable tags. */
  readonly untaggedLimit: number
}

const timerMax = 2 ** 31 - 1
const Config = z.object({
  python: z.string().default('python3'),
  maxFrameBytes: z.number().step(1).min(1024).default(4 * 1024 * 1024),
  maxGrams: z.number().step(1).min(1).default(250_000),
  timeoutMs: z.number().step(1).min(1).max(timerMax).default(3_000),
  untaggedLimit: z.number().step(1).min(0).default(2),
})

interface Worker {
  readonly handle: SubprocessHandle
  readonly peer: JsonRpcLineTransport
}

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function decodeRanking(value: unknown): readonly L1RankedRecord[] {
  if (!object(value) || value.version !== 1 || !Array.isArray(value.fusedCases)) throw new Error('Invalid Continuum ranking response')
  return value.fusedCases.map((row: unknown) => {
    if (!object(row) || typeof row.recordId !== 'string' || row.recordId.length === 0 || typeof row.revision !== 'number'
      || !Number.isSafeInteger(row.revision) || row.revision < 1 || typeof row.fusedRank !== 'number'
      || !Number.isSafeInteger(row.fusedRank) || row.fusedRank < 1 || typeof row.fusedScore !== 'number'
      || !Number.isFinite(row.fusedScore) || row.fusedScore <= 0 || !object(row.routeContributions)) throw new Error('Invalid Continuum rank row')
    const routeContributions: Record<string, number> = {}
    for (const [order, contribution] of Object.entries(row.routeContributions)) {
      if (!/^[2-8]$/u.test(order) || typeof contribution !== 'number' || contribution <= 0 || !Number.isFinite(contribution)) {
        throw new Error('Invalid Continuum rank contribution')
      }
      routeContributions[order] = contribution
    }
    if (Object.keys(routeContributions).length === 0) throw new Error('Missing Continuum rank contributions')
    const span = row.matchSpan
    if (!object(span) || typeof span.start !== 'number' || !Number.isSafeInteger(span.start) || span.start < 0
      || typeof span.end !== 'number' || !Number.isSafeInteger(span.end) || span.end <= span.start) throw new Error('Invalid Continuum match span')
    return { recordId: row.recordId, revision: row.revision, fusedRank: row.fusedRank, fusedScore: row.fusedScore,
      routeContributions, matchSpan: { start: span.start, end: span.end } }
  })
}

/** Supply opt-in, local text ranking for Continuum recall. */
export default class ContinuumNormalization extends Service implements ContinuumTextRanker {
  static Config = Config
  static inject = ['subprocess']

  readonly untaggedLimit: number
  private worker: Worker | undefined
  private disposed = false
  private pending = false

  constructor(ctx: Context, private readonly config: Config) {
    super(ctx, 'continuumTextRanker')
    this.untaggedLimit = config.untaggedLimit
    ctx.effect(() => async () => {
      this.disposed = true
      const worker = this.worker
      if (worker !== undefined) await this.close(worker)
    })
  }

  async rank(input: Parameters<ContinuumTextRanker['rank']>[0], signal: AbortSignal): Promise<readonly L1RankedRecord[]> {
    signal.throwIfAborted()
    const runtime = this.ctx.get('subprocess')
    if (!(runtime instanceof LocalSubprocessRuntime)) throw new Error('Continuum ranking requires the local subprocess provider')
    if (this.pending || this.disposed) throw new Error('Continuum ranker is busy or closed')
    if (Buffer.byteLength(JSON.stringify(input), 'utf8') + 256 > this.config.maxFrameBytes) throw new Error('Authorized corpus exceeds the ranking request limit')
    this.pending = true
    const deadline = AbortSignal.any([signal, AbortSignal.timeout(this.config.timeoutMs)])
    try {
      const worker = this.worker ?? await this.start(runtime, deadline)
      deadline.throwIfAborted()
      return decodeRanking(await worker.peer.request('continuum.rank', { ...input, version: 1 }, deadline))
    } catch (error: unknown) {
      if (this.worker !== undefined) await this.close(this.worker)
      throw error
    } finally {
      this.pending = false
    }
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
    void handle.done.then(() => this.onExit(worker), () => this.onExit(worker))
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
