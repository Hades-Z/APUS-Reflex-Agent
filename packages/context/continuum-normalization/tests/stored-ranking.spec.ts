import { afterEach, describe, expect, it } from 'vitest'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import LocalSubprocessRuntime from '@deepseek-ai/dsh-subprocess-local'
import { MemoryId } from '@deepseek-ai/dsh-continuum'
import type { MemoryRecord } from '@deepseek-ai/dsh-continuum'
import type { DocumentContribution, HybridRankingLimits, SnapshotSelector } from '@deepseek-ai/dsh-continuum/src/bm25-types.ts'
import type { ContinuumHybridTextRanker } from '@deepseek-ai/dsh-continuum/src/l1.ts'
import ContinuumNormalization from '../src/index.ts'

const contexts: Context[] = []
const roots: string[] = []
afterEach(async () => {
  await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose()))
  await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true })))
})

/**
 * Write an executable launcher plus its protocol body. The provider always appends
 * `-I -B -m …`, so the launcher is a POSIX shell script that discards argv and runs
 * the body with the `node` on PATH.
 * @param answers - method name to response object.
 * @returns the absolute launcher path.
 */
async function peerScript(answers: Record<string, unknown>): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-adapter-'))
  roots.push(root)
  const body = join(root, 'peer.mjs')
  await writeFile(body, `const answers = ${JSON.stringify(answers)}
let buffer = ''
process.stdin.setEncoding('utf8')
process.stdin.on('data', chunk => {
  buffer += chunk
  for (let newline = buffer.indexOf('\\n'); newline >= 0; newline = buffer.indexOf('\\n')) {
    const line = buffer.slice(0, newline)
    buffer = buffer.slice(newline + 1)
    if (line.length === 0) continue
    const message = JSON.parse(line)
    if (message.method === 'continuum.normalizerInfo') {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: message.id, result: { version: 1 } }) + '\\n')
      continue
    }
    const answer = answers[message.method]
    if (answer === undefined) {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: message.id, error: { code: -32601, message: 'unknown' } }) + '\\n')
      continue
    }
    if (answer === 'exit') { process.exit(0) }
    if (answer === 'hang') { continue }
    if (answer === 'stderr-exit') { process.stderr.write('worker broke\\n'); process.exit(1) }
    process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: message.id, result: answer }) + '\\n')
  }
})
process.stdin.on('end', () => { process.exit(0) })
`)
  const launcher = join(root, 'peer')
  await writeFile(launcher, `#!/bin/sh\nexec node ${JSON.stringify(body)}\n`, { mode: 0o755 })
  return launcher
}

interface Adapter {
  readonly ranker: ContinuumHybridTextRanker
  readonly ctx: Context
}

/** Mount the provider against a fresh local subprocess runtime and one protocol double. */
async function adapter(answers: Record<string, unknown>, timeoutMs = 3_000, maxPendingRequests?: number): Promise<Adapter> {
  const ctx = new Context()
  contexts.push(ctx)
  await ctx.plugin(LocalSubprocessRuntime)
  await ctx.plugin(ContinuumNormalization, {
    python: await peerScript(answers), maxFrameBytes: 4096, maxGrams: 1_000, timeoutMs, untaggedLimit: 2,
    ...(maxPendingRequests === undefined ? {} : { maxPendingRequests }),
  })
  const ranker = ctx.get('continuumTextRanker')
  if (ranker === undefined) throw new Error('provider did not register')
  if (!('indexDocument' in ranker) || !('rankStored' in ranker) || !('fuse' in ranker)) {
    throw new Error('provider did not register the hybrid ranker operations')
  }
  return { ranker: ranker as ContinuumHybridTextRanker, ctx }
}

const record: MemoryRecord = {
  id: MemoryId('record-a'), revision: 3, kind: 'fact', scope: 'workspace', content: 'migration friday',
  sourceRefs: [{ sessionId: 's' as never, eventSeq: 0 as never }], status: 'active',
}
const selector: SnapshotSelector = { userPartition: 'longmemeval', algorithmVersion: 'v1', indexPath: '/tmp/continuum-bm25.sqlite', scopes: ['workspace'], snapshotVersion: 7 }
const limits: HybridRankingLimits = {
  maxPool: 16, maxRerankCandidates: 8, maxCandidates: 4, routeAbove: 16, rrfK: 60,
  bm25K1: 1.2, bm25B: 0.75, maxQueryTermsPerStatement: 32, queryCacheEntries: 64,
  maxPostingRows: 1_000, maxSourceSpansPerTerm: 8, protectLexicalRecall: true,
}
const contribution: DocumentContribution = {
  algorithmVersion: 'v1', unicodeVersion: '15.1.0', regexVersion: '2024.11.6',
  lengths: { 2: 3, 3: 2, 4: 1, 5: 0, 6: 0, 7: 0, 8: 0 },
  postings: [{ order: 2, term: 'mi', tf: 2, spans: [{ start: 0, end: 2 }] }],
  complete: false, unexamined: [{ start: 10, end: 20, reason: 'max-grams' }],
}
const draft = {
  version: 1, snapshotVersion: 7,
  directRoutes: [
    { routeId: '2', rows: [{ key: { recordId: 'record-a', revision: 3 }, score: 1.5, rank: 1, matchedTerms: ['mi'], sourceSpans: [{ start: 0, end: 2 }] }] },
    { routeId: '3', rows: [] }, { routeId: '4', rows: [] }, { routeId: '5', rows: [] },
    { routeId: '6', rows: [] }, { routeId: '7', rows: [] }, { routeId: '8', rows: [] },
  ],
  metadataRoute: { routeId: 'metadata', rows: [{ key: { recordId: 'record-a', revision: 3 }, score: 0.5, rank: 1, matchedTerms: [], sourceSpans: [] }] },
  candidateKeys: [{ recordId: 'record-a', revision: 3 }],
  unranked: [{ key: { recordId: 'record-b', revision: 1 }, reason: 'no-window-match' }],
  budgetDrops: [{ routeId: '2', reason: 'route-capacity' }],
  unsettled: [{ scope: 'workspace', reason: 'pending-transition' }],
}
const fusion = {
  version: 1,
  fusedCases: [{ recordId: 'record-a', revision: 3, fusedRank: 1, fusedScore: 0.0327869, routeContributions: { 2: 0.0163934, metadata: 0.016129 } }],
  unranked: [{ key: { recordId: 'record-b', revision: 1 }, reason: 'no-fusion-contribution' }],
}

describe('stored ranking adapter', () => {
  it('indexes a document and keeps the worker unexamined range', async () => {
    const { ranker } = await adapter({ 'continuum.indexDocument': contribution })
    await expect(ranker.indexDocument(record, new AbortController().signal)).resolves.toEqual(contribution)
  })

  it('decodes every direct route and the unranked bookkeeping', async () => {
    const { ranker } = await adapter({ 'continuum.rankStored': draft })
    const result = await ranker.rankStored(selector, 'migration', { metadata: [] }, limits, new AbortController().signal)
    expect(result.snapshotVersion).toBe(7)
    expect(result.directRoutes.map(route => route.routeId)).toEqual(['2', '3', '4', '5', '6', '7', '8'])
    expect(result.directRoutes[0]?.rows[0]?.key).toEqual({ recordId: 'record-a', revision: 3 })
    expect(result.unranked).toEqual([{ key: { recordId: 'record-b', revision: 1 }, reason: 'no-window-match' }])
    expect(result.unsettled).toEqual([{ scope: 'workspace', reason: 'pending-transition' }])
  })

  it('fuses routes and returns the cases plus unranked reasons', async () => {
    const { ranker } = await adapter({ 'continuum.fuse': fusion })
    const result = await ranker.fuse(selector, [], limits, new AbortController().signal)
    expect(result.fusedCases[0]?.routeContributions).toEqual({ 2: 0.0163934, metadata: 0.016129 })
    expect(result.unranked).toEqual([{ key: { recordId: 'record-b', revision: 1 }, reason: 'no-fusion-contribution' }])
  })

  it('keeps the legacy rank response limited to fusedCases', async () => {
    const legacy = {
      version: 1, fusedCases: [{ ...fusion.fusedCases[0], routeContributions: { 2: 0.0163934 }, matchSpan: { start: 0, end: 2 } }],
      rankedRoutes: {}, unranked: [],
    }
    const { ranker } = await adapter({ 'continuum.rank': legacy })
    const result = await ranker.rank({ query: 'migration', corpus: [], candidates: [], topK: 4 }, new AbortController().signal)
    expect(result).toHaveLength(1)
    expect(result[0]?.routeContributions).toEqual({ 2: 0.0163934 })
    expect(result[0]?.matchSpan).toEqual({ start: 0, end: 2 })
  })

  it('rejects an out-of-range route id and a missing snapshot version', async () => {
    const badRoute = await adapter({ 'continuum.rankStored': { ...draft, directRoutes: [{ routeId: '9', rows: [] }] } })
    await expect(badRoute.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow('Invalid Continuum route id')
    const noSnapshot = await adapter({ 'continuum.rankStored': { ...draft, snapshotVersion: undefined } })
    await expect(noSnapshot.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow('Invalid Continuum snapshot version')
  })

  it('rejects a negative contribution and an illegal unranked reason', async () => {
    const negative = await adapter({ 'continuum.fuse': { ...fusion, fusedCases: [{ ...fusion.fusedCases[0], routeContributions: { 2: -1 } }] } })
    await expect(negative.ranker.fuse(selector, [], limits, new AbortController().signal)).rejects.toThrow('Invalid Continuum rank contribution')
    const illegal = await adapter({ 'continuum.rankStored': { ...draft, unranked: [{ recordId: 'x', revision: 1, reason: 'made-up' }] } })
    await expect(illegal.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow('Invalid Continuum unranked reason')
  })

  it('keeps immediate rejection by default and bounds queued work without cancelling the owner', async () => {
    const signal = new AbortController().signal
    const immediate = await adapter({ 'continuum.indexDocument': contribution })
    const first = immediate.ranker.indexDocument(record, signal)
    await expect(immediate.ranker.indexDocument(record, signal)).rejects.toThrow('busy')
    await expect(first).resolves.toEqual(contribution)

    const { ranker } = await adapter({ 'continuum.indexDocument': contribution, 'continuum.rankStored': draft }, 3000, 2)
    const active = ranker.indexDocument(record, signal)
    const controller = new AbortController()
    const queued = ranker.rankStored(selector, 'migration', { metadata: [] }, limits, controller.signal)
    await expect(ranker.indexDocument(record, signal)).rejects.toThrow('busy')
    controller.abort(new Error('cancel this search'))
    await expect(queued).rejects.toThrow('cancelled')
    const next = ranker.rankStored(selector, 'migration', { metadata: [] }, limits, signal)
    await expect(active).resolves.toEqual(contribution)
    await expect(next).resolves.toMatchObject({ snapshotVersion: 7 })
  })

  it('closes queued requests without starting a replacement after disposal', async () => {
    const { ranker, ctx } = await adapter({ 'continuum.indexDocument': 'hang' }, 3000, 2)
    const signal = new AbortController().signal
    const settled = Promise.allSettled([ranker.indexDocument(record, signal), ranker.indexDocument(record, signal)])
    await ctx.fiber.dispose()
    for (const outcome of await settled) {
      expect(outcome.status).toBe('rejected')
      if (outcome.status === 'rejected') expect(String(outcome.reason)).toContain('disposed')
    }
  })

  it('names caller cancellation and the configured timeout', async () => {
    const cancelled = await adapter({ 'continuum.rankStored': 'hang' })
    const controller = new AbortController()
    const pending = cancelled.ranker.rankStored(selector, 'q', { metadata: [] }, limits, controller.signal)
    controller.abort(new Error('caller left'))
    await expect(pending).rejects.toThrow('cancelled')
    const timedIt = await adapter({ 'continuum.rankStored': 'hang' }, 50)
    await expect(timedIt.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow('timed out')
  })

  it('reports worker exit and refuses a request after disposal', async () => {
    const exiting = await adapter({ 'continuum.rankStored': 'stderr-exit' })
    await expect(exiting.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow()
    const closing = await adapter({ 'continuum.rankStored': draft })
    await closing.ctx.fiber.dispose()
    await expect(closing.ranker.rankStored(selector, 'q', { metadata: [] }, limits, new AbortController().signal)).rejects.toThrow('Continuum ranker is closed')
  })
})
