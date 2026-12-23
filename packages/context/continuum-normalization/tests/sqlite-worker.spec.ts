import { afterEach, describe, expect, it, vi } from 'vitest'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import LocalSubprocessRuntime from '@deepseek-ai/dsh-subprocess-local'
import { SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import { MemoryId, type MemoryRecord } from '@deepseek-ai/dsh-continuum/src/records.ts'
import { ContinuumMemoryIndexStore } from '@deepseek-ai/dsh-continuum/src/bm25-store.ts'
import type { HybridRankingLimits, IndexWrite, SnapshotSelector } from '@deepseek-ai/dsh-continuum/src/bm25-types.ts'
import ContinuumNormalization from '../src/index.ts'

const contexts: Context[] = []
const stores: ContinuumMemoryIndexStore[] = []
const roots: string[] = []

afterEach(async () => {
  await Promise.all(stores.splice(0).map(store => store.close(100)))
  await Promise.all(contexts.splice(0).map(ctx => ctx.fiber.dispose()))
  await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true })))
})

/** Launch the real source worker under Python isolated mode without installing a package. */
async function pythonLauncher(root: string): Promise<string> {
  const source = fileURLToPath(new URL('../../../../python/continuum-normalization/src/', import.meta.url))
  const program = `import sys; sys.path.insert(0, ${JSON.stringify(source)}); from dsh_continuum_normalization.worker import main; main()`
  await writeFile(join(root, 'worker.py'), program)
  const launcher = join(root, 'python-worker')
  await writeFile(launcher, '#!/bin/sh\nshift 4\nexec python3 -I -B "$(dirname "$0")/worker.py" "$@"\n', { mode: 0o755 })
  return launcher
}

const limits: HybridRankingLimits = {
  maxPool: 16, maxRerankCandidates: 8, maxCandidates: 4, routeAbove: 16, rrfK: 60,
  bm25K1: 1.2, bm25B: 0.75, maxQueryTermsPerStatement: 32, queryCacheEntries: 64,
  maxPostingRows: 1_000, maxSourceSpansPerTerm: 8, protectLexicalRecall: true,
}

describe('real Python worker and Node SQLite store', () => {
  it('receives a large index over several bounded pages in source order without losing positions', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-index-pages-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, {
      python: await pythonLauncher(root), maxFrameBytes: 65_536, maxGrams: 2_000, timeoutMs: 3_000, untaggedLimit: 2,
    })
    const ranker = ctx.get('continuumTextRanker')
    if (!(ranker instanceof ContinuumNormalization)) throw new Error('provider did not register')
    const content = Array.from({ length: 155 }, (_, i) => String.fromCharCode(0x4e00 + i)).join('')
    const record: MemoryRecord = { id: MemoryId('pages'), revision: 1, kind: 'fact', scope: 'workspace', content,
      status: 'active', sourceRefs: [{ sessionId: SessionId('worker'), eventSeq: SessionSeq(1) }] }
    const result = await ranker.indexDocument(record, new AbortController().signal)
    expect(result.complete).toBe(true)
    expect(result.postings).toEqual(Array.from({ length: 7 }, (_, i) => i + 2).flatMap(order =>
      Array.from({ length: 156 - order }, (_, start) => ({
        order, term: content.slice(start, start + order), tf: 1, spans: [{ start, end: start + order }],
      }))))
  })

  it.each([1, 3])('commits sixteen session writes with the correct terms using %i workers', async (workerCount) => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-parallel-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, {
      python: await pythonLauncher(root), maxFrameBytes: 1024 * 1024, maxGrams: 10_000,
      timeoutMs: 3_000, untaggedLimit: 2, maxPendingRequests: 16, workerCount,
    })
    const ranker = ctx.get('continuumTextRanker')
    if (!(ranker instanceof ContinuumNormalization)) throw new Error('provider did not register')
    const writes: IndexWrite[] = Array.from({ length: 16 }, (_, i) => {
      const sessionId = SessionId(`s-${i}`)
      const eventSeq = SessionSeq(1)
      return {
        userPartition: 'group',
        record: { id: MemoryId(`entry-${i}`), revision: 1, kind: 'fact', scope: 'workspace',
          content: `entry ${String.fromCharCode(97 + i)}z`, status: 'active', sourceRefs: [{ sessionId, eventSeq }] },
        attribution: { writeId: `write-${i}`, attemptId: `attempt-${i}`, origin: 'user-message' },
        sources: [{ sessionId, eventSeq, time: 1000, turn: 1, step: 1, rootSessionId: sessionId, partition: 'workspace' }],
      }
    })
    const outcomes = await Promise.allSettled(writes.map(write => ranker.indexDocument(write.record, new AbortController().signal)))
    expect(outcomes.filter(r => r.status === 'rejected').map(r => String(r.reason))).toEqual([])
    const path = join(root, 'index.sqlite')
    let store: ContinuumMemoryIndexStore | undefined
    for (const [i, outcome] of outcomes.entries()) {
      if (outcome.status === 'rejected') throw outcome.reason
      const write = writes[i]!
      expect(outcome.value.postings.map(p => [p.order, p.term])).toEqual([[2, write.record.content]])
      if (!store) {
        store = new ContinuumMemoryIndexStore({ userPartition: 'group', algorithm: outcome.value, path })
        stores.push(store)
        await store.open()
      }
      expect(await store.enqueue(write, outcome.value)).toMatchObject({ recordId: write.record.id, revision: 1, snapshotVersion: i + 1 })
    }
    expect((await store!.readQueryState(['workspace'])).activeRecords).toBe(16)
  })

  it('measures actual Python work apart from startup, transfer and decoding on reused workers', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-timing-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, { python: await pythonLauncher(root), maxPendingRequests: 3,
      workerCount: 2, reservedQueryWorkers: 1 })
    const ranker = ctx.get('continuumTextRanker')
    if (!(ranker instanceof ContinuumNormalization)) throw new Error('provider did not register')
    const signal = new AbortController().signal
    const document: MemoryRecord = { id: MemoryId('timing'), revision: 1, kind: 'fact', scope: 'workspace',
      content: 'violet ink', status: 'active', sourceRefs: [{ sessionId: SessionId('private'), eventSeq: SessionSeq(1) }] }
    const calls = vi.spyOn(process.stderr, 'write')
    vi.stubEnv('DSH_HISTORY_DIAGNOSTICS', '1')
    try {
      const rank = () => ranker.rank({ query: 'violet ink', topK: 1, corpus: [{ recordId: 'timing', revision: 1, content: document.content }],
        candidates: [{ recordId: 'timing', revision: 1 }] }, signal)
      const [indexed, ranked] = await Promise.all([ranker.indexDocument(document, signal), rank()])
      expect(indexed.complete).toBe(true)
      expect(ranked[0]?.recordId).toBe('timing')
      await rank()
      const reports = calls.mock.calls.map(args => String(args[0])).filter(text => text.startsWith('DSH_HISTORY_DIAG_RANKER '))
      expect(reports).toHaveLength(3)
      for (const report of reports) {
        expect(report).not.toContain(document.content)
        const timing = JSON.parse(report.slice(report.indexOf('{'))) as Record<string, number | string>
        expect(timing).toMatchObject({ outcome: 'ok', restarts: 0 })
        for (const field of ['pythonMs', 'decodeMs', 'queueMs', 'startupMs', 'totalMs']) expect(timing[field]).toBeGreaterThanOrEqual(0)
        if (process.platform === 'linux') expect(timing.returnMs).toBeGreaterThanOrEqual(0)
      }
      expect(reports.at(-1)).toContain('"startupMs":0')
    } finally {
      calls.mockRestore()
      vi.unstubAllEnvs()
    }
  })

  it.runIf(process.platform === 'linux')('uses the worker finish time after a Node pause without bypassing the total budget', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-paused-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, {
      python: await pythonLauncher(root), timeoutMs: 200, startupTimeoutMs: 1000, requestTimeoutMs: 1200,
    })
    const ranker = ctx.get('continuumTextRanker')
    if (!(ranker instanceof ContinuumNormalization)) throw new Error('provider did not register')
    const signal = new AbortController().signal
    const sessionId = SessionId('paused')
    const eventSeq = SessionSeq(1)
    const record: MemoryRecord = { id: MemoryId('r'), revision: 1, kind: 'fact', scope: 'workspace',
      status: 'active', content: 'violet ink', sourceRefs: [{ sessionId, eventSeq }] }
    const algorithm = await ranker.indexDocument(record, signal)
    const indexPath = join(root, 'index.sqlite')
    const store = new ContinuumMemoryIndexStore({ path: indexPath, userPartition: 'u', algorithm })
    stores.push(store)
    await store.open()
    const { snapshotVersion } = await store.enqueue({ userPartition: 'u', record,
      attribution: { writeId: 'w', attemptId: 'a', origin: 'user-message' },
      sources: [{ sessionId, eventSeq, time: 1000, turn: 1, step: 1, rootSessionId: sessionId, partition: 'workspace' }],
    }, algorithm)
    const read = (owner = signal) => ranker.rankStored({ userPartition: 'u', indexPath, snapshotVersion, scopes: ['workspace'],
      algorithmVersion: algorithm.algorithmVersion }, 'violet ink', { metadata: [] }, limits, owner)
    const paused = async (ms: number) => {
      // Block in the check phase so the overdue timer runs before the next poll of the worker pipe.
      await new Promise<void>(resolve => setImmediate(resolve))
      const pending = read()
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
      return pending
    }
    const started = vi.spyOn(LocalSubprocessRuntime.prototype, 'spawn')
    const calls = vi.spyOn(process.stderr, 'write')
    vi.stubEnv('DSH_HISTORY_DIAGNOSTICS', '1')
    try {
      expect((await paused(350)).candidateKeys).toEqual([{ recordId: 'r', revision: 1 }])
      expect(started.mock.calls.length).toBe(0)
      const reports = calls.mock.calls.map(args => String(args[0])).filter(line => line.startsWith('DSH_HISTORY_DIAG_RANKER '))
      expect(reports).toHaveLength(1)
      const timing = JSON.parse(reports[0]!.slice(reports[0]!.indexOf('{'))) as Record<string, number | string>
      expect(timing).toMatchObject({ outcome: 'ok', attempt: 1, restarts: 0 })
      expect(timing.pythonMs).toBeLessThan(200)
      expect(timing.returnMs).toBeGreaterThan(100)
      expect(timing.timerLagMs).toBeGreaterThan(100)
      vi.stubEnv('DSH_HISTORY_DIAGNOSTICS', '0')
      expect((await paused(350)).candidateKeys).toEqual([{ recordId: 'r', revision: 1 }])
      await expect(paused(1250)).rejects.toThrow('overall deadline')
      expect((await read()).candidateKeys).toEqual([{ recordId: 'r', revision: 1 }])
      expect(started.mock.calls.length).toBe(0)
      const owner = new AbortController()
      const cancelled = read(owner.signal)
      owner.abort()
      await expect(cancelled).rejects.toThrow('cancelled')
    } finally {
      started.mockRestore()
      calls.mockRestore()
      vi.unstubAllEnvs()
    }
  })

  it('indexes, persists, recalls and fuses the same record revision', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-real-worker-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, {
      python: await pythonLauncher(root), maxFrameBytes: 1024 * 1024, maxGrams: 10_000,
      timeoutMs: 3_000, untaggedLimit: 2,
    })
    const ranker = ctx.get('continuumTextRanker')
    if (!(ranker instanceof ContinuumNormalization)) throw new Error('provider did not register')

    const record: MemoryRecord = {
      id: MemoryId('record-a'), revision: 1, kind: 'fact', scope: 'workspace',
      content: 'red green red green', status: 'active',
      sourceRefs: [{ sessionId: SessionId('session-a'), eventSeq: SessionSeq(1) }],
    }
    const other: MemoryRecord = {
      ...record, id: MemoryId('record-b'), content: 'red green blue yellow',
      sourceRefs: [{ sessionId: SessionId('session-a'), eventSeq: SessionSeq(2) }],
    }
    const signal = new AbortController().signal
    const contribution = await ranker.indexDocument(record, signal)
    const otherContribution = await ranker.indexDocument(other, signal)
    const path = join(root, 'index.sqlite')
    const store = new ContinuumMemoryIndexStore({ userPartition: 'user-a', algorithm: contribution, path })
    stores.push(store)
    await store.open()
    const write: IndexWrite = {
      userPartition: 'user-a', record,
      attribution: { writeId: 'write-a', attemptId: 'attempt-a', origin: 'user-message' },
      sources: [{
        sessionId: SessionId('session-a'), eventSeq: SessionSeq(1), time: 1_000,
        turn: 1, step: 1, rootSessionId: SessionId('session-a'), partition: 'workspace',
      }],
    }
    const first = await store.enqueue(write, contribution)
    expect(first).toMatchObject({ recordId: 'record-a', revision: 1, snapshotVersion: 1 })
    const committed = await store.enqueue({
      ...write, record: other,
      attribution: { writeId: 'write-b', attemptId: 'attempt-b', origin: 'user-message' },
      sources: [{
        sessionId: SessionId('session-a'), eventSeq: SessionSeq(2), time: 2_000,
        turn: 2, step: 1, rootSessionId: SessionId('session-a'), partition: 'workspace',
      }],
    }, otherContribution)
    expect(committed).toMatchObject({ recordId: 'record-b', revision: 1, snapshotVersion: 2 })

    const selector: SnapshotSelector = {
      userPartition: 'user-a', algorithmVersion: contribution.algorithmVersion,
      indexPath: path, scopes: ['workspace'], snapshotVersion: committed.snapshotVersion,
    }
    const draft = await ranker.rankStored(selector, 'red green', { metadata: [{ kinds: ['fact'] }] }, limits, signal)
    expect(draft.snapshotVersion).toBe(committed.snapshotVersion)
    expect(draft.candidateKeys).toEqual([{ recordId: 'record-a', revision: 1 }, { recordId: 'record-b', revision: 1 }])
    expect(draft.directRoutes.find(route => route.routeId === '2')?.rows[0]?.key).toEqual({ recordId: 'record-a', revision: 1 })
    expect(draft.metadataRoute.rows[0]?.key).toEqual({ recordId: 'record-a', revision: 1 })

    const fused = await ranker.fuse(selector, [draft.metadataRoute, ...draft.directRoutes], limits, signal)
    expect(fused.fusedCases[0]).toMatchObject({ recordId: 'record-a', revision: 1, fusedRank: 1 })
    expect(fused.fusedCases[0]?.routeContributions).toHaveProperty('2')
    expect(fused.fusedCases[0]?.routeContributions).toHaveProperty('metadata')

    const pinned = await store.readScopedQueryState(['workspace'])
    const starts = vi.spyOn(LocalSubprocessRuntime.prototype, 'spawn')
    const scoped = { ...selector, scopeFingerprint: pinned.scopeFingerprint }
    const third = { ...write, record: { ...record, id: MemoryId('outside'), scope: 'private' } }
    await store.enqueue(third, contribution)
    const current = await ranker.rankStored(scoped, 'red green', { metadata: [{ kinds: ['fact'] }] }, limits, signal)
    expect(current).toEqual(draft)
    const stale = { code: -32041, message: 'Continuum snapshot changed' }
    await expect(ranker.rankStored(selector, 'red green', { metadata: [] }, limits, signal)).rejects.toMatchObject(stale)
    await store.applyTags({ key: { recordId: 'record-a', revision: 1 }, userPartition: 'user-a', scope: 'workspace',
      tags: ['new'], taxonomy: { version: 'v1', sha256: 'a'.repeat(64) }, complete: true })
    await expect(ranker.rankStored(scoped, 'red green', { metadata: [] }, limits, signal)).rejects.toMatchObject(stale)
    const fresh = await store.readScopedQueryState(['workspace'])
    const retry = await ranker.rankStored({ ...selector, ...fresh }, 'red green', { metadata: [] }, limits, signal)
    expect(retry.snapshotVersion).toBe(fresh.snapshotVersion)
    expect(retry.candidateKeys).toEqual(draft.candidateKeys)
    expect(starts).not.toHaveBeenCalled()
    starts.mockRestore()
  })
})
