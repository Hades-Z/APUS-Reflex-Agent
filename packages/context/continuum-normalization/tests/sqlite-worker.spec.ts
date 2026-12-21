import { afterEach, describe, expect, it } from 'vitest'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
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
  const source = '/home/Project/Harness/APUS-Reflex-Agent/python/continuum-normalization/src'
  const dependencies = '/tmp/lm-judge-venv/lib/python3.12/site-packages'
  const program = `import sys; sys.path[:0] = [${JSON.stringify(source)}, ${JSON.stringify(dependencies)}]; from dsh_continuum_normalization.worker import main; main()`
  const launcher = join(root, 'python-worker')
  await writeFile(launcher, `#!/bin/sh\nshift 4\nexec /usr/local/bin/python3 -I -B -c '${program}' "$@"\n`, { mode: 0o755 })
  return launcher
}

const limits: HybridRankingLimits = {
  maxPool: 16, maxRerankCandidates: 8, maxCandidates: 4, routeAbove: 16, rrfK: 60,
  bm25K1: 1.2, bm25B: 0.75, maxQueryTermsPerStatement: 32, queryCacheEntries: 64,
  maxPostingRows: 1_000, maxSourceSpansPerTerm: 8, protectLexicalRecall: true,
}

describe('real Python worker and Node SQLite store', () => {
  it('commits all sixteen concurrent session writes with the correct per-record terms', async () => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-parallel-'))
    roots.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(LocalSubprocessRuntime)
    await ctx.plugin(ContinuumNormalization, {
      python: await pythonLauncher(root), maxFrameBytes: 1024 * 1024, maxGrams: 10_000,
      timeoutMs: 3_000, untaggedLimit: 2, maxPendingRequests: 16,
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
  })
})
