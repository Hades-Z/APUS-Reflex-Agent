/**
 * Independent SQLite tests for automatic batching of adjacent writes in
 * ContinuumMemoryIndexStore: transaction/WAL reduction, per-write isolation,
 * commit-before-resolve, read barrier, identity/version order and recovery.
 */
import { afterEach, describe, expect, it } from 'vitest'
import { DatabaseSync } from 'node:sqlite'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { SessionId, SessionSeq } from '@deepseek-ai/dsh-session'
import type { DocumentContribution, IndexWrite, WindowOrder } from '../src/bm25-types.ts'
import { MemoryId, type MemoryRecord } from '../src/records.ts'
import { ContinuumMemoryIndexStore, type Bm25StoreOptions } from '../src/bm25-store.ts'

const roots: string[] = []
const stores: ContinuumMemoryIndexStore[] = []

afterEach(async () => {
  await Promise.all(stores.splice(0).map(store => store.close(50)))
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true })
})

const ALGORITHM = { algorithmVersion: 'algo-1', unicodeVersion: '15.0.0', regexVersion: 'rust-1' }
const WINDOWS: readonly WindowOrder[] = [2, 3, 4, 5, 6, 7, 8]
const TAXONOMY = { version: 't1', sha256: 'f'.repeat(64) }

async function newStore(
  overrides: Partial<Bm25StoreOptions> = {},
): Promise<{ store: ContinuumMemoryIndexStore; path: string }> {
  const root = await mkdtemp(join(tmpdir(), 'dsh-continuum-bm25-batch-'))
  roots.push(root)
  const path = join(root, 'index.sqlite')
  const store = new ContinuumMemoryIndexStore({
    userPartition: 'user-a', algorithm: ALGORITHM, path, ...overrides,
  })
  stores.push(store)
  return { store, path }
}

function source(session: string, seq: number, time: number) {
  return { sessionId: SessionId(session), eventSeq: SessionSeq(seq), time }
}

function record(id: string, content: string, overrides: Partial<MemoryRecord> = {}): MemoryRecord {
  return {
    id: MemoryId(id), revision: 1, kind: 'fact', scope: 'scope-a', content, status: 'active',
    sourceRefs: [source('s-1', 1, 1_000)], ...overrides,
  }
}

function contribution(content: string): DocumentContribution {
  const lengths = Object.fromEntries(WINDOWS.map(order => [order, content.length])) as Record<WindowOrder, number>
  const terms = [...new Set(content.match(/.{1,2}/gu) ?? [])].filter(term => term.trim().length > 0)
  return {
    ...ALGORITHM,
    lengths,
    postings: terms.flatMap(term => [2, 3].map(order => ({
      order: order as WindowOrder,
      term,
      tf: 1,
      spans: [{ start: content.indexOf(term), end: content.indexOf(term) + term.length }],
    }))),
    complete: true,
    unexamined: [],
  }
}

function write(
  id: string,
  content: string,
  session = 's-1',
  seq = 1,
  overrides: { record?: Partial<MemoryRecord> } = {},
): IndexWrite {
  return {
    userPartition: 'user-a',
    record: record(id, content, { sourceRefs: [source(session, seq, 1_000 + seq)], ...overrides.record }),
    attribution: { writeId: `write-${id}`, attemptId: `attempt-${id}`, origin: 'user-message' },
    sources: [{ ...source(session, seq, 1_000 + seq), partition: 'scope-a' }],
  }
}

async function walBytes(path: string): Promise<number> {
  try {
    return (await stat(`${path}-wal`)).size
  } catch {
    return 0
  }
}

function txCounter(): { immediate: number; commits: number; restore: () => void } {
  const original = Object.getOwnPropertyDescriptor(DatabaseSync.prototype, 'exec')?.value as DatabaseSync['exec']
  const state = { immediate: 0, commits: 0 }
  DatabaseSync.prototype.exec = function patched(this: DatabaseSync, sql: string) {
    if (/^\s*BEGIN\s+IMMEDIATE\s*;?\s*$/i.test(sql)) state.immediate += 1
    if (/^\s*COMMIT\s*;?\s*$/i.test(sql)) state.commits += 1
    original.call(this, sql)
  }
  return {
    get immediate() { return state.immediate },
    get commits() { return state.commits },
    restore: () => { DatabaseSync.prototype.exec = original },
  }
}

describe('ContinuumMemoryIndexStore write batching', () => {
  it('coalesces concurrent multi-session writes issued in the same event-loop turn', async () => {
    const { store, path } = await newStore()
    await store.open()
    const counter = txCounter()
    try {
      const sessions = 8
      const perSession = 3
      const writes = Array.from({ length: sessions }, (_, sessionIndex) =>
        Array.from({ length: perSession }, (_, index) => ({ sessionIndex, index })))
        .flat()
      const results = await Promise.all(writes.map(({ sessionIndex, index }) => {
        const id = `m-${sessionIndex}-${index}`
        return store.enqueue(
          write(id, `session ${sessionIndex} memory ${index}`, `session-${sessionIndex}`, index + 1),
          contribution(`session ${sessionIndex} memory ${index}`),
        )
      }))
      expect(counter.commits).toBeLessThan(writes.length)
      expect(counter.immediate).toBeLessThan(writes.length)
      expect(new Set(results.map(result => result.snapshotVersion)).size).toBe(writes.length)
      const snapshot = await store.readSnapshot(['scope-a'])
      expect(snapshot.documents).toHaveLength(writes.length)
      expect(snapshot.snapshotVersion).toBe(writes.length)
      const commitsBefore = counter.commits
      const more = await Promise.all(Array.from({ length: 4 }, (_, index) => store.enqueue(
        write(`m-extra-${index}`, `extra ${index}`, `session-extra-${index}`, 1),
        contribution(`extra ${index}`),
      )))
      expect(counter.commits - commitsBefore).toBeLessThan(4)
      expect(more.map(result => result.snapshotVersion)).toEqual([1, 2, 3, 4].map(n => writes.length + n))
    } finally {
      counter.restore()
    }
    const wal = await walBytes(path)
    expect(wal).toBeGreaterThan(0)
  })

  it('resolves each write only after commit is visible to an independent connection', async () => {
    const { store, path } = await newStore()
    await store.open()
    const reader = new DatabaseSync(path, { readOnly: true })
    const counter = txCounter()
    try {
      const seen: Array<{ id: string; commits: number; visible: number }> = []
      const writes = Array.from({ length: 6 }, (_, index) => store.enqueue(
        write(`m-${index}`, `visible ${index}`, `session-${index}`, 1),
        contribution(`visible ${index}`),
      ).then((result) => {
        const row = reader.prepare('SELECT status FROM bm25_documents WHERE user_id = ? AND record_id = ? AND revision = 1')
          .get('user-a', result.recordId) as { status: string } | undefined
        seen.push({ id: result.recordId, commits: counter.commits, visible: row === undefined ? 0 : 1 })
        return result
      }))
      await Promise.all(writes)
      expect(seen).toHaveLength(6)
      for (const item of seen) expect(item.visible).toBe(1)
      const afterFirst = seen[0]!.commits
      expect(afterFirst).toBeGreaterThanOrEqual(1)
    } finally {
      counter.restore()
      reader.close()
    }
  })

  it('keeps write order and per-write snapshot versions when mixed write kinds batch together', async () => {
    const { store } = await newStore()
    await store.open()
    const counter = txCounter()
    try {
      const first = store.enqueue(write('m-1', 'alpha beta', 'session-a', 1), contribution('alpha beta'))
      const tags = store.applyTags({
        userPartition: 'user-a', scope: 'scope-a', key: { recordId: MemoryId('m-1'), revision: 1 },
        taxonomy: TAXONOMY, tags: ['person'], complete: true,
      })
      const second = store.enqueue(write('m-2', 'alpha gamma', 'session-b', 1), contribution('alpha gamma'))
      const superseded = store.transition(
        write('m-1', 'alpha beta', 'session-a', 1, { record: { revision: 2, status: 'superseded' } }),
        contribution('alpha beta'),
        { recordId: MemoryId('m-1'), revision: 1 },
      )
      const recall = store.recordRecall({
        recallId: 'r-1', sessionId: SessionId('session-a'), snapshotVersion: 1, payloadJson: '{}',
      })
      const [r1, rTags, r2, rTransition] = await Promise.all([first, tags, second, superseded, recall])
      expect(counter.immediate).toBeLessThan(5)
      expect(r1).toMatchObject({ recordId: 'm-1', revision: 1, deduplicated: false, snapshotVersion: 1 })
      expect(rTags.snapshotVersion).toBe(2)
      expect(r2).toMatchObject({ recordId: 'm-2', revision: 1, deduplicated: false, snapshotVersion: 3 })
      expect(rTransition).toMatchObject({ recordId: 'm-1', revision: 2, deduplicated: false, snapshotVersion: 4 })
      const snapshot = await store.readSnapshot(['scope-a'])
      expect(snapshot.snapshotVersion).toBe(4)
      expect(snapshot.documents.map(document => `${document.key.recordId}@${document.key.revision}`)).toEqual(['m-2@1'])
      expect(await store.readRecall('r-1')).toMatchObject({ snapshotVersion: 1 })
    } finally {
      counter.restore()
    }
  })

  it('isolates a single failing write so other batched writes still commit without pollution', async () => {
    const { store } = await newStore()
    await store.open()
    const before = await store.enqueue(write('m-0', 'base'), contribution('base'))
    const base = contribution('good')
    const broken: DocumentContribution = {
      ...base, postings: [...base.postings, { order: 2, term: 'bad', tf: 0, spans: [] }],
    }
    const results = await Promise.allSettled([
      store.enqueue(write('m-1', 'good', 'session-a', 1), contribution('good')),
      store.enqueue(write('m-bad', 'broken', 'session-b', 1), broken),
      store.enqueue(write('m-2', 'good too', 'session-c', 1), contribution('good too')),
      store.applyTags({
        userPartition: 'user-a', scope: 'scope-a', key: { recordId: MemoryId('m-1'), revision: 1 },
        taxonomy: TAXONOMY, tags: ['person'], complete: true,
      }),
    ])
    expect(results[0].status).toBe('fulfilled')
    expect(results[1].status).toBe('rejected')
    if (results[1].status === 'rejected') expect(results[1].reason).toMatchObject({ code: 'settle-failed' })
    expect(results[2].status).toBe('fulfilled')
    expect(results[3].status).toBe('fulfilled')
    const snapshot = await store.readSnapshot(['scope-a'])
    expect(snapshot.documents.map(document => `${document.key.recordId}@${document.key.revision}`).sort())
      .toEqual(['m-0@1', 'm-1@1', 'm-2@1'])
    expect(snapshot.postings.some(posting => posting.term === 'bad')).toBe(false)
    expect(snapshot.tags).toHaveLength(1)
    expect(snapshot.snapshotVersion).toBe(before.snapshotVersion + 3)
    // The failed identity can be written later without absorbing state from the failed attempt.
    const repaired = await store.enqueue(write('m-bad', 'repaired', 'session-b', 2), contribution('repaired'))
    expect(repaired).toMatchObject({ recordId: 'm-bad', revision: 1, deduplicated: false, snapshotVersion: 5 })
  })

  it('keeps the failed checkpoint of an incomplete contribution beside other writes in one batch', async () => {
    const { store } = await newStore()
    await store.open()
    const incomplete: DocumentContribution = { ...contribution('incomplete'), complete: false }
    const results = await Promise.allSettled([
      store.enqueue(write('m-1', 'complete', 'session-a', 1), contribution('complete')),
      store.enqueue(write('m-inc', 'incomplete', 'session-b', 1), incomplete),
      store.enqueue(write('m-2', 'after', 'session-c', 1), contribution('after')),
    ])
    expect(results[0].status).toBe('fulfilled')
    expect(results[1].status).toBe('rejected')
    if (results[1].status === 'rejected') expect(results[1].reason).toMatchObject({ code: 'incomplete-contribution' })
    expect(results[2].status).toBe('fulfilled')
    const db = new DatabaseSync(store.path, { readOnly: true })
    const checkpoint = db.prepare('SELECT status FROM bm25_checkpoints WHERE user_id = ? AND record_id = ?')
      .get('user-a', 'm-inc') as { status: string } | undefined
    const documents = db.prepare('SELECT record_id FROM bm25_documents WHERE user_id = ? AND record_id = ?')
      .all('user-a', 'm-inc')
    db.close()
    expect(checkpoint?.status).toBe('failed')
    expect(documents).toHaveLength(0)
    const snapshot = await store.readSnapshot(['scope-a'])
    expect(snapshot.documents.map(document => document.key.recordId).sort()).toEqual(['m-1', 'm-2'])
  })

  it('rolls back only a write whose verify guard was cancelled mid-batch', async () => {
    const { store } = await newStore()
    await store.open()
    let authorized = true
    const results = await Promise.allSettled([
      store.enqueue(write('m-1', 'first', 'session-a', 1), contribution('first')),
      store.enqueue(
        write('m-cancel', 'cancelled', 'session-b', 1), contribution('cancelled'),
        () => { authorized = false; return authorized },
      ),
      store.enqueue(write('m-2', 'second', 'session-c', 1), contribution('second')),
    ])
    expect(results[0].status).toBe('fulfilled')
    expect(results[1].status).toBe('rejected')
    if (results[1].status === 'rejected') expect(results[1].reason).toMatchObject({ code: 'active-conflict' })
    expect(results[2].status).toBe('fulfilled')
    const snapshot = await store.readSnapshot(['scope-a'])
    expect(snapshot.documents.map(document => document.key.recordId).sort()).toEqual(['m-1', 'm-2'])
    expect(snapshot.snapshotVersion).toBe(2)
  })

  it('keeps reads as barriers that never join a write batch', async () => {
    const { store } = await newStore()
    await store.open()
    const first = store.enqueue(write('m-1', 'one', 'session-a', 1), contribution('one'))
    const stateBetween = store.readQueryState(['scope-a'])
    const second = store.enqueue(write('m-2', 'two', 'session-b', 1), contribution('two'))
    const stateAfter = store.readQueryState(['scope-a'])
    const [r1, between, r2, after] = await Promise.all([first, stateBetween, second, stateAfter])
    expect(r1.snapshotVersion).toBe(1)
    expect(between).toEqual({ snapshotVersion: 1, activeRecords: 1 })
    expect(r2.snapshotVersion).toBe(2)
    expect(after).toEqual({ snapshotVersion: 2, activeRecords: 2 })
  })

  it('rejects every write of a batch that cannot begin and leaves prior state intact', async () => {
    const { store, path } = await newStore({ lockWaitMs: 100 })
    await store.enqueue(write('m-1', 'committed'), contribution('committed'))
    const other = new DatabaseSync(path)
    other.exec('PRAGMA busy_timeout = 0')
    other.exec('BEGIN IMMEDIATE')
    const settled = await Promise.allSettled([
      store.enqueue(write('m-2', 'blocked', 'session-a', 1), contribution('blocked')),
      store.enqueue(write('m-3', 'blocked too', 'session-b', 1), contribution('blocked too')),
    ])
    other.exec('ROLLBACK')
    other.close()
    expect(settled.every(result => result.status === 'rejected')).toBe(true)
    for (const result of settled) {
      if (result.status === 'rejected') expect(result.reason).toMatchObject({ code: 'busy-timeout' })
    }
    const snapshot = await store.readSnapshot(['scope-a'])
    expect(snapshot.documents.map(document => document.key.recordId)).toEqual(['m-1'])
    expect(snapshot.snapshotVersion).toBe(1)
    const next = await store.enqueue(write('m-2', 'after', 'session-a', 1), contribution('after'))
    expect(next.snapshotVersion).toBe(2)
  })

  it('keeps the queue bound while a batch is pending', async () => {
    const { store } = await newStore({ maxPendingWrites: 2 })
    const first = store.enqueue(write('m-1', 'first', 'session-a', 1), contribution('first'))
    const second = store.enqueue(write('m-2', 'second', 'session-b', 1), contribution('second'))
    await expect(store.enqueue(write('m-3', 'third', 'session-c', 1), contribution('third')))
      .rejects.toMatchObject({ code: 'queue-saturated' })
    await Promise.all([first, second])
    expect((await store.readSnapshot(['scope-a'])).documents).toHaveLength(2)
  })

  it('persists batched writes across close, reopen and recover', async () => {
    const { store, path } = await newStore()
    await store.open()
    await Promise.all(Array.from({ length: 6 }, (_, index) => store.enqueue(
      write(`m-${index}`, `persist ${index}`, `session-${index}`, 1),
      contribution(`persist ${index}`),
    )))
    await store.close()
    const reopened = new ContinuumMemoryIndexStore({ userPartition: 'user-a', algorithm: ALGORITHM, path })
    stores.push(reopened)
    const recovery = await reopened.recover()
    expect(recovery).toEqual({ snapshotVersion: 6, pending: 0 })
    const snapshot = await reopened.readSnapshot(['scope-a'])
    expect(snapshot.documents).toHaveLength(6)
  })

  it('matches baseline results for concurrent duplicate, replay and transition conflicts', async () => {
    const { store } = await newStore()
    await store.open()
    const duplicate = write('m-dup', 'same body', 'session-a', 1)
    const duplicates = await Promise.all(Array.from({ length: 5 }, (_, index) => store.enqueue(
      {
        ...duplicate,
        attribution: { writeId: `write-dup-${index}`, attemptId: `attempt-dup-${index}`, origin: 'user-message' },
      },
      contribution('same body'),
    )))
    expect(duplicates.filter(result => !result.deduplicated)).toHaveLength(1)
    expect(duplicates.every(result => result.recordId === 'm-dup' && result.snapshotVersion === 1)).toBe(true)
    const beforeConflict = store.enqueue(write('m-1', 'first', 'session-a', 2), contribution('first'))
    const conflicting = store.enqueue({
      ...write('m-1', 'second', 'session-b', 1),
      attribution: { writeId: 'write-conflict', attemptId: 'attempt-conflict', origin: 'user-message' },
    }, contribution('second'))
    const afterConflict = store.enqueue(write('m-2', 'third', 'session-c', 1), contribution('third'))
    const [ok1, bad, ok2] = await Promise.allSettled([beforeConflict, conflicting, afterConflict])
    expect(ok1.status).toBe('fulfilled')
    expect(bad.status).toBe('rejected')
    if (bad.status === 'rejected') expect(bad.reason).toMatchObject({ code: 'revision-conflict' })
    expect(ok2.status).toBe('fulfilled')
    expect(await store.state()).toMatchObject({ snapshotVersion: 3 })
  })

  it('performs one transaction per awaited single-session write', async () => {
    const { store } = await newStore()
    await store.open()
    const counter = txCounter()
    try {
      for (let index = 0; index < 5; index += 1) {
        await store.enqueue(
          write(`m-seq-${index}`, `sequential ${index}`, 'session-a', index + 1),
          contribution(`sequential ${index}`),
        )
      }
      expect(counter.immediate).toBe(5)
      expect(counter.commits).toBe(5)
    } finally {
      counter.restore()
    }
  })
})
