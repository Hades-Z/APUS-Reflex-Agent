import { createHash } from 'node:crypto'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import SessionStore, { SessionId } from '@deepseek-ai/dsh-session'
import JsonlSessionPersistence from '@deepseek-ai/dsh-session-persistence-jsonl'
import { JsonStorageBackend } from '@deepseek-ai/dsh-storage-json'
import { expect, it, vi } from 'vitest'
import AutoEvalMonitorBackend from '../src/index.ts'
import { persistRunIntent } from '../src/intent.ts'
import type { MonitorEnvelope } from '../src/outbox.ts'

it.each([true, false])('reopens the original delivery from JSONL and checks closure without sending twice: %s', async (closed) => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-native-delivery-recovery-'))
  const id = SessionId('recover-root')
  const attempts: (readonly MonitorEnvelope[])[] = []
  const lookups: unknown[] = []
  const signal = new AbortController().signal
  async function boot(automatic = false) {
    const ctx = new Context()
    const storage = new JsonStorageBackend(join(root, 'queue'))
    await ctx.plugin(SessionStore)
    await ctx.plugin(JsonlSessionPersistence, { root: join(root, 'sessions'), compression: 'none' })
    await ctx.plugin(AutoEvalMonitorBackend, {
      kv: storage.kv, limits: { maxBytes: 8192, batchItems: 4 }, pendingHandoffs: 8,
      ...(automatic ? { automaticDelivery: {
        maxAttempts: 2, retryDelayMs: 1, attemptTimeoutMs: 2000,
        lookup: async (query) => {
          lookups.push(query)
          if (!closed) return { state: 'pending' }
          return { state: lookups.length === 1 ? 'stored' : 'closed', through: query.through, trace_id: 'trace-1' }
        },
      } } : {}),
      send: async (batch) => {
        attempts.push(batch)
        return { status: 'accepted', durable: attempts.length > 1, count: batch.length }
      },
    })
    const backend = ctx.sessionTelemetry
    if (!(backend instanceof AutoEvalMonitorBackend)) throw new Error('monitor did not mount')
    return { ctx, backend, close: async () => { await ctx.fiber.dispose(); await storage.close() } }
  }
  try {
    const writer = await boot()
    try {
      const session = writer.ctx.sessions.create(id)
      await using _log = await writer.ctx.sessionPersistence.create(session.header)
      await writer.backend.begin(session, { runId: 'original-run', triggerKind: 'sdk', traceUserId: 'qa' })
      session.append('turn/start', { turn: 1 })
      session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
      await writer.ctx.sessions.flush(session)
      await writer.backend.finish('original-run', 'succeeded')
      expect(await writer.backend.deliverNext('original-run', signal)).toBe(false)
    } finally {
      await writer.close()
    }
    const recovery = await boot(true)
    try {
      const readEvents = async () => {
        await using log = await recovery.ctx.sessionPersistence.open(id, 'read')
        return (await log.read()).events
      }
      const original = await readEvents()
      await expect(recovery.backend.recoverDelivery(id, 'different-run')).rejects.toThrow(/intent/)
      await recovery.backend.recoverDelivery(id, 'original-run')
      await vi.waitFor(() => {
        expect(recovery.backend.status('original-run')).toMatchObject({ phase: closed ? 'closed' : 'degraded', acceptedThrough: 4 })
      })
      expect(lookups).toEqual([{ run_id: 'original-run', through: 4 }, { run_id: 'original-run', through: 4 }])
      expect(attempts).toHaveLength(2)
      expect(attempts[1]).toEqual(attempts[0])
      expect(recovery.ctx.sessions.list()).toEqual([])
      expect(await readEvents()).toEqual(original)
      expect(recovery.backend.status('original-run')).toMatchObject({ acceptedThrough: 4, pending: 0 })
    } finally {
      await recovery.close()
    }
  } finally {
    await rm(root, { recursive: true, force: true })
  }
})

it.each(['legacy', 'invalid-checkpoint', 'other-message', 'synthetic-end', 'redaction-rejected', 'next-run', 'child-source'] as const)(
  'does not fabricate a terminal event for a checkpoint without proof: %s', async (scenario) => {
    const root = await mkdtemp(join(tmpdir(), 'dsh-native-delivery-no-terminal-'))
    const id = SessionId('unfinished-root')
    const runId = 'unfinished-run'
    async function boot() {
      const ctx = new Context()
      const storage = new JsonStorageBackend(join(root, 'queue'))
      const index = await storage.kv.open({ name: 'delivery_index', version: 1, tables: ['runs'], hasGlobal: false, layout: 'per-record' })
      const send = vi.fn(async () => ({ status: 'pending' }))
      await ctx.plugin(SessionStore)
      await ctx.plugin(JsonlSessionPersistence, { root: join(root, 'sessions'), compression: 'none' })
      await ctx.plugin(AutoEvalMonitorBackend, {
        kv: storage.kv, deliveryIndex: index, limits: { maxBytes: 8192, batchItems: 4 }, pendingHandoffs: 8, send,
      })
      const backend = ctx.sessionTelemetry
      if (!(backend instanceof AutoEvalMonitorBackend)) throw new Error('monitor did not mount')
      return { ctx, backend, storage, index, send, close: async () => { await ctx.fiber.dispose(); await storage.close() } }
    }
    try {
      const previous = await boot()
      try {
        const session = previous.ctx.sessions.create(id)
        await using _log = await previous.ctx.sessionPersistence.create(session.header)
        await previous.backend.begin(session, { runId, triggerKind: 'sdk', traceUserId: 'fixture' })
        const entry: Record<string, unknown> = { root: id, runId }
        if (scenario === 'invalid-checkpoint') entry.terminal = { status: 'unrecognized', time: 123 }
        if (scenario !== 'legacy' && scenario !== 'invalid-checkpoint') {
          const missingSuffix = scenario === 'redaction-rejected' || scenario === 'next-run' || scenario === 'child-source'
          const message = createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'fixture' }] })
          entry.binding = { messageId: scenario === 'other-message' ? 'different-message' : String(message.id), firstSeq: session.seq }
          if (missingSuffix) {
            const emit = previous.backend.emit.bind(previous.backend)
            vi.spyOn(previous.backend, 'emit').mockImplementation((record) => {
              if (record.attributes['session.id'] !== String(id)) emit(record)
            })
          }
          if (scenario === 'child-source') {
            const child = previous.ctx.sessions.create(SessionId('known-child'), { meta: { parentSession: id, origin: 'subagent' } })
            child.append('turn/start', { turn: 1 })
          }
          if (scenario === 'next-run') {
            await persistRunIntent(previous.ctx, session, { runId: 'next-run', triggerKind: 'sdk', traceUserId: 'fixture' })
          }
          session.append('turn/start', { turn: 1 })
          session.append('user/message', message, { surfaceOp: 'append' })
          session.append('turn/end', { turn: 1, reason: { kind: scenario === 'synthetic-end' ? 'interrupted' : 'completed' } })
          await previous.ctx.sessions.flush(session)
          await vi.waitFor(() => { expect(previous.backend.status(runId)?.pending).toBe(scenario === 'child-source' ? 2 : missingSuffix ? 1 : 4) })
        }
        await previous.index.putRecord('runs', createHash('sha256').update(runId).digest('hex'), entry)
      } finally {
        await previous.close()
      }
      const current = await boot()
      try {
        if (scenario === 'redaction-rejected') {
          current.ctx.on('session-telemetry/record', (_record, next) => {
            const record = next()
            return record.attributes['event.type'] === 'user/message'
              ? { ...record, attributes: { ...record.attributes, 'monitor.run_id': 'foreign-run' } } : record
          })
        }
        const recovery = current.backend.recoverDelivery(id, runId, true)
        if (scenario === 'invalid-checkpoint') await expect(recovery).rejects.toThrow(/terminal delivery checkpoint is invalid/)
        else if (scenario === 'redaction-rejected') await expect(recovery).rejects.toThrow(/cannot be verified after redaction/)
        else await expect(recovery).resolves.toBeUndefined()
        if (scenario === 'redaction-rejected' || scenario === 'next-run' || scenario === 'child-source') {
          const name = `monitor_${createHash('sha256').update(runId).digest('hex')}`
          const unit = await current.storage.kv.open({ name, version: 1, tables: ['events'], hasGlobal: true, layout: 'per-record' })
          try {
            const global = await unit.getGlobal()
            expect(global).toMatchObject({ finalEnqueued: false, eventCount: scenario === 'next-run' ? 1 : 2 })
            if (scenario === 'redaction-rejected') expect(global).toMatchObject({ phase: 'degraded' })
          } finally { await unit.close() }
        }
        expect(current.backend.status(runId)).toBeUndefined()
        expect(current.ctx.sessions.list()).toEqual([])
        expect(current.send).not.toHaveBeenCalled()
      } finally {
        await current.close()
      }
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

it('pauses automatic sends after the configured failures without blocking ledger completion', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dsh-native-delivery-budget-'))
  const ctx = new Context()
  const storage = new JsonStorageBackend(join(root, 'queue'))
  const attempted: (readonly MonitorEnvelope[])[] = []
  try {
    await ctx.plugin(SessionStore)
    await ctx.plugin(JsonlSessionPersistence, { root: join(root, 'sessions'), compression: 'none' })
    await ctx.plugin(AutoEvalMonitorBackend, {
      kv: storage.kv, limits: { maxBytes: 8192, batchItems: 4 }, pendingHandoffs: 8,
      automaticDelivery: { maxAttempts: 2, retryDelayMs: 1, attemptTimeoutMs: 2000 },
      send: async (batch) => { attempted.push(batch); return { status: 'pending' } },
    })
    const backend = ctx.sessionTelemetry
    if (!(backend instanceof AutoEvalMonitorBackend)) throw new Error('monitor did not mount')
    const session = ctx.sessions.create(SessionId('budget-root'))
    await using _writer = await ctx.sessionPersistence.create(session.header)
    await backend.begin(session, { runId: 'budget-run', triggerKind: 'sdk', traceUserId: 'qa' })
    await vi.waitFor(() => {
      expect(attempted).toHaveLength(2)
      expect(backend.status('budget-run')?.phase).toBe('degraded')
    })
    expect(attempted[0]).toEqual(attempted[1])
    session.append('turn/start', { turn: 1 })
    session.append('turn/end', { turn: 1, reason: { kind: 'completed' } })
    await backend.finish('budget-run', 'succeeded')
    expect(backend.status('budget-run')).toMatchObject({ phase: 'degraded', acceptedThrough: 0, pending: 4 })
    expect(attempted).toHaveLength(2)
  } finally {
    await ctx.fiber.dispose()
    await storage.close()
    await rm(root, { recursive: true, force: true })
  }
})
