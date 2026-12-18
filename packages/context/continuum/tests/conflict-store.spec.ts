import { expect, it } from 'vitest'
import { ConflictStoreError, openConflictStore } from '../src/conflict-store.ts'

type UnitRecord = Map<string, Map<string, unknown>>

function backend(options: { failOn?: (table: string, value: unknown) => boolean } = {}) {
  const tables: UnitRecord = new Map([['records', new Map()], ['relations', new Map()], ['adjacency', new Map()], ['applications', new Map()]])
  const descriptorTables: string[][] = []
  return {
    tables, descriptorTables,
    kv: {
      async open(descriptor: { readonly name: string; readonly version: number; readonly tables: readonly string[]; readonly hasGlobal: boolean; readonly layout: 'per-record' }) {
        descriptorTables.push([...descriptor.tables])
        return {
          async getRecord(table: string, key: string) {
            const value = tables.get(table)?.get(key)
            return value === undefined ? undefined : structuredClone(value)
          },
          async putRecord(table: string, key: string, value: unknown) {
            if (options.failOn?.(table, value) === true) throw new Error('write failed')
            tables.get(table)?.set(key, structuredClone(value))
          },
          async listRecordKeys(table: string) { return [...(tables.get(table)?.keys() ?? [])] },
          async close() {},
        }
      },
    },
  }
}

it('opens one unit with records, relations and adjacency tables', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  expect(source.descriptorTables).toEqual([['records', 'relations', 'adjacency', 'applications']])
  await store.close()
})

it('keeps an application proposal separate from transport settlement and rejects changed retries', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  const record = { recallId: 'read-1', sessionId: 'session-a', mode: 'shadow' as const,
    before: ['r1@1', 'r2@1'], proposed: ['r1@1', 'r2@1'], reason: 'observe', digest: '1'.repeat(64) }
  expect(await store.recordApplication(record)).toBe(true)
  expect(await store.recordApplication(record)).toBe(true)
  expect(await store.recordApplication({ ...record, reason: 'changed' })).toBe(false)
  expect(source.tables.get('records')?.size).toBe(0)
  expect(source.tables.get('applications')?.size).toBe(1)
  await store.close()
})

it('commits one relation after pending record and both endpoint references', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  expect(await store.link('{"id":"left","revision":1}', '{"id":"right","revision":2}', 'correction')).toBe(true)
  expect(source.tables.get('relations')?.size).toBe(1)
  const relation = [...(source.tables.get('relations')?.values() ?? [])][0] as { status: string; relation: string }
  expect(relation.status).toBe('committed')
  expect(relation.relation).toBe('correction')
  expect(source.tables.get('adjacency')?.size).toBe(2)
  expect(await store.lookupPeers('{"id":"left","revision":1}')).toEqual([{ peer: '{"id":"right","revision":2}', relation: 'correction' }])
  expect(await store.lookupPeers('{"id":"right","revision":2}')).toEqual([{ peer: '{"id":"left","revision":1}', relation: 'correction' }])
  await store.close()
})

it('keeps an existing valid relation and preserves different relation versions', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  expect(await store.link('left', 'right', 'update')).toBe(true)
  expect(await store.link('left', 'right', 'update')).toBe(false)
  expect(source.tables.get('relations')?.size).toBe(1)
  expect(await store.link('left', 'right', 'correction')).toBe(true)
  expect(source.tables.get('relations')?.size).toBe(2)
  const peers = await store.lookupPeers('left')
  expect(peers).toEqual(expect.arrayContaining([
    { peer: 'right', relation: 'correction' },
    { peer: 'right', relation: 'update' },
  ]))
  expect(peers).toHaveLength(2)
  await store.close()
})

it('does not read a relation left pending or absent on one endpoint', async () => {
  const source = backend({ failOn: (table, value) => table === 'adjacency' && (value as { owner?: string }).owner === 'right' })
  const store = await openConflictStore(source)
  await expect(store.link('left', 'right', 'retelling')).rejects.toThrow('write failed')
  expect(await store.lookupPeers('left')).toEqual([])
  expect(await store.lookupPeers('right')).toEqual([])
  const relation = [...(source.tables.get('relations')?.values() ?? [])][0] as { status: string }
  expect(relation.status).toBe('pending')
  expect(await store.link('left', 'right', 'retelling')).toBe(false)
  await store.close()
})

it('refuses corrupt relation and adjacency records on open and lookup', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  await store.link('left', 'right', 'unresolved')
  await store.close()
  for (const table of ['relations', 'adjacency']) {
    for (const [key, value] of source.tables.get(table) ?? []) {
      const copy = structuredClone(source.tables)
      copy.get(table)?.set(key, { ...(value as object), status: 'bad', owner: 'forged' })
      await expect(openConflictStore({ kv: { async open() {
        return {
          async getRecord(target: string, recordKey: string) { return structuredClone(copy.get(target)?.get(recordKey)) },
          async putRecord(target: string, recordKey: string, next: unknown) { copy.get(target)?.set(recordKey, structuredClone(next)) },
          async listRecordKeys(target: string) { return [...(copy.get(target)?.keys() ?? [])] },
          async close() {},
        }
      } } })).rejects.toBeInstanceOf(ConflictStoreError)
    }
  }
  const reopened = await openConflictStore(source)
  const relationKey = [...(source.tables.get('relations')?.keys() ?? [])][0] as string
  const valid = source.tables.get('relations')?.get(relationKey)
  source.tables.get('relations')?.set(relationKey, { ...(valid as object), relation: 'invalid' })
  await expect(reopened.lookupPeers('left')).rejects.toBeInstanceOf(ConflictStoreError)
  source.tables.get('relations')?.set(relationKey, valid)
})

it('rejects invalid link inputs and closed store access', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  await expect(store.link('same', 'same', 'update')).rejects.toMatchObject({ code: 'CONFLICT_STORE_FAILED' })
  await expect(store.link('', 'right', 'update')).rejects.toMatchObject({ code: 'CONFLICT_STORE_FAILED' })
  await expect(store.link('left', 'right', 'other' as 'update')).rejects.toMatchObject({ code: 'CONFLICT_STORE_FAILED' })
  await expect(store.lookupPeers('')).rejects.toMatchObject({ code: 'CONFLICT_STORE_FAILED' })
  await store.close()
  await expect(store.lookupPeers('left')).rejects.toMatchObject({ code: 'CONFLICT_STORE_CLOSED' })
})

it('never re-prepares a known request after a missing readback, including after reopen', async () => {
  const source = backend()
  const store = await openConflictStore(source)
  const key = await store.prepare('origin', { model: 'fixture' }, ['sameAspect'])
  expect(key).toBeDefined()
  await store.close()
  const opened = await openConflictStore(source)
  source.tables.get('records')!.delete(key!)
  await expect(opened.prepare('origin', { model: 'fixture' }, ['sameAspect'])).rejects.toMatchObject({ code: 'CONFLICT_STORE_CORRUPT' })
  expect(source.tables.get('records')!.size).toBe(0)
  await opened.close()
})
