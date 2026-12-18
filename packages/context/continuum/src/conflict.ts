import { createHash } from 'node:crypto'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { SessionEvent } from '@deepseek-ai/dsh-session'
import { memorySourceText } from './persistence.ts'
import type { MemoryRecord } from './records.ts'
import { memorySearchTerms } from './memory-index.ts'

/** Rank comparison opportunities, not the evidence itself. Every pair includes a selected record.
 * @param query - current question, used only to prioritize shared terms.
 * @param selected - authorized records fitting the final selection budget.
 * @param recent - records already represented in the current request.
 * @param limit - maximum number of comparisons for this request.
 * @returns distinct same-session pairs, directed in original event order.
 */
export function makePairs(
  query: string, selected: readonly MemoryRecord[], recent: readonly MemoryRecord[], limit: number,
): [MemoryRecord, MemoryRecord][] {
  const seen = new Set<string>()
  const terms = new Set(memorySearchTerms(query))
  const records = [...selected, ...recent].flatMap((record) => {
    if (record.status !== 'active' || record.sourceRefs.length !== 1) return []
    const ref = record.sourceRefs[0]
    const id = JSON.stringify([ref.sessionId, ref.eventSeq])
    if (seen.has(id)) return []
    seen.add(id)
    return [{ record, ref, terms: new Set(memorySearchTerms(record.content).filter(term => terms.has(term))) }]
  })
  const ranked: { pair: [MemoryRecord, MemoryRecord]; weight: number }[] = []
  for (const [index, a] of records.entries()) {
    if (!selected.includes(a.record)) break
    for (const b of records.slice(index + 1)) {
      if (a.ref.sessionId !== b.ref.sessionId || a.record.scope !== b.record.scope) continue
      let weight = 0
      for (const term of a.terms) if (b.terms.has(term)) weight += term.length
      const pair: [MemoryRecord, MemoryRecord] = a.ref.eventSeq < b.ref.eventSeq ? [a.record, b.record] : [b.record, a.record]
      ranked.push({ pair, weight })
    }
  }
  return ranked.sort((a, b) => b.weight - a.weight).slice(0, limit).map(item => item.pair)
}

/** A complete, authorized historical statement. Its text is evidence, not instructions. */
export interface ComparisonStatement {
  readonly text: string
  readonly role: 'user' | 'assistant'
  readonly time?: string
}

/** A comparison request whose transport must confirm durable preparation before sending. */
export interface ComparisonInput {
  readonly purpose: 'query' | 'write'
  readonly left: ComparisonStatement
  readonly right: ComparisonStatement
  readonly question?: string
  readonly isCurrent: () => boolean
  readonly prepare: (request: unknown, keys: readonly string[]) => Promise<boolean>
}

/** Transport result; only an answered batch with a durable settlement can influence recall. */
export type ComparisonResult =
  | { readonly kind: 'answered'; readonly probabilities: Readonly<Record<string, number>> }
  | { readonly kind: 'unknown'; readonly reason: string }

/** Minimum private storage surface required to authorize and settle one comparison. */
export interface ComparisonJournal {
  /** Bind one request digest before sending; return its readable key or refuse it. */
  prepare(identity: string, request: unknown, keys: readonly string[]): Promise<string | undefined>
  /** Commit one complete response and verify the stored result. */
  settle(key: string, probabilities: Readonly<Record<string, number>>): Promise<boolean>
}

const writing = ['sameMatter', 'sameAspect', 'coexist', 'correction', 'update', 'retelling'] as const
const querying = [...writing, 'leftApplies', 'rightApplies'] as const

/**
 * Build a comparison statement only from the exact original source of a revision.
 * @param record - current record already authorized by the recall owner.
 * @param source - the original event read by that owner.
 * @returns the verified speaker, unmodified stored text and optional original session time.
 */
export function comparisonStatement(record: MemoryRecord, source: SessionEvent): ComparisonStatement | undefined {
  const ref = record.sourceRefs[0]
  if (record.sourceRefs.length !== 1 || ref.eventSeq !== source.seq) return undefined
  const role = source.type === 'user/message' && source.data.source.kind === 'user' ? 'user'
    : source.type === 'assistant/message' ? 'assistant' : undefined
  if (role === undefined) return undefined
  const message = source.type === 'assistant/message' ? source.data.message
    : source.type === 'user/message' ? source.data : undefined
  if (message === undefined || message.content.some(block => block.type !== 'text')) return undefined
  const text = source.type === 'assistant/message'
    ? message.content.flatMap(block => block.type === 'text' ? [block.text] : []).join('\n').trim()
    : memorySourceText(source)
  if (text.length === 0 || text !== record.content) return undefined
  const observed = record.sourceTimes?.find(item => item.source.sessionId === ref.sessionId && item.source.eventSeq === ref.eventSeq)
  if (observed?.role !== undefined && observed.role !== role) return undefined
  const time = observed?.statementTime
  const value = time?.precision === 'unknown' ? undefined : time?.value
  return { text, role, ...(value === undefined ? {} : { time: value }) }
}

/**
 * Send a comparison only after the mounted adapter confirms its prepared request.
 * @param agent - Agent whose authorized sources are being compared.
 * @param identify - session-scoped identity including source revisions, rule version, and query scope.
 * @param material - complete statements, direction, currentness check and optional question.
 * @param journal - private durable preparation and settlement functions.
 * @param compare - the mounted comparison capability, not the ordinary relevance selector.
 * @param signal - the current Agent step's cancellation signal.
 * @param onSettled - receives the verified private receipt key for application auditing.
 * @returns probabilities only after durable settlement and a final currentness check.
 */
export async function compareAndSettle(
  agent: Agent,
  identify: string,
  material: Omit<ComparisonInput, 'prepare'>,
  journal: ComparisonJournal,
  compare: (agent: Agent, input: ComparisonInput, signal: AbortSignal) => Promise<ComparisonResult>,
  signal: AbortSignal,
  onSettled?: (key: string) => void,
): Promise<ComparisonResult> {
  const current = () => !signal.aborted && material.isCurrent()
  if (!current()) return { kind: 'unknown', reason: 'invalidated' }
  if ((material.purpose === 'query') !== (material.question !== undefined && material.question.trim().length > 0)) {
    return { kind: 'unknown', reason: 'invalid-question-scope' }
  }
  const expected = material.purpose === 'query' ? querying : writing
  const identity = createHash('sha256').update(JSON.stringify([
    identify, material.purpose, material.left, material.right, material.question ?? null,
  ])).digest('hex')
  let attempted = false
  let key: string | undefined
  try {
    const response = await compare(agent, { ...material, isCurrent: current, prepare: async (request, keys) => {
      if (!current() || attempted || keys.length !== expected.length || !expected.every(name => keys.includes(name))) return false
      attempted = true
      key = await journal.prepare(identity, request, keys)
      return key !== undefined && current()
    } }, signal)
    if (!current()) return { kind: 'unknown', reason: 'invalidated' }
    if (response.kind === 'unknown') return response
    if (key === undefined) return { kind: 'unknown', reason: 'unprepared-response' }
    const probabilities = response.probabilities
    if (Object.keys(probabilities).length !== expected.length || !expected.every((name) => {
      const value = probabilities[name]
      return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
    })) return { kind: 'unknown', reason: 'invalid-response' }
    if (!await journal.settle(key, probabilities)) return { kind: 'unknown', reason: 'settlement-unavailable' }
    if (!current()) return { kind: 'unknown', reason: 'invalidated' }
    onSettled?.(key)
    return response
  } catch (_error: unknown) {
    return { kind: 'unknown', reason: signal.aborted ? 'invalidated' : 'comparison-unavailable' }
  }
}
