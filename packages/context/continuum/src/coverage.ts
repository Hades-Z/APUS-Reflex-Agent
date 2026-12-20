import { assistantQuestionSeq, recoverAssistantExcerpt, canReadAssistantExcerpt } from './source-excerpt.ts'
import { verifiedStatementDate } from './conflict-cutoff.ts'
import type { Session } from '@deepseek-ai/dsh-session'
import type { ContinuumMemoryContextConfig, ContinuumMemorySelector } from './context.ts'
import type { MemoryId, MemoryRecord } from './records.ts'
import { evidenceMatches, evidenceSpan, evidenceTerms, rankEvidence } from './evidence-recall.ts'
import { budgetMemoryWorkingSetWithDrops, rankedMemoryCandidate, type MemoryBudgetOutcome, type MemoryCandidate } from './retrieval.ts'

type Assess = NonNullable<ContinuumMemorySelector['assessCoverage']>

/** Keep the speaker and statement time separate from the event described in the text.
 * @param candidate - An authorized excerpt and its source revision.
 * @returns A quote with attribution only when a single matching source exists.
 */
export function evidenceOf(candidate: MemoryCandidate): Parameters<Assess>[1][number] {
  const { id, record, excerpt } = candidate
  const ref = record.sourceRefs.length === 1 ? record.sourceRefs[0] : undefined
  const time = record.sourceTimes?.length === 1 ? record.sourceTimes[0] : undefined
  const source = ref && time && ref.sessionId === time.source.sessionId && ref.eventSeq === time.source.eventSeq ? time : undefined
  const date = source ? verifiedStatementDate(record, source.source) : undefined
  return { id, excerpt, ...(source?.role ? { role: source.role } : {}), ...(date ? { date } : {}) }
}

/** Only a permutation of the original, already qualified candidates is admissible. */
function arrange(pool: readonly MemoryCandidate[], order: readonly string[]): readonly MemoryCandidate[] {
  const positions = new Map(order.map((id, index) => [id, index]))
  return pool.toSorted((a, b) => (positions.get(a.id) ?? order.length) - (positions.get(b.id) ?? order.length))
}

/** Local checks run inside one pre-step. No additional provider request or new read authority is created. */
export class EvidencePass {
  private readonly active: boolean
  private readonly limit: number
  private readonly quotes = new Map<string, MemoryCandidate | undefined>()
  private supplemented = false
  private missing: readonly string[] = []
  private readonly nominated: string[] = []

  constructor(
    private readonly session: Session,
    private readonly query: string,
    private readonly config: ContinuumMemoryContextConfig,
    private readonly assess: Assess,
  ) {
    this.active = config.evidenceCoverageMode === 'active'
    this.limit = config.maxRerankCandidates ?? config.maxCandidates
  }

  /**
   * Build metadata for the existing recall trace. Shadow mode never alters the submitted messages.
   * @returns The configured mode, missing topics, nominated ids, source reads, and recovered excerpt ranges.
   */
  report(): {
    mode: 'off' | 'shadow' | 'active' | undefined
    missing: readonly string[]
    nominated: string[]
    sourceReads: number
    recovered: { id: MemoryId; revision: number; from: number; to: number }[]
  } {
    return {
      mode: this.config.evidenceCoverageMode, missing: this.missing, nominated: this.nominated,
      sourceReads: this.quotes.size, recovered: [...this.quotes.values()].flatMap(item => item ? [{
        id: item.id, revision: item.record.revision, from: item.excerptStart, to: item.excerptEnd,
      }] : []),
    }
  }

  /**
   * Also handle a positive direct draft when an empty classification skips fusion.
   * @param item - Candidate whose original assistant excerpt may be recovered when active.
   * @returns The candidate with its recovered excerpt when readable, otherwise the supplied candidate.
   */
  restore(item: MemoryCandidate): MemoryCandidate {
    if (!this.active || !canReadAssistantExcerpt(this.session, item.record)) return item
    if (!this.quotes.has(item.id)) {
      if (this.quotes.size >= (this.config.maxSourceReads ?? 4)) return item
      this.quotes.set(item.id, recoverAssistantExcerpt(this.session, item.record, this.query, this.config.maxExcerptBytes))
    }
    const quote = this.quotes.get(item.id)
    return quote && quote.record.revision === item.record.revision && quote.record.scope === item.record.scope
      ? { ...item, ...quote, record: item.record, score: item.score } : item
  }

  /**
   * Offer missing facts for the normal, bounded relevance judgement. No nomination is a selection.
   * @param pool - Already qualified candidates in ranking order.
   * @param available - Authorized active records eligible for local supplement checks.
   * @param classified - Whether category classification already ran for this question.
   * @returns Candidates in the order offered to the bounded relevance judgement.
   */
  prepare(pool: readonly MemoryCandidate[], available: readonly MemoryRecord[], classified = false): readonly MemoryCandidate[] {
    const initial = pool.slice(0, this.limit).map(item => this.restore(item))
    const check = this.assess(this.query, initial.map(evidenceOf))
    this.missing = check.missing
    if (!this.active) return pool
    const ranked = arrange(initial, check.order)
    if (this.supplemented || !check.missing.length || (this.config.maxEvidencePasses ?? 2) < 2) return ranked
    this.supplemented = true
    const seen = new Set(initial.map(item => item.id))
    const terms = evidenceTerms(check.missing.join(' '))
    const questions = new Set(initial.flatMap(item => item.record.sourceRefs
      .filter(ref => ref.sessionId === this.session.id).map(ref => ref.eventSeq)))
    const lookup = /\b(?:your (?:answer|list|recommendations?)|you (?:said|wrote|gave|suggested|recommended))\b/iu.test(this.query)
      || /\b\d+(?:st|nd|rd|th)\b|你(?:写|说|列|推荐)|第\d+/iu.test(this.query)
    const hits = available.flatMap((record) => {
      if (seen.has(record.id) || record.status !== 'active' || record.sourceRefs.length !== 1
        || record.sourceRefs[0].sessionId !== this.session.id) return []
      const matchedTerms = evidenceMatches(record, terms)
      const question = assistantQuestionSeq(this.session, record)
      const reply = question !== undefined && questions.has(question)
      const inspect = lookup && canReadAssistantExcerpt(this.session, record)
      return matchedTerms.length || classified || reply || inspect
        ? [{ record, matchedTerms, score: matchedTerms.length, reply, inspect }] : []
    })
    const extra: MemoryCandidate[] = []
    const slots = Math.min(this.config.maxSourceReads ?? 4, this.limit - (ranked.length ? 1 : 0))
    const ordered = rankEvidence(hits, this.query).sort((a, b) => Number(b.reply) - Number(a.reply)
      || Number(b.inspect) - Number(a.inspect))
    const groups = new Set<number>()
    const preferred = ordered.filter(({ record, matchedTerms, reply }) => {
      const segment = record.sourceTimes?.[0]?.sourceSessionIndex
      if (segment === undefined || matchedTerms.length || reply) return true
      if (groups.has(segment)) return false
      groups.add(segment)
      return true
    })
    for (const hit of preferred) {
      if (extra.length >= slots) break
      const candidate = rankedMemoryCandidate(hit.record, 0, this.config.maxExcerptBytes, evidenceSpan(hit))
      if (!candidate) continue
      const excerpt = this.restore(candidate)
      if (hit.inspect && !classified && !hit.reply && !hit.matchedTerms.length && excerpt.sourceLength === undefined) continue
      if (!hit.reply && !hit.matchedTerms.length && excerpt.sourceLength === undefined
        && ranked.length + extra.length >= this.limit) continue
      extra.push(excerpt)
      this.nominated.push(candidate.id)
    }
    return [...ranked.slice(0, this.limit - extra.length), ...extra]
  }

  /**
   * Reassess exactly what fits, without letting commentary displace evidence.
   * @param candidates - Candidates selected for the final model request.
   * @param labels - Optional one-line presentation metadata keyed by record id.
   * @returns The byte-bounded recall and any candidates the budget excluded.
   */
  render(candidates: readonly MemoryCandidate[], labels?: ReadonlyMap<MemoryId, string>): MemoryBudgetOutcome {
    const check = this.assess(this.query, candidates.map(evidenceOf))
    const ordered = this.active ? arrange(candidates, check.order) : candidates
    const bounded = budgetMemoryWorkingSetWithDrops(this.query, ordered, this.config.maxTotalBytes, labels)
    const kept = bounded.workingSet.candidates
    const final = bounded.dropped.length ? this.assess(this.query, kept.map(evidenceOf)) : check
    this.missing = final.missing
    if (!this.active || !kept.length) return bounded
    const presentation = new Map(labels)
    for (const item of kept) {
      const note = final.notes.get(item.id)
      if (note) presentation.set(item.id, [labels?.get(item.id), note].filter(Boolean).join(' '))
    }
    return budgetMemoryWorkingSetWithDrops(this.query, ordered, this.config.maxTotalBytes, presentation)
  }
}
