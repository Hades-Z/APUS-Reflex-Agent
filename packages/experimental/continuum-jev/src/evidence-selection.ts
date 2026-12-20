import { memorySearchTerms, type MemoryId } from '@deepseek-ai/dsh-continuum'

interface ScoredExcerpt {
  readonly id: MemoryId
  readonly excerpt: string
  readonly relevance: number
}

function termsOf(text: string): Set<string> {
  // Single digits carry facts even when they are too short for the lexical index.
  return new Set([...memorySearchTerms(text), ...(text.match(/\p{N}+(?:[.,]\p{N}+)*/gu) ?? [])])
}

/**
 * @param text - A query or a record with an optional date header.
 * @returns Distinct words and numbers from the body, excluding the header.
 */
export function topicTerms(text: string): Set<string> {
  // A source header is not evidence of the topic. Keep numbers and dates stated in the body.
  const body = text.replace(/^\s*(?:(?:session|current|local)\s+)?(?:date|time|timestamp|当前日期|当前时间)\s*[:：]\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ \t]+\(\p{L}+\))?(?:[ T]\d{1,2}:\d{2}(?::\d{2})?Z?)?[ \t]*\r?\n/iu, '')
  return termsOf(body)
}

// Ignore conversational framing and equivalent payment wording. Preserve the order of
// subjects, values, units, dates, qualifiers and negations; do not merge occurrences.
function claimText(text: string): string {
  return text.trim()
    .replace(/^(?:(?:as (?:i|we) (?:already |previously )?(?:said|mentioned|noted|explained)|by the way|just to recap|to repeat)\s*[:,，]\s*|(?:顺便说一下|正如我之前提到的|再说一遍)[，,:：]\s*)/iu, '')
    .replace(/\s+/gu, ' ').replace(/[.!。！]+$/u, '')
    .replace(/\bspent (\p{Sc}\s*\d[\d.,]*) on /gu, 'paid $1 for ')
}

/** Delay restatements until other evidence has had a chance to be scored. Preserve the
 * original candidates, including deferred occurrences, for binding and audit.
 * @param pool - Authorized, category-filtered records in source ranking order.
 * @param query - Bounded query whose missing topics can use vacated slots.
 * @param limit - Number of candidates that can be scored in this batch.
 * @returns The distinct prefix, complementary replacements and then the deferred candidates.
 */
export function orderScoringPool<T extends { readonly label: string; readonly excerpt: string }>(
  pool: readonly T[], query: string, limit: number,
): T[] {
  const first: T[] = []
  const restated: T[] = []
  const copies: T[] = []
  const excerpts = new Set<string>()
  const claims = new Set<string>()
  let retained = 0
  for (const [index, item] of pool.entries()) {
    const key = JSON.stringify([item.label, claimText(item.excerpt)])
    if (excerpts.has(item.excerpt)) copies.push(item)
    else if (claims.has(key)) restated.push(item)
    else {
      first.push(item)
      if (index < limit) retained++
    }
    excerpts.add(item.excerpt)
    claims.add(key)
  }
  if (retained === limit) return [...first, ...restated, ...copies]

  // Allocate only vacated positions. Distinct top hits stay in their original order.
  const missing = topicTerms(query)
  const offered = first.slice(0, retained)
  for (const item of offered) for (const term of topicTerms(item.excerpt)) missing.delete(term)
  const remainder: T[] = []
  for (const item of first.slice(retained)) {
    const before = missing.size
    if (offered.length < limit && before > 0) {
      for (const term of topicTerms(item.excerpt)) missing.delete(term)
    }
    if (missing.size < before) offered.push(item)
    else remainder.push(item)
  }
  return [...offered, ...remainder, ...restated, ...copies]
}

/**
 * Allocate scarce positions among already qualified excerpts, without merging their source records.
 * @param query - the same bounded question used to score the excerpts.
 * @param ranked - distinct, authorized candidates in descending relevance order.
 * @param limit - the existing cap on selected records.
 * @returns the most relevant record first, then evidence that covers different parts of the question.
 */
export function selectComplementaryEvidence(query: string, ranked: readonly ScoredExcerpt[], limit: number): MemoryId[] {
  if (ranked.length <= limit) return ranked.map(item => item.id)
  const uncovered = termsOf(query)
  const remaining = ranked.map(item => ({ ...item, terms: termsOf(item.excerpt), overlap: 0 }))
  const selected: MemoryId[] = []
  while (selected.length < limit && remaining.length > 0) {
    let best = 0
    let bestScore = -1
    for (const [index, candidate] of remaining.entries()) {
      let gain = 0
      if (selected.length > 0) {
        for (const term of uncovered) if (candidate.terms.has(term)) gain += 1
      }
      const score = candidate.relevance * (1 + gain - candidate.overlap)
      if (score > bestScore) {
        best = index
        bestScore = score
      }
    }
    const next = remaining.splice(best, 1)[0]
    if (next === undefined) break
    selected.push(next.id)
    for (const term of next.terms) uncovered.delete(term)
    for (const candidate of remaining) {
      let common = 0
      for (const term of candidate.terms) if (next.terms.has(term)) common += 1
      const union = candidate.terms.size + next.terms.size - common
      if (union > 0) candidate.overlap = Math.max(candidate.overlap, common / union)
    }
  }
  return selected
}
