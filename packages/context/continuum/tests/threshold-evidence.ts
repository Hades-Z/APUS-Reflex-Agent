import type { ContinuumMemorySelection } from '../src/context.ts'

export function thresholdEvidence(ids: readonly string[]): NonNullable<ContinuumMemorySelection['evaluation']> {
  const questionBindings = [...new Set(ids)].map((candidateId, index) => ({ key: `m${index}`, candidateId, stage: 'relevance' }))
  return {
    strategy: 'batch-relevance', phase: 'settled', policy: { selection: 'threshold', minRelevance: 0.75 }, unscoredIds: [],
    questionBindings,
    response: { answers: Object.fromEntries(questionBindings.map(({ key }) => [key, { type: 'noul', noul: 0.75 }])) },
  }
}
