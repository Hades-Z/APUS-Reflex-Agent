/** Rank an independent L1 candidate set without treating tags as text relevance. */
import type { MemoryIndexEntry, MemoryTaxonomyIdentity } from './persistence.ts'
import type { MemoryId } from './records.ts'

/** Exact record revision offered to the local ranking worker. */
export interface L1RecordKey {
  readonly recordId: string
  readonly revision: number
}

/** A ranked record and the contributions of its individual windows. */
export interface L1RankedRecord extends L1RecordKey {
  readonly fusedRank: number
  readonly fusedScore: number
  readonly routeContributions: Readonly<Record<string, number>>
  /** Half-open UTF-16 span of the first contributing match in the original record. */
  readonly matchSpan?: { readonly start: number; readonly end: number }
}

/** Local worker result. Candidate membership and authorization remain with Continuum. */
export interface ContinuumTextRanker {
  /** Maximum candidate slots usable by records whose labels cannot be compared. */
  readonly untaggedLimit: number
  /**
   * Rank bounded candidates using statistics from the whole authorized snapshot.
   * @param input - query, complete authorized corpus, candidate revisions and rank depth.
   * @param signal - cancellation for the local ranking operation.
   * @returns Fused candidates in descending order, including ties at the rank depth.
   */
  rank(input: {
    readonly query: string
    readonly corpus: readonly (L1RecordKey & { readonly content: string })[]
    readonly candidates: readonly L1RecordKey[]
    readonly topK: number
  }, signal: AbortSignal): Promise<readonly L1RankedRecord[]>
}

/** Why a record was considered by L1, independently of its BM25 contribution. */
export interface L1RouteRecord extends L1RankedRecord {
  readonly matchedTags: readonly string[]
  readonly compensation: boolean
}

/** L1 candidate expansion evidence retained alongside the query classification. */
export interface L1RouteEvidence {
  readonly status: 'ranked' | 'empty' | 'unavailable'
  readonly offered: number
  readonly matched: number
  readonly compensated: number
  readonly rows: readonly L1RouteRecord[]
}

/** Query categories shared by L1 expansion and the large-pool filter. */
export interface L1QueryCategories {
  readonly taxonomy: MemoryTaxonomyIdentity
  readonly tags: readonly string[]
}

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** Optional local provider for the independent L1 route. */
    continuumTextRanker?: ContinuumTextRanker
  }
}

/** In-memory L1 projection. It retains versioned entries for rollback without duplicating record text. */
export class ContinuumL1Index {
  private readonly byId = new Map<MemoryId, Map<string, MemoryIndexEntry>>()
  private readonly byTag = new Map<string, Set<MemoryId>>()

  /** Index an accepted L1 entry under its exact definition and category identifiers.
   * @param entry - Appended index entry or restored projection input.
   */
  add(entry: MemoryIndexEntry): void {
    const version = classificationKey(entry.taxonomy)
    const versions = this.byId.get(entry.id) ?? new Map<string, MemoryIndexEntry>()
    const previous = versions.get(version)
    for (const tag of previous?.tags ?? []) {
      const key = JSON.stringify([version, tag])
      const bucket = this.byTag.get(key)
      bucket?.delete(entry.id)
      if (bucket?.size === 0) this.byTag.delete(key)
    }
    versions.set(version, entry)
    this.byId.set(entry.id, versions)
    for (const tag of entry.tags) {
      const key = JSON.stringify([version, tag])
      const bucket = this.byTag.get(key) ?? new Set<MemoryId>()
      bucket.add(entry.id)
      this.byTag.set(key, bucket)
    }
  }

  /** Look up one revision under a pinned taxonomy, falling back to legacy evidence, never another version.
   * @param id - Record identity.
   * @param revision - Currently authorized record revision.
   * @param taxonomy - Exact version and digest used by the current selector, if known.
   * @returns Matching index entry or undefined.
   */
  lookup(id: MemoryId, revision: number, taxonomy?: MemoryTaxonomyIdentity): MemoryIndexEntry | undefined {
    const versions = this.byId.get(id)
    const exact = versions?.get(classificationKey(taxonomy))
    if (exact !== undefined && (exact.revision ?? 1) === revision) return exact
    const legacy = versions?.get(classificationKey(undefined))
    return legacy !== undefined && (legacy.revision ?? 1) === revision ? legacy : undefined
  }

  /** Union the requested category postings. Consumers must still check scope, status and revision.
   * @param categories - Settled category decision for the current query.
   * @returns IDs found in at least one posting under the query taxonomy.
   */
  ids(categories: L1QueryCategories): ReadonlySet<MemoryId> {
    const result = new Set<MemoryId>()
    const version = classificationKey(categories.taxonomy)
    for (const tag of categories.tags) {
      for (const id of this.byTag.get(JSON.stringify([version, tag])) ?? []) result.add(id)
    }
    return result
  }
}

function classificationKey(identity: MemoryTaxonomyIdentity | undefined): string {
  return identity === undefined ? '' : JSON.stringify([identity.version, identity.sha256])
}
