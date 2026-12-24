/** A bounded set of independently ordered SQLite stores for isolated memory sessions. */
import { Bm25StoreError } from './bm25-schema.ts'
import type { ContinuumMemoryIndexStore } from './bm25-store.ts'

/** Limits count distinct active files, not nested operations on the same file. */
export interface IndexPoolLimits {
  readonly maxOpen: number
  readonly maxReaders: number
  readonly maxWriters: number
}

interface Entry {
  readonly opening: Promise<ContinuumMemoryIndexStore>
  readers: number
  writers: number
}

/** The caller keeps the file pinned until the complete operation, including readback, settles. */
export interface IndexLease extends Disposable {
  readonly store: ContinuumMemoryIndexStore
}

/** Only idle stores may be evicted. Writes and read barriers remain owned by each store. */
export class SessionIndexPool {
  private readonly files = new Map<string, Entry>()
  private readonly active = { readers: 0, writers: 0 }
  private closing?: Promise<void>
  private drained?: () => void

  /** @param limits - Deployment limits for simultaneous open, reading and writing files. */
  constructor(private readonly limits: IndexPoolLimits) {}

  /**
   * Reserve before awaiting the opener so concurrent callers share one connection per file.
   * @param path - Trusted, stable file name for this user and session.
   * @param kind - Class of operation whose capacity is reserved.
   * @param open - Opens a fresh handle, or rejects without retaining a partial store.
   * @returns A lease, or a retryable saturation error if every eligible slot is in use.
   */
  async acquire(path: string, kind: 'readers' | 'writers', open: () => Promise<ContinuumMemoryIndexStore>): Promise<IndexLease> {
    if (this.closing) throw new Bm25StoreError('Session index pool is closed', 'closed')
    let entry = this.files.get(path)
    const limit = kind === 'readers' ? this.limits.maxReaders : this.limits.maxWriters
    if (!entry?.[kind] && this.active[kind] >= limit) {
      throw new Bm25StoreError(`Session index pool has no available ${kind}`, 'queue-saturated')
    }
    if (!entry) {
      let previous: Promise<void> | undefined
      if (this.files.size >= this.limits.maxOpen) {
        const idle = Array.from(this.files).find(([, file]) => !file.readers && !file.writers)
        if (!idle) throw new Bm25StoreError('All session index files are in use', 'queue-saturated')
        this.files.delete(idle[0])
        previous = idle[1].opening.then(store => store.close())
      }
      entry = { opening: Promise.resolve(previous).then(open), readers: 0, writers: 0 }
      this.files.set(path, entry)
    }
    const file = entry
    if (file[kind]++ === 0) this.active[kind]++
    let held = true
    const release = () => {
      if (!held) return
      held = false
      if (--file[kind] === 0) this.active[kind]--
      if (!file.readers && !file.writers && this.files.get(path) === file) {
        this.files.delete(path)
        this.files.set(path, file)
      }
      if (!this.active.readers && !this.active.writers) this.drained?.()
    }
    try {
      return { store: await file.opening, [Symbol.dispose]: release }
    } catch (error) {
      if (this.files.get(path) === file) this.files.delete(path)
      release()
      throw error
    }
  }

  /** @returns Completion of the last lease and all owned SQLite and reader-worker closures. */
  close(): Promise<void> {
    this.closing ??= (async () => {
      if (this.active.readers || this.active.writers) await new Promise<void>((resolve) => { this.drained = resolve })
      const stores = [...this.files.values()]
      this.files.clear()
      await Promise.all(stores.map(async file => (await file.opening).close()))
    })()
    return this.closing
  }
}
