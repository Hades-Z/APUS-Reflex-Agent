/** Literal-only L1 taxonomy leakage checks over external trajectory corpora. */
import { createReadStream } from 'node:fs'
import { readdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'

export interface L1LabelOwner {
  readonly config: string
  readonly tagId: string
  readonly field: 'id' | 'label' | 'description' | 'path'
  readonly text: string
}

export interface L1LabelHit extends L1LabelOwner {
  readonly file: string
}

export interface L1LeakageReport {
  readonly fileCount: number
  readonly literalCount: number
  readonly hits: readonly L1LabelHit[]
}

/** Read every node, including inactive categories and every path level. */
export async function collectL1Labels(configRoot: string): Promise<ReadonlyMap<string, readonly L1LabelOwner[]>> {
  const labels = new Map<string, L1LabelOwner[]>()
  for (const entry of await readdir(configRoot, { withFileTypes: true })) {
    if (!entry.isFile() || !entry.name.endsWith('.json')) continue
    const config = join(configRoot, entry.name)
    const data: unknown = JSON.parse(await readFile(config, 'utf8'))
    if (typeof data !== 'object' || data === null || !('nodes' in data) || !Array.isArray(data.nodes)) {
      throw new TypeError(`invalid L1 taxonomy: ${config}`)
    }
    for (const node of data.nodes as { id: string; label: string; description: string; path: string[] }[]) {
      const fields = [
        ['id', [node.id]], ['label', [node.label]], ['description', [node.description]], ['path', node.path],
      ] as const
      for (const [field, values] of fields) {
        for (const text of values) {
          const owner = { config: entry.name, tagId: node.id, field, text }
          labels.set(text, [...labels.get(text) ?? [], owner])
        }
      }
    }
  }
  return labels
}

async function trajectoryFiles(root: string): Promise<readonly string[]> {
  const files: string[] = []
  for (const entry of await readdir(root, { withFileTypes: true })) {
    const path = join(root, entry.name)
    if (entry.isDirectory()) files.push(...await trajectoryFiles(path))
    else if (entry.isFile()) files.push(path)
  }
  return files.sort()
}

function literalPattern(labels: ReadonlyMap<string, readonly L1LabelOwner[]>): RegExp | undefined {
  const values = [...labels.keys()].sort((left, right) => right.length - left.length)
  return values.length === 0 ? undefined : new RegExp(values.map(value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'gu')
}

/** Scan literal UTF-8 text without printing or rewriting any trajectory content. */
export async function scanL1LabelLeakage(
  configRoot: string,
  trajectoryRoots: readonly string[],
  chunkSize = 8 * 1024 * 1024,
): Promise<L1LeakageReport> {
  const labels = new Map(await collectL1Labels(configRoot))
  const literalCount = labels.size
  const overlap = Math.max(0, ...[...labels.keys()].map(value => value.length)) - 1
  const hits: L1LabelHit[] = []
  let fileCount = 0
  for (const root of trajectoryRoots) {
    for (const file of await trajectoryFiles(root)) {
      fileCount += 1
      if (labels.size === 0) return { fileCount, literalCount, hits }
      let tail = ''
      for await (const chunk of createReadStream(file, { encoding: 'utf8', highWaterMark: chunkSize })) {
        const data = tail + chunk
        const pattern = literalPattern(labels)
        if (pattern === undefined) break
        for (const match of data.matchAll(pattern)) {
          const text = match[0]
          for (const owner of labels.get(text) ?? []) hits.push({ file, ...owner })
          labels.delete(text)
        }
        tail = overlap > 0 ? data.slice(-overlap) : ''
      }
    }
  }
  return { fileCount, literalCount, hits }
}
