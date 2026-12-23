/** Session-owned work references. Only live, authorized messages supply their contents. */
import { createUserMessage, type Message, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { ProjectionDefinition } from '@deepseek-ai/dsh-session-projection'
import { z } from 'zod'
import type { WorkEvidence } from './persistence.ts'
import type { WorkPlan } from './request-history.ts'

export interface WorkSettings {
  readonly mode: 'off' | 'shadow' | 'active'
  readonly maxRefs: number
  readonly maxBytes: number
  readonly maxAgeMs: number
  readonly advice: boolean
}

const workSchema = z.object({
  refs: z.array(z.object({ id: z.string(), time: z.number(), turn: z.number(), step: z.number() })),
  turn: z.number(),
})
type WorkState = z.infer<typeof workSchema>

declare module '@deepseek-ai/dsh-session-projection/types' {
  interface SessionProjectionStateMap { continuumWork: WorkState }
}

/** Fold only committed source references, including restored prefixes; never replay a tool or a judgement.
 * @param settings - Limits for one Session's materialized view.
 * @returns Host-only projection with no client payload.
 */
export function workProjection(settings: WorkSettings): ProjectionDefinition<'continuumWork'> {
  return { key: 'continuumWork', stateSchema: workSchema, stateVersion: 1,
    init: () => ({ refs: [], turn: 0 }),
    apply(state, event) {
      if (event.type === 'turn/start') return { ...state, turn: event.data.turn }
      let id: string
      let step = 0
      if (event.type === 'user/message' && event.data.source.kind === 'user') id = event.data.id
      else if (event.type === 'assistant/message' && !event.data.interrupted || event.type === 'tool/result') {
        id = event.data.message.id
        step = event.data.step
      } else return state
      const ref = { id, time: event.time, turn: state.turn, step }
      return { turn: state.turn, refs: [...state.refs, ref].slice(-settings.maxRefs) }
    },
  }
}

export interface WorkGroup {
  readonly ids: string[]
  readonly priority: number
  readonly requires?: readonly string[]
}

/** Identify repeated observations and workspace transitions, never grant execution permission. */
function observation(tool: string, args: string): { key?: string; transition?: boolean } {
  let value: unknown
  try { value = JSON.parse(args) } catch { return {} }
  if (!value || typeof value !== 'object') return {}
  if (tool === 'read' || tool === 'write' || tool === 'edit') {
    if ('path' in value && typeof value.path === 'string' && value.path) return { key: `file:${value.path}` }
  }
  if (tool === 'bash' && 'command' in value && typeof value.command === 'string') {
    const command = value.command.trim()
    const read = /^(?:cat|sed[ \t]+-n[ \t]+(['"]?)\d+(?:,\d+)?p\1)[ \t]+(?:--[ \t]+)?([\w./][\w./-]*)$/u.exec(command)
    if (read?.[2]) return { key: `file:${read[2]}` }
    // A workspace switch makes old file contents unsafe even when its outcome is unavailable.
    const transition = /(?:^|[;&|\n])\s*git\s+(?:-C\s+\S+\s+)?(?:checkout|switch|reset|restore|rebase|merge)(?:\s|$)/u.test(command)
    return { key: `command:${command}`, transition }
  }
  return {}
}

/** Derive eligible native groups from references that still belong to the active message surface.
 * @param state - Restored and incrementally advanced work references.
 * @param messages - Original messages after the Session's replacement rules.
 * @param settings - Per-session limits.
 * @param position - Owner of the next model call.
 * @param current - Revalidate the read before final projection.
 * @returns Candidates in newest-first order, with stale results excluded before capacity trimming.
 */
export function prepareWork(state: WorkState, messages: readonly Message[], settings: WorkSettings,
  position: { turn: number; step: number }, current: () => boolean): WorkPlan {
  const earliest = Date.now() - settings.maxAgeMs
  const refs = new Map(state.refs.slice(-settings.maxRefs).filter(row => row.time >= earliest).map(row => [row.id, row]))
  const groups: WorkGroup[] = []
  const observed = new Set<string>()
  let workspaceChanged = false
  let latestReceipt = false
  let results: Extract<Message, { role: 'tool' }>[] = []
  for (let i = messages.length - 1; i >= 0 && refs.size; i--) {
    const message = messages[i]
    if (!message) continue
    const ref = refs.get(message.id)
    if (!ref) { results = []; continue }
    refs.delete(message.id)
    if (message.role === 'tool') { results.push(message); continue }
    const feedback = results.reverse()
    const ids = [message.id, ...feedback.map(result => result.id)]
    results = []
    if (message.role === 'user' && message.source.kind === 'user') {
      if (ref.turn !== position.turn) groups.push({ ids, priority: 1 })
      continue
    }
    if (message.role !== 'assistant') continue
    const calls = message.content.filter(block => block.type === 'tool-call')
    const observations = calls.map(call => observation(call.name, call.arguments))
    const stale = observations.some(({ key }) => key !== undefined && (observed.has(key) || (workspaceChanged && key.startsWith('file:'))))
    for (const { key, transition } of observations) {
      if (key !== undefined) observed.add(key)
      if (transition) workspaceChanged = true
    }
    // An unknown relationship is not a dependency. A known replacement still wins before ranking.
    if (stale) continue
    // A confirmed transition is a historical event, not a claim about the current checkout.
    // Pair by call id so another command's output cannot promote this group.
    const receipt = !latestReceipt && ref.turn === position.turn && calls.some((call, index) => {
      const result = feedback.find(row => row.toolCallId === call.id)
      if (!result || result.isError) return false
      if (call.name === 'write' || call.name === 'edit') return true
      return observations[index]?.transition && result.content.some(block => block.type === 'text'
        && /^(?:Switched to |HEAD is now at |Already on )/mu.test(block.text))
    })
    if (receipt) latestReceipt = true
    groups.push({ ids, priority: receipt ? -1 : groups.length === 0 ? 0 : 2 })
  }
  return { ...position, current, groups }
}

/** Keep the whole quoted group or skip it. Never pass reasoning blocks or a history lookup back for classification.
 * @param plan - Eligible original groups.
 * @param messages - Current message surface.
 * @param maxBytes - Combined UTF-8 candidate limit.
 * @returns Complete bounded quotes with their original identifiers.
 */
export function workRows(plan: WorkPlan, messages: readonly Message[], maxBytes: number) {
  const byId = new Map<string, Message>(messages.map(message => [message.id, message]))
  const rows: { ids: readonly string[]; text: string }[] = []
  for (const group of plan.groups) {
    const quotes: string[] = []
    const ids = new Set<string>()
    let skip = false
    for (const id of group.ids) {
      const message = byId.get(id)
      if (!message) { skip = true; break }
      if (message.role === 'tool' && !ids.delete(message.toolCallId)) { skip = true; break }
      const parts: string[] = []
      for (const block of message.content) {
        if (block.type === 'text') parts.push(block.text)
        if (block.type === 'tool-call') {
          if (ids.has(block.id) || ['memory_search', 'history_search', 'history_read', 'search_shared_history', 'reflex_memory'].includes(block.name)) skip = true
          ids.add(block.id)
          parts.push(block.name)
        }
      }
      quotes.push(`${message.role}: ${parts.join(' ')}`)
    }
    if (skip || ids.size) continue
    const text = quotes.join('\n')
    const bytes = Buffer.byteLength(text)
    if (bytes > maxBytes) continue
    rows.push({ ids: group.ids, text })
    maxBytes -= bytes
  }
  return rows
}

/** Apply only exact bindings. Advice never substitutes for the cited messages.
 * @param plan - Local selection.
 * @param evidence - Classified sources and their labels.
 * @param advice - Whether to surface decision-specific gaps.
 * @returns Updated priorities and an optional source-dependent notice.
 */
export function applyWorkAnswers(plan: WorkPlan, evidence: WorkEvidence, advice: boolean): { plan: WorkPlan; notice?: UserMessage } {
  const labels = evidence.labels
  if (!labels || labels.length !== evidence.groups.length) return { plan }
  const byGroup = new Map(evidence.groups.map((ids, i) => [JSON.stringify(ids), labels[i]]))
  const matches = plan.groups.filter(g => byGroup.has(JSON.stringify(g.ids)))
  if (byGroup.size !== labels.length || matches.length !== labels.length) return { plan }
  const gaps = new Set<string>()
  const sources: string[] = []
  const groups = plan.groups.map((group) => {
    const tags = byGroup.get(JSON.stringify(group.ids))
    if (!tags) return group
    for (const label of tags) {
      if (label === 'counter') gaps.add('Check the counterexample before relying on the earlier assumption.')
      if (label === 'gap') gaps.add('The result is unverified. Check the missing evidence before claiming completion.')
      if (label === 'repeat') gaps.add('Check the previous result before repeating the same operation.')
      if (label === 'risk') gaps.add('Recheck the current target and authorization before acting.')
    }
    if (group.ids[0] && tags.some(t => ['gap', 'counter', 'repeat', 'risk'].includes(t))) sources.push(group.ids[0])
    const priority = tags.some(t => ['counter', 'condition', 'gap', 'risk', 'requirement'].includes(t)) ? 0
      : tags.some(t => ['result', 'verified', 'finding', 'repeat'].includes(t)) ? 1 : group.priority
    // A correction is meaningful only with the newer group from this exact decision, not a later step's first group.
    const anchor = matches[0]
    const correction = anchor && anchor !== group && anchor.ids[0] && tags.includes('needsUpdate')
      && JSON.stringify(anchor.ids) === JSON.stringify(evidence.groups[0]) ? anchor.ids[0] : undefined
    return { ...group, priority: Math.min(priority, group.priority),
      ...(correction ? { requires: [...group.requires ?? [], correction] } : {}) }
  })
  if (!advice || !gaps.size) return { plan: { ...plan, groups, evidence } }
  const notice = createUserMessage({ source: { kind: 'continuum-work', form: 'notice', summary: 'Work evidence to check' },
    content: [{ type: 'text', text: [...gaps].join(' ') }] })
  const reminder = { ids: [notice.id], priority: 1, requires: sources }
  return { plan: { ...plan, evidence, notice: notice.id, groups: [...groups, reminder] }, notice }
}
