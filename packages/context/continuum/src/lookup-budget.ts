/** Bound archive exploration during the first answer after a native replay. No source text is retained. */
import type { Context } from '@deepseek-ai/cordis'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-system-prompt'
import type {} from '@deepseek-ai/dsh-agent'

const lookups = new Set(['history_search', 'history_read', 'reflex_memory', 'memory_search'])
const finalInstruction = 'History lookup is finished. Answer now from the available evidence. State what is known and what is missing. '
  + 'Do not infer a total from only some of its parts or treat a missing value as zero. A failed lookup does not establish absence.'

class LookupWindow {
  readonly pending = new Map<string, string>()
  readonly seen = new Set<string>()
  rounds = 0
  misses = 0
  searched = false
  gained = false
  final = false
  delivered = false

  constructor(readonly boundary: number) {}

  private mark(key: string): void {
    if (this.seen.has(key)) return
    this.seen.add(key)
    this.gained = true
  }

  private observeFragments(text: string): void {
    const restored = /^Restored (\d+:\d+) \(\d+ characters\)\.$/u.exec(text)
    if (restored) {
      this.mark(`restored:${restored[1]}`)
      return
    }
    if (!text.startsWith('{')) return
    let result: unknown
    try {
      result = JSON.parse(text)
    } catch {
      // A truncated result does not establish another readable block.
      return
    }
    if (!result || typeof result !== 'object' || !('matches' in result) || !Array.isArray(result.matches)) return
    for (const item of result.matches as readonly unknown[]) {
      if (item && typeof item === 'object' && 'reference' in item && typeof item.reference === 'string'
        && /^\d+:\d+$/u.test(item.reference)) this.mark(`fragment:${item.reference}`)
    }
  }

  observe(event: SessionEvent): void {
    if (event.type === 'tool/call' && lookups.has(event.data.name)) {
      this.pending.set(event.data.callId, event.data.name)
    } else if (event.type === 'tool/result') {
      const message = event.data.message
      const tool = this.pending.get(message.toolCallId)
      if (!tool) return
      this.pending.delete(message.toolCallId)
      this.searched = true
      if (message.isError) return
      for (const block of message.content) {
        if (block.type !== 'text') continue
        if (tool === 'memory_search') {
          for (const row of block.text.matchAll(/^\[memory:(.+?) revision:(\d+) sources:/gmu)) this.mark(`record:${row[1]}:${row[2]}`)
          continue
        }
        if (tool === 'reflex_memory') {
          this.observeFragments(block.text)
          continue
        }
        // Results may quote prior tool output or the current question. Only original history positions are new evidence.
        for (const match of block.text.matchAll(/^(?:- event #(\d+) offset (\d+):|Source event #(\d+), characters (\d+)–)/gmu)) {
          const seq = Number(match[1] ?? match[3])
          if (!Number.isSafeInteger(seq) || seq >= this.boundary) continue
          this.mark(`${tool}:${seq}:${match[2] ?? match[4]}`)
        }
      }
    } else if (event.type === 'step/end' && this.searched) {
      this.rounds++
      this.misses = this.gained ? 0 : this.misses + 1
      this.searched = this.gained = false
    }
  }
}

/**
 * Restrict only the current replay answer. A new user input, turn end or disposal releases the restriction.
 * @param ctx - Memory plugin lifetime.
 * @param enabled - Current memory and coverage switches.
 * @param rounds - Maximum lookup-bearing model steps, not the number of individual calls.
 * @param misses - Consecutive lookup steps without a new source or page.
 */
export function installLookupBudget(ctx: Context, enabled: () => boolean, rounds: number, misses: number): void {
  const replay = new WeakMap<Session, number>()
  const windows = new WeakMap<Session, LookupWindow>()
  ctx.on('session/event', (session, event) => {
    const type: string = event.type
    if (type === 'debug/history-replay') {
      replay.set(session, Number(event.seq))
      return
    }
    if (event.type === 'turn/start') {
      const boundary = replay.get(session)
      replay.delete(session)
      if (boundary !== undefined && enabled()) windows.set(session, new LookupWindow(boundary))
      else windows.delete(session)
      return
    }
    if (event.type === 'turn/end') windows.delete(session)
    else windows.get(session)?.observe(event)
  })
  ctx.on('agent/inbox/claimed', ({ agent, message }) => {
    const window = windows.get(agent.session)
    if (window && message.source.kind === 'user') windows.set(agent.session, new LookupWindow(window.boundary))
  })
  ctx.on('system-prompt/assemble', async (_assembly, { agent, scope }, next) => {
    const result = await next()
    const window = agent && scope === agent && enabled() ? windows.get(agent.session) : undefined
    if (!window || (window.rounds < rounds && window.misses < misses)) return result
    window.final = true
    return { ...result, tools: [], sections: [...result.sections, {
      name: 'continuum:finish-history', text: finalInstruction, interpolate: false,
    }] }
  })
  ctx.on('tools/pre-execute', (exec, next) => {
    if (exec.agent && windows.get(exec.agent.session)?.final && enabled()) {
      return Promise.resolve({ kind: 'deny' as const, reason: 'History lookup has ended. Answer from the evidence already available.' })
    }
    return next()
  })
  ctx.on('agent/pre-step', async ({ agent }, next) => {
    const window = windows.get(agent.session)
    if (!window?.final || !enabled()) return next()
    if (window.delivered) return { kind: 'reject' as const, reason: 'The final answer request returned another tool call.' }
    const decision = await next()
    if (decision.kind === 'enter') window.delivered = true
    return decision
  })
  ctx.on('agent/disposed', ({ agent }) => {
    replay.delete(agent.session)
    windows.delete(agent.session)
  })
}
