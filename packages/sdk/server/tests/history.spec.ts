import { describe, expect, it } from 'vitest'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import { buildHistorySeed, type StandardHistoryMessage } from '../src/history.ts'

const history: StandardHistoryMessage[] = [
  { role: 'user', content: 'My brother is 28.' },
  { role: 'assistant', content: 'I will remember that.' },
  { role: 'user', content: 'How old is my brother?' },
]

function textOf(session: Session): string {
  return session.deriveMessages().flatMap(message => message.content)
    .map(block => block.type === 'text' ? block.text : '').join('\n')
}

describe('standard history replay', () => {
  it('seeds the native path with the same roles, text and order', () => {
    const session = Session.create(SessionId('control-history'), buildHistorySeed(history))
    expect(session.deriveMessages().map(message => message.role)).toEqual(['user', 'assistant', 'user'])
    expect(textOf(session)).toContain('My brother is 28.')
    expect(textOf(session)).toContain('I will remember that.')
    expect(textOf(session)).toContain('How old is my brother?')
    expect(textOf(session)).not.toContain('历史已导入 Continuum')
  })

  it('replays each user turn with its recorded assistant response when present', () => {
    const session = Session.create(SessionId('turned-history'), buildHistorySeed(history))

    const turns = session.snapshotEvents().filter(event => event.type === 'turn/start')
    const assistants = session.snapshotEvents().filter(event => event.type === 'assistant/message')
    expect(turns.map(event => event.data.turn)).toEqual([1, 2])
    expect(assistants.map(event => event.data.turn)).toEqual([1])
    expect(session.deriveMessages().map(message => message.role)).toEqual(['user', 'assistant', 'user'])
  })

  it('rejects unsupported roles at the history input boundary', () => {
    expect(() => buildHistorySeed([
      { role: 'system', content: 'not a user/assistant history message' },
    ] as StandardHistoryMessage[])).toThrow(/role/)
  })

  it('preserves empty historical text without generating replacement content', () => {
    const withEmpty = [
      { role: 'user' as const, content: 'Session Date: 2023/05/20\nhello' },
      { role: 'assistant' as const, content: '' },
      { role: 'user' as const, content: 'How are you?' },
    ]
    const session = Session.create(SessionId('empty-history'), buildHistorySeed(withEmpty))

    expect(session.deriveMessages().map(message => message.role)).toEqual(['user', 'assistant', 'user'])
    expect(session.snapshotEvents().filter(event => event.type === 'turn/start')).toHaveLength(2)
    expect(textOf(session)).toContain('hello')
    expect(textOf(session)).toContain('How are you?')
  })
})
