import { describe, expect, it } from 'vitest'
import { directionQuestions } from '../src/evidence-questions.ts'

describe('original-query retrieval point nominations', () => {
  it('uses only spare direction decisions and keeps the original question when none are available', () => {
    const source = 'Which Cedar Lake rate applies, and which Blue River rate applies?'
    const old = directionQuestions(source)
    const full = directionQuestions(source, source.length, 16)
    expect(Object.keys(full.request.questions)).toHaveLength(16)
    expect(Object.keys(old.request.questions)).toEqual(Object.keys(full.request.questions))
    const spare = directionQuestions('Which Cedar Lake rate applies?', 500, 16)
    const keys = Object.keys(spare.request.questions)
    expect(keys).toContain('d0_fact')
    expect(keys.some(key => key.startsWith('n0_'))).toBe(true)
    expect(keys.length).toBeGreaterThan(8)
    expect(keys.length).toBeLessThanOrEqual(16)
    expect(directionQuestions('Which Cedar Lake rate applies?', 500, 9).request.questions).toHaveProperty('n0_0')
    const selected = spare.decode(new Set(keys.filter(key => key.startsWith('n0_'))))
    expect(selected[0]?.text).toBe('Which Cedar Lake rate applies?')
    expect(selected.slice(1).some(target => target.text === 'Cedar Lake rate')).toBe(true)
    expect(selected.every(target => 'Which Cedar Lake rate applies?'.includes(target.text))).toBe(true)
    expect(directionQuestions(source, source.length, 16).decode(new Set()).map(target => target.text))
      .toEqual(old.decode(new Set()).map(target => target.text))
  })

  it('gives equivalent noun phrases the same nomination opportunity without a subject-specific word list', () => {
    const spans = (noun: string) => {
      const question = directionQuestions(`Which Cedar Lake ${noun} applies?`, 500, 16)
      return Object.entries(question.request.questions).filter(([key]) => key.startsWith('n'))
        .map(([, value]) => /原文位置 (\d+:\d+)/u.exec(value.instructions)?.[1])
    }
    expect(spans('path')).toEqual(spans('rate'))
  })

  it('recovers only source spans and leaves a restrictive clause attached to every narrower point', () => {
    const source = 'Which North Ridge records exclude deleted entries?'
    const direction = directionQuestions(source, 500, 16)
    const keys = Object.keys(direction.request.questions)
    const answers = new Set(keys.filter(key => key.startsWith('n0_') || key.startsWith('a0_')))
    const targets = direction.decode(answers)
    expect(targets[0]?.text).toBe(source)
    expect(targets.slice(1).every(target => target.text.includes('exclude deleted entries'))).toBe(true)
    expect(targets.every(target => source.includes(target.text))).toBe(true)
  })

  it('keeps Unicode graphemes intact and never manufactures a missing comparison premise', () => {
    const source = '东区👩🏽‍🔬本季用水量是多少，哪个区降幅更大？'
    const direction = directionQuestions(source, 500, 16)
    const nominations = Object.entries(direction.request.questions).filter(([key]) => key.startsWith('n'))
    expect(nominations.length).toBeGreaterThan(0)
    for (const [, item] of nominations) {
      const span = /原文位置 (\d+):(\d+)：«([^»]+)»/u.exec(item.instructions)
      expect(span).not.toBeNull()
      if (!span) continue
      const start = Number(span[1])
      const end = Number(span[2])
      expect(source.slice(start, end)).toBe(span[3])
      expect(source[start - 1] ?? '').not.toMatch(/[\uD800-\uDBFF]/u)
      expect(source[end] ?? '').not.toMatch(/[\uDC00-\uDFFF\p{M}\u200D]/u)
    }
    const targets = direction.decode(new Set(Object.keys(direction.request.questions).filter(key => key.startsWith('n'))))
    expect(targets.every(target => source.includes(target.text))).toBe(true)
    expect(targets.every(target => !target.text.includes('上季'))).toBe(true)
  })
})
