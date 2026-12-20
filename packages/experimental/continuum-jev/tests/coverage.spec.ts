import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { beforeAll, expect, it } from 'vitest'
import { boot } from '@deepseek-ai/dsh-app-boot'
import type { ContinuumMemorySelector } from '@deepseek-ai/dsh-continuum'
import ContinuumJev from '../src/index.ts'

let selector: ContinuumMemorySelector
beforeAll(async () => {
  const root = await mkdtemp(join(tmpdir(), 'continuum-coverage-'))
  const path = join(root, 'cordis.yml')
  await writeFile(path, JSON.stringify([{ id: 'selection', name: 'cordis:selection', config: { mode: 'active' } }]))
  const ctx = await boot('coverage', path, [], (context) => { context.loader.builtins.selection = ContinuumJev })
  selector = ctx.get('continuumMemorySelector')!
  return async () => {
    await ctx.fiber.dispose()
    await rm(root, { recursive: true, force: true })
  }
})

it('requests the missing object rather than assigning the name of a similar object', () => {
  const query = 'Current Date: 2025/09/20 12:00\nQuestion: What is the name of my sailboat?\nAnswer:'
  const related = { id: 'related', role: 'user', excerpt: 'My motorboat is named Magnolia.' } as const
  const incomplete = selector.assessCoverage?.(query, [related])
  expect(incomplete?.missing).toEqual(['sailboat'])
  expect(incomplete?.notes.get(related.id)).toContain('not established')
  const checked = selector.assessCoverage!(query, [related, { id: 'name', role: 'user', excerpt: 'My sailboat is named Rose.' }])
  expect(checked.missing).toEqual([])
  expect(checked.order).toEqual(['name', 'related'])
})

it('distinguishes user constraints from an assistant suggestion and uses the requested speaker', () => {
  const offer = { id: 'offer', role: 'assistant', excerpt: 'You could try coffee.' } as const
  const refusal = { id: 'refusal', role: 'user', excerpt: 'I avoid coffee.' } as const
  const query = 'Can you recommend coffee for me?'
  const recommendation = selector.assessCoverage!(query, [offer, refusal])
  expect(recommendation.order).toEqual(['refusal', 'offer'])
  expect(recommendation.notes.get('refusal')).toContain('exclusion')
  expect(selector.assessCoverage!(query, [offer]).missing).toContain('coffee')
  const history = selector.assessCoverage!('What coffee did you suggest?', [refusal, offer])
  expect(history.order).toEqual(['offer', 'refusal'])
  expect(history.missing).toEqual([])
  expect(selector.assessCoverage!('What coffee did I buy?', [
    { id: 'plan', role: 'user', excerpt: 'I might buy coffee.' },
  ]).missing).toContain('coffee')
})

it('adds only separately supported item amounts and does not equate list size with coverage', () => {
  const query = 'How much did I spend in total on pens, paper and labels?'
  const pens = { id: 'p', role: 'user', excerpt: 'I paid $4.10 for pens.' } as const
  const paper = { id: 's', role: 'user', excerpt: 'I spent $4.10 on paper.' } as const
  const labels = { id: 'l', role: 'user', excerpt: 'I paid $6 for labels.' } as const
  const partial = selector.assessCoverage!(query, [pens, paper, { ...labels, excerpt: 'I was thinking about labels.' }])
  expect(partial.missing).toEqual(['labels'])
  const full = selector.assessCoverage!(query, [pens, { ...pens, id: 'copy' }, paper, labels])
  expect(full.missing).toEqual([])
  expect(full.order).toEqual(['p', 's', 'l', 'copy'])
  expect(full.notes.get('p')).toContain('$4.10 + $4.10 + $6 = $14.20')
  for (const excerpt of ['I paid €6 for labels.', 'I spent $6 on paper and labels.', 'Labels cost $6 per month.', 'I never paid $6 for labels.', 'I almost paid $6 for labels.']) {
    const uncertain = selector.assessCoverage!(query, [pens, paper, { ...labels, excerpt }])
    expect([...uncertain.notes.values()].join(' ')).not.toContain(' = ')
    expect(uncertain.missing.length).toBeGreaterThan(0)
  }
})

it('flags a repeated charge inside a longer message without adding unrelated purchases of the same price', () => {
  const evidence = [
    'I bought my pass for $15. I also got a new set of seat covers installed, which were $40.',
    'By the way, I recently got a new set of seat covers installed, which were $40. They look great!',
    'I bought my car mats for $40.',
    'Correction: the store refunded the $15 for the pass.',
  ].map((excerpt, i) => ({ id: String(i), role: 'user' as const, excerpt }))
  const report = selector.assessCoverage!('How much total money have I spent on my car this year?', evidence)
  expect(report.notes.get('1')).toContain('same purchase')
  expect(report.notes.get('2') ?? '').not.toContain('same purchase')
  expect(report.notes.get('3')).toContain('refund')
  expect(report.missing.length).toBeGreaterThan(0)
  expect(report.order.toSorted()).toEqual(['0', '1', '2', '3'])
  expect([...report.notes.values()].join(' ')).not.toContain(' = ')
})

it('binds stated relative dates to the original session, not to the latest question', () => {
  const query = 'Current Date: 2026/05/12 (Tue) 08:43\nQuestion: How many days since I adopted Milo?\nAnswer:'
  const event = { id: 'milo', role: 'user', date: '2026-05-04T18:30', excerpt: 'I adopted Milo yesterday.' } as const
  const checked = selector.assessCoverage!(query, [event])
  expect(checked.notes.get('milo')).toContain('2026-05-03')
  expect(checked.notes.get('milo')).toContain('9 days')
  expect(checked.missing).toEqual([])
  for (const date of ['2026-02-31', '2026-05-16', 'unknown']) {
    const ambiguous = selector.assessCoverage!(query, [{ ...event, date }])
    expect(ambiguous.missing.length).toBeGreaterThan(0)
    expect(ambiguous.notes.get('milo')).not.toContain('9 days')
  }
})

it('uses the requested version of a fact and does not treat a full page as an exhaustive count', () => {
  const then = { id: 'then', role: 'user', date: '2024-01-10', excerpt: 'I keep my notebooks at home.' } as const
  const now = { id: 'now', role: 'user', date: '2025-09-23', excerpt: 'I keep my notebooks at school now.' } as const
  expect(selector.assessCoverage!('Where do I currently keep my notebooks?', [then, now]).order).toEqual(['now', 'then'])
  expect(selector.assessCoverage!('Where did I originally keep my notebooks?', [now, then]).order).toEqual(['then', 'now'])
  const reminders = Array.from({ length: 8 }, (_, i) => ({ ...now, id: String(i), excerpt: 'I own two notebooks.' }))
  const count = selector.assessCoverage!('How many notebooks do I own?', reminders)
  expect(count.missing).toContain('notebooks')
  expect(count.notes.get('0')).toContain('distinct events')
})


it('requires the requested attribute in the same claim, not scattered subject words', () => {
  const query = 'What is the name of my pet rabbit?'
  const pet = { id: 'pet', role: 'user', excerpt: 'I have a pet rabbit. My cat is named Miro.' } as const
  const gap = selector.assessCoverage!(query, [pet])
  expect(gap.missing.length).toBeGreaterThan(0)
  expect(gap.notes.get('pet')).toContain('not established')
  expect(selector.assessCoverage!(query, [{ ...pet, excerpt: 'My pet rabbit is named Birch.' }]).missing).toEqual([])
})

it('retains contradictory user claims instead of declaring either one established', () => {
  const records = [{ id: 'a', role: 'user', excerpt: 'My rabbit is named Holly.' },
    { id: 'b', role: 'user', excerpt: 'My rabbit is named Maple.' }] as const
  const report = selector.assessCoverage!('What is the name of my rabbit?', records)
  expect(report.missing.length).toBeGreaterThan(0)
  expect(report.notes.get('a')).toMatch(/conflict/iu)
})
