import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { registerHooks } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { pathToFileURL } from 'node:url'

const pluginUrl = new URL('../web-release-history.mjs', import.meta.url)
const harness = new URL('../../', import.meta.url)
const prompt = '暖棕色染了三周发尾发干，朋友让用紫色洗发水，手头的护发素还能用吗？'

async function capturePreStep() {
  const path = await mkdtemp(join(tmpdir(), 'apus-web-history-'))
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      return next(specifier.startsWith('/workspace/')
        ? new URL(specifier.slice('/workspace/'.length), harness).href : specifier, context)
    },
  })
  try {
    const samples = [
      { seq: 31, role: 'assistant', content: 'Clean the air conditioner filter to keep it running.' },
      { seq: 32, role: 'user', content: 'I chose warm brunette to blend my grey hairs. What hair care routine will maintain the color?' },
      { seq: 33, role: 'assistant', content: 'To maintain your new hair color, use a color-protecting shampoo and moisturizing conditioner.' },
    ]
    const archive = JSON.stringify([...samples, ...Array.from({ length: 476 }, (_, index) => ({
      seq: 34 + index, role: 'assistant', content: 'Next item on the reading list.',
    }))])
    const digest = createHash('sha256').update(archive).digest('hex')
    const code = (await readFile(pluginUrl, 'utf8')).replace(/(?<=const archiveDigest = ')[a-f0-9]{64}/u, digest)
    const fixture = join(path, 'plugin.mjs')
    await writeFile(fixture, code)
    await writeFile(join(path, 'history.json'), archive)
    const { apply } = await import(pathToFileURL(fixture).href)
    let listener
    await apply({
      on(event, callback) {
        assert.equal(event, 'agent/pre-step')
        listener = callback
      },
      effect: fn => fn(),
      systemPrompt: { section: () => () => {}, getSectionOrder: () => 0 },
      tools: { register: () => () => {} },
    })
    return async (text, step = 1, entrypoint = 'web') => {
      const input = { role: 'user', source: { kind: 'user', entrypoint }, content: [{ type: 'text', text }] }
      return (await listener({ step, signal: new AbortController().signal }, async () => ({ kind: 'enter', messages: [input] }))).messages
    }
  } finally {
    await rm(path, { recursive: true })
    // The callback resolves the message factory on its first invocation.
    hooks.deregister()
  }
}

test('首次 Web 请求补入染后护发的两个历史出处，不召回空调或向 SDK 注入', async () => {
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      return next(specifier.startsWith('/workspace/')
        ? new URL(specifier.slice('/workspace/'.length), harness).href : specifier, context)
    },
  })
  try {
    const messages = await capturePreStep()
    const [, recall] = await messages(prompt)
    assert.ok(recall, '护发问题首次请求应收到共享历史')
    const evidence = JSON.parse(recall.content[0].text.split('\n')[1]).matches
    assert.deepEqual(evidence.map(match => match.sourceSeq).sort((a, b) => a - b), [32, 33])
    assert.equal((await messages('请回复 ZORPQUUXXYZ。')).length, 1)
    assert.equal((await messages(prompt, 2)).length, 1)
    assert.equal((await messages(prompt, 1, 'sdk')).length, 1)
  } finally {
    hooks.deregister()
  }
})
