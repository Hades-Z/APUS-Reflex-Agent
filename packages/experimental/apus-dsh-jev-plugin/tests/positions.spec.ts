import { expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import Jev, { JevProtocolError, SystemOneProvider } from '../src/index.ts'

const input = { instruction: 'Score each topic.', prefill: 'Art? Answer: No\nMath? Answer: No', count: 2 }
const config = { id: 'test', model: 'APUS-Reflex-9B', protocol: 'chat-completions', endpoint: 'http://localhost/v1', timeoutMs: 1000, effort: 'low' } as const
const scores = { version: 1, yes_id: 7179, no_id: 2233, positions: [13, 19], yes: [-0.4, -3], no: [-2, -0.1] }
const reply = { model: config.model, usage: { prompt_tokens: 20, completion_tokens: 1 }, choices: [{ index: 0 }], jev_scores: scores }

it('scores every marked position in one authenticated request without full prompt probabilities', async () => {
  const fetcher = vi.fn(async (_url: RequestInfo | URL, _options?: RequestInit) => Response.json(reply))
  const provider = new SystemOneProvider({ ...config, fetcher, resolveApiKey: async () => 'fixture' })
  await expect(provider.scorePositions(input)).resolves.toEqual({
    model: reply.model, jev_scores: scores, usage: { inputTokens: 20, outputTokens: 1 } })
  expect(fetcher).toHaveBeenCalledOnce()
  const [url, options] = fetcher.mock.calls[0] ?? []
  expect(url).toBe('http://localhost/v1/chat/completions')
  expect(new Headers(options?.headers).get('authorization')).toBe('Bearer fixture')
  expect(JSON.parse(typeof options?.body === 'string' ? options.body : '{}')).toEqual({
    model: config.model, temperature: 0, max_tokens: 1, n: 1,
    messages: [{ role: 'user', content: input.instruction }, { role: 'assistant', content: input.prefill }],
    continue_final_message: true, add_generation_prompt: false,
    chat_template_kwargs: { enable_thinking: false }, vllm_xargs: { jev_score_v1: 2 } })
})

it.each([{}, { ...scores, version: 2 }, { ...scores, yes_id: 13602 }, { ...scores, no_id: 8725 },
  { ...scores, yes: [-1] }, { ...scores, no: [-1, 0.2] }, { ...scores, no: [null, -1] },
  { ...scores, positions: [13, 13] }, { ...scores, positions: [18, 10] }, { ...scores, positions: [13, 20] },
])('rejects incomplete or inconsistent scores without a fallback: %j', async (value) => {
  const fetcher = vi.fn(async () => Response.json({ ...reply, jev_scores: value }))
  await expect(new SystemOneProvider({ ...config, fetcher }).scorePositions(input))
    .rejects.toMatchObject({ failure: { code: 'invalid-response' } })
  expect(fetcher).toHaveBeenCalledOnce()
})

it('rejects invalid budgets and markers before resolving credentials or dispatching', async () => {
  const fetcher = vi.fn(async () => Response.json(reply))
  const resolveApiKey = vi.fn(async () => 'fixture')
  const provider = new SystemOneProvider({ ...config, fetcher, resolveApiKey })
  for (const patch of [{ count: 1 }, { count: 0 }, { count: 401, prefill: 'Q? Answer: No\n'.repeat(401) },
    { instruction: ' Answer: No' }, { instruction: '测'.repeat(45_000) }]) {
    await expect(provider.scorePositions({ ...input, ...patch })).rejects.toBeInstanceOf(JevProtocolError)
  }
  await expect(new SystemOneProvider({ ...config, protocol: 'openjev', fetcher }).scorePositions(input)).rejects.toBeInstanceOf(JevProtocolError)
  expect(fetcher).not.toHaveBeenCalled()
  expect(resolveApiKey).not.toHaveBeenCalled()
})

it('honors cancellation while credentials are pending and never dispatches late', async () => {
  const credential = Promise.withResolvers<string>()
  const fetcher = vi.fn(async () => Response.json(reply))
  const stop = new AbortController()
  const pending = new SystemOneProvider({ ...config, fetcher, resolveApiKey: () => credential.promise }).scorePositions(input, stop.signal)
  stop.abort(new Error('cancelled'))
  await expect(pending).rejects.toThrow('cancelled')
  credential.resolve('fixture')
  await Promise.resolve()
  expect(fetcher).not.toHaveBeenCalled()
})

it('shares a single permit with ordinary decisions without splitting a marked request', async () => {
  const ctx = new Context()
  const release = Promise.withResolvers<Response>()
  const started = Promise.withResolvers<undefined>()
  const fetcher = vi.spyOn(globalThis, 'fetch').mockImplementationOnce(async () => { started.resolve(undefined); return release.promise })
    .mockImplementation(async () => Response.json(reply))
  try {
    await ctx.plugin(Jev, { endpoint: config.endpoint, model: config.model, protocol: config.protocol,
      maxConcurrentRequests: 1, questionsPerRequest: 1 })
    const old = ctx.jev.decide({ state: 'fixture', questions: { q: { type: 'noul' } } })
    await started.promise
    const stop = new AbortController()
    const pending = ctx.jev.scorePositions(input, stop.signal)
    const next = ctx.jev.scorePositions(input)
    stop.abort(new Error('queued'))
    await expect(pending).rejects.toThrow('queued')
    expect(fetcher).toHaveBeenCalledOnce()
    release.resolve(new Response('unavailable', { status: 503 }))
    await expect(old).resolves.toMatchObject({ kind: 'unknown', failure: { code: 'http' } })
    await expect(next).resolves.toMatchObject({ jev_scores: scores })
    expect(fetcher).toHaveBeenCalledTimes(2)
  } finally {
    release.resolve(new Response())
    fetcher.mockRestore()
    await ctx.fiber.dispose()
  }
})
