import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { getEventListeners } from 'node:events'
import type { LLMResponse, Message, TextBlock } from '@noetaris/harness-types'
import type { Observer, TelemetryContext } from '@noetaris/harness'

const mockCreate = vi.fn()
const mockRetrieve = vi.fn()

vi.mock('@anthropic-ai/sdk', () => {
  function MockAnthropic() {
    return { messages: { create: mockCreate }, models: { retrieve: mockRetrieve } }
  }
  return { default: MockAnthropic }
})

import { Claude } from './claude.js'
import type { ClaudeOptions } from './claude.js'
import { MockClaude, MockClaudeEmptyQueueError } from './mock-claude.js'

// Stands in for the SDK's APIUserAbortError, which drops the signal's reason.
class FakeSdkAbortError extends Error {
  constructor() {
    super('Request was aborted.')
    this.name = 'FakeSdkAbortError'
  }
}

const endTurn = {
  content: [{ type: 'text', text: 'ok' }],
  stop_reason: 'end_turn',
  usage: { input_tokens: 10, output_tokens: 5 },
}

const stepCtx = { agentId: 'a1', sessionId: 's1', runId: 'r1', stepName: 'callModel' }
const passthrough: TelemetryContext['within'] = (_type, _payload, fn) => fn()

function telemetryFor(observer: Observer): TelemetryContext {
  return { observer, stepContext: stepCtx, within: passthrough }
}

// An observer that keeps each event's name and payload.
function recordingObserver() {
  const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const observer: Observer = {
    onEvent: (_ctx, type, payload) => { events.push({ type, payload: payload as Record<string, unknown> }) },
  }
  return {
    observer,
    events,
    types: () => events.map(e => e.type),
    request: () => events.find(e => e.type === 'llm.request')!.payload,
    response: () => events.find(e => e.type === 'llm.response')!.payload,
    error: () => events.find(e => e.type === 'llm.error')!.payload,
  }
}

// A create() that behaves like the SDK on abort: it waits until its signal aborts, then rejects
// with its own error. Called without a signal it rejects at once, so a missing pass-through fails fast.
function createWaitingOnSignal() {
  return (_params: unknown, options?: { signal?: AbortSignal }) => new Promise((_resolve, reject) => {
    const signal = options?.signal
    if (signal === undefined) {
      reject(new Error('no signal'))
      return
    }
    signal.addEventListener('abort', () => reject(new FakeSdkAbortError()), { once: true })
  })
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((r) => { resolve = r })
  return { promise, resolve }
}

const params = () => mockCreate.mock.calls[0]![0] as Record<string, unknown>

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(endTurn)
  mockRetrieve.mockResolvedValue({ max_input_tokens: 200000 })
})

describe('Claude — cancellation', () => {

  it('rejects with the reason and emits nothing when the signal is already aborted', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled before start')
    controller.abort(reason)
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const error = await claude.invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(reason)
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockRetrieve).not.toHaveBeenCalled()
  })

  it('passes the signal to the SDK and rejects with the reason when it aborts during the call', async () => {
    mockCreate.mockImplementation(createWaitingOnSignal())
    const controller = new AbortController()
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const pending = claude.invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.waitFor(() => expect(mockCreate).toHaveBeenCalled())
    controller.abort()
    const error = await pending

    expect(error).toBe(controller.signal.reason)
    expect((error as Error).name).toBe('AbortError')
    expect(mockCreate.mock.calls[0]![1].signal).toBe(controller.signal)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
    expect(rec.error().error).toBe(controller.signal.reason)
    expect(rec.error().callId).toBe(rec.request().callId)
  })

  it('keeps a non-Error abort reason unchanged', async () => {
    mockCreate.mockImplementation(createWaitingOnSignal())
    const controller = new AbortController()
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const pending = claude.invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.waitFor(() => expect(mockCreate).toHaveBeenCalled())
    controller.abort('stop now')
    const error = await pending

    expect(error).toBe('stop now')
    expect(rec.error().error).toBe('stop now')
  })

  it('checks the signal again after the context-window lookup, without passing it to the lookup', async () => {
    const lookup = deferred<{ max_input_tokens: number }>()
    mockRetrieve.mockReturnValueOnce(lookup.promise)
    const controller = new AbortController()
    const reason = new Error('cancelled during lookup')
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const pending = claude.invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.waitFor(() => expect(mockRetrieve).toHaveBeenCalled())
    controller.abort(reason)
    lookup.resolve({ max_input_tokens: 123000 })
    const error = await pending

    expect(error).toBe(reason)
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockRetrieve.mock.calls[0]).toEqual(['claude-sonnet-4-6'])

    const next = await claude.invoke([{ role: 'user', content: 'hi' }], { signal: new AbortController().signal })
    expect(next.usage.contextWindowSize).toBe(123000)
  })

  it('calls the SDK with one argument when no signal is given', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }])

    expect(mockCreate.mock.calls[0]).toHaveLength(1)
  })

  it('rejects with the provider error unchanged when the signal did not abort', async () => {
    const failure = new Error('overloaded')
    mockCreate.mockRejectedValue(failure)
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const error = await claude.invoke([{ role: 'user', content: 'hi' }], { signal: new AbortController().signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(failure)
    expect(rec.error().error).toBe(failure)
  })

  it('returns the result when the signal aborts after the response arrived', async () => {
    const controller = new AbortController()
    mockCreate.mockImplementation(async () => {
      controller.abort()
      return endTurn
    })
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }], { signal: controller.signal, telemetry: telemetryFor(rec.observer) })

    expect(result.text).toBe('ok')
    expect(rec.types()).toEqual(['llm.request', 'llm.response'])
  })

  it('an already aborted signal wins over an unsupported image type', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled')
    controller.abort(reason)
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const error = await claude.invoke(
      [{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] }],
      { signal: controller.signal },
    ).catch((e: unknown) => e)

    expect(error).toBe(reason)
  })

})

describe('Claude — usage and cache counts', () => {

  it('inputTokens is the total of uncached, cache-read and cache-write tokens', async () => {
    mockRetrieve.mockRejectedValue(new Error('no lookup'))
    mockCreate.mockResolvedValue({
      ...endTurn,
      usage: { input_tokens: 10, cache_read_input_tokens: 30, cache_creation_input_tokens: 20, output_tokens: 5 },
    })
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 60, outputTokens: 5, cacheReadTokens: 30, cacheWriteTokens: 20 })
    expect(rec.response().tokens).toEqual({ input: 60, output: 5, cacheRead: 30, cacheWrite: 20 })
  })

  it.each([
    ['null', { input_tokens: 10, output_tokens: 5, cache_read_input_tokens: null, cache_creation_input_tokens: null }],
    ['absent', { input_tokens: 10, output_tokens: 5 }],
  ])('reports both cache fields as 0 when the provider gives %s', async (_label, usage) => {
    mockRetrieve.mockRejectedValue(new Error('no lookup'))
    mockCreate.mockResolvedValue({ ...endTurn, usage })
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).toEqual({ inputTokens: 10, outputTokens: 5, cacheReadTokens: 0, cacheWriteTokens: 0 })
    expect(rec.response().tokens).toEqual({ input: 10, output: 5, cacheRead: 0, cacheWrite: 0 })
  })

  it('splits cache writes by TTL from cache_creation, on usage and on the event', async () => {
    mockRetrieve.mockRejectedValue(new Error('no lookup'))
    mockCreate.mockResolvedValue({
      ...endTurn,
      usage: {
        input_tokens: 10, output_tokens: 5, cache_read_input_tokens: 0, cache_creation_input_tokens: 248,
        cache_creation: { ephemeral_5m_input_tokens: 148, ephemeral_1h_input_tokens: 100 },
      },
    })
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage.cacheWriteTokens).toBe(248)
    expect(result.usage.cacheWriteTokensByTtl).toEqual({ '5m': 148, '1h': 100 })
    expect(rec.response().tokens).toEqual({ input: 258, output: 5, cacheRead: 0, cacheWrite: 248, cacheWriteByTtl: { '5m': 148, '1h': 100 } })
  })

  it('leaves the TTL split out when cache_creation is null', async () => {
    mockCreate.mockResolvedValue({
      ...endTurn,
      usage: { input_tokens: 10, output_tokens: 5, cache_creation_input_tokens: 0, cache_creation: null },
    })
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect(result.usage).not.toHaveProperty('cacheWriteTokensByTtl')
    expect(rec.response().tokens).not.toHaveProperty('cacheWriteByTtl')
  })

  it('keeps both TTL keys when both counts are 0', async () => {
    mockCreate.mockResolvedValue({
      ...endTurn,
      usage: {
        input_tokens: 10, output_tokens: 5, cache_creation_input_tokens: 0,
        cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 0 },
      },
    })
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const result = await claude.invoke([{ role: 'user', content: 'hi' }])

    expect(result.usage.cacheWriteTokensByTtl).toEqual({ '5m': 0, '1h': 0 })
  })

})

describe('Claude — cache points and autoCache', () => {

  const ephemeral = { type: 'ephemeral' }
  const marked = (text: string): TextBlock => ({ type: 'text', text, cachePoint: true })
  const countMarks = (value: unknown): number => JSON.stringify(value).split('"cache_control"').length - 1

  it('marks the text block that carries cachePoint', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: [marked('a'), { type: 'text', text: 'b' }] }])

    expect(params().messages).toEqual([{
      role: 'user',
      content: [{ type: 'text', text: 'a', cache_control: ephemeral }, { type: 'text', text: 'b' }],
    }])
  })

  it('marks an image block that carries cachePoint', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/png', cachePoint: true }] }])

    expect(params().messages).toEqual([{
      role: 'user',
      content: [{ type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' }, cache_control: ephemeral }],
    }])
  })

  it('throws before any event when more than 4 cache points are marked', async () => {
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const error = await claude.invoke(
      [{ role: 'user', content: [marked('1'), marked('2'), marked('3')] }],
      { system: [marked('s1'), marked('s2')], telemetry: telemetryFor(rec.observer) },
    ).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(Error)
    expect((error as Error).message).toBe('Too many cache points for Anthropic: 5. At most 4 are allowed per request (system and messages together).')
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockRetrieve).not.toHaveBeenCalled()
  })

  it('sends exactly 4 cache points', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: [marked('1'), marked('2'), marked('3')] }], { system: [marked('s1')] })

    expect(countMarks(params())).toBe(4)
  })

  it('keeps the cache mark when a tool result merges into the marked user turn', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([
      { role: 'user', content: [marked('doc')] },
      { role: 'tool', toolCallId: 'tc-1', content: 'result' },
    ])

    expect(params().messages).toEqual([{
      role: 'user',
      content: [
        { type: 'tool_result', tool_use_id: 'tc-1', content: 'result' },
        { type: 'text', text: 'doc', cache_control: ephemeral },
      ],
    }])
  })

  it("does not change the caller's blocks", async () => {
    const userBlocks: TextBlock[] = [marked('doc'), { type: 'text', text: 'q' }]
    const systemBlocks: TextBlock[] = [marked('rules')]
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: userBlocks }, { role: 'tool', toolCallId: 'tc-1', content: 'r' }], { system: systemBlocks })

    expect(userBlocks).toEqual([{ type: 'text', text: 'doc', cachePoint: true }, { type: 'text', text: 'q' }])
    expect(systemBlocks).toEqual([{ type: 'text', text: 'rules', cachePoint: true }])
  })

  it('autoCache sets top-level cache_control; without it the key is absent', async () => {
    await new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true }).invoke([{ role: 'user', content: 'hi' }])
    await new Claude('claude-sonnet-4-6', { apiKey: 'k' }).invoke([{ role: 'user', content: 'hi' }])

    expect(mockCreate.mock.calls[0]![0].cache_control).toEqual(ephemeral)
    expect(mockCreate.mock.calls[1]![0]).not.toHaveProperty('cache_control')
  })

  it('autoCache counts as one of the 4 cache slots: 3 explicit points are sent', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true })

    await claude.invoke([{ role: 'user', content: [marked('1'), marked('2')] }], { system: [marked('s1')] })

    expect(mockCreate).toHaveBeenCalledOnce()
    expect(countMarks(params().messages) + countMarks(params().system)).toBe(3)
    expect(params().cache_control).toEqual(ephemeral)
  })

  it('throws before any event when autoCache is on and 4 cache points are marked', async () => {
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true })

    const error = await claude.invoke(
      [{ role: 'user', content: [marked('1'), marked('2'), marked('3')] }],
      { system: [marked('s1')], telemetry: telemetryFor(rec.observer) },
    ).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(Error)
    expect((error as Error).message).toBe('Too many cache points for Anthropic: 4 and autoCache. At most 4 are allowed per request, and autoCache uses one of them.')
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockRetrieve).not.toHaveBeenCalled()
  })

})

describe('Claude — cache TTL', () => {

  const ephemeral = { type: 'ephemeral' }
  const oneHour = { type: 'ephemeral', ttl: '1h' }
  const marked = (text: string): TextBlock => ({ type: 'text', text, cachePoint: true })
  const plainBlock = (text: string): TextBlock => ({ type: 'text', text })
  const mixed = { autoCache: true, cacheTtl: { points: '1h', auto: '5m' } } as const
  const lastBlockError = "Cache point on the last block conflicts with autoCache for Anthropic: the cache point's TTL is '1h' and autoCache's is '5m', and Anthropic rejects a different TTL on the block autoCache marks. Move the cache point off the last block, or give cacheTtl.points and cacheTtl.auto the same value."
  const autoTtlError = "Invalid cacheTtl for Anthropic: auto is '1h' but points is '5m'. A longer TTL must come before a shorter one, and the autoCache marker is always last. Set points to '1h', or auto to '5m'."
  const sentMessages = () => params().messages as Array<{ content: string | Array<Record<string, unknown>> }>
  const sentBlocks = (i: number) => sentMessages()[i]!.content as Array<Record<string, unknown>>
  const sentSystem = () => params().system as Array<Record<string, unknown>>

  it("'5m' sends markers without a ttl key", async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true, cacheTtl: { points: '5m', auto: '5m' } })

    await claude.invoke([{ role: 'user', content: [marked('a'), plainBlock('b')] }], { system: [marked('s')] })

    expect(sentSystem()[0]!.cache_control).toStrictEqual(ephemeral)
    expect(sentBlocks(0)[0]!.cache_control).toStrictEqual(ephemeral)
    expect(params().cache_control).toStrictEqual(ephemeral)
  })

  it("points '1h' reaches system, text and image markers", async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', cacheTtl: { points: '1h' } })

    await claude.invoke([{ role: 'user', content: [
      marked('a'),
      { type: 'image', data: 'AAAA', mediaType: 'image/png', cachePoint: true },
      plainBlock('b'),
    ] }], { system: [marked('s')] })

    expect(sentSystem()[0]!.cache_control).toEqual(oneHour)
    expect(sentBlocks(0)[0]!.cache_control).toEqual(oneHour)
    expect(sentBlocks(0)[1]!.cache_control).toEqual(oneHour)
    expect(params()).not.toHaveProperty('cache_control')
  })

  it("auto '1h' reaches the top-level marker", async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true, cacheTtl: { points: '1h', auto: '1h' } })

    await claude.invoke([{ role: 'user', content: 'hi' }])

    expect(params().cache_control).toEqual(oneHour)
  })

  it("auto '1h' without autoCache is ignored: no throw, no top-level marker", async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', cacheTtl: { auto: '1h' } })

    await claude.invoke([{ role: 'user', content: 'hi' }])

    expect(params()).not.toHaveProperty('cache_control')
  })

  it("throws in the constructor when autoCache's TTL is longer than the points' TTL", () => {
    expect(() => new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true, cacheTtl: { auto: '1h' } })).toThrow(new Error(autoTtlError))
  })

  it('treats a TTL outside the type as 5m in the checks and the payload', async () => {
    // as: a JavaScript caller can pass any string; the type does not stop it
    const fiveMin = { autoCache: true, cacheTtl: { points: '5min', auto: '1h' } } as unknown as ClaudeOptions
    expect(() => new Claude('claude-sonnet-4-6', { apiKey: 'k', ...fiveMin })).toThrow(new Error(autoTtlError))

    // as: same as above
    const unknownTtl = { autoCache: true, cacheTtl: { points: 'x', auto: '5m' } } as unknown as ClaudeOptions
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...unknownTtl })
    await claude.invoke([{ role: 'user', content: [plainBlock('a'), marked('b')] }])

    expect(sentBlocks(0)[1]!.cache_control).toStrictEqual(ephemeral)
    expect(params().cache_control).toStrictEqual(ephemeral)
  })

  it('throws before any event when a cache point on the last block has a different TTL from autoCache', async () => {
    const rec = recordingObserver()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    const error = await claude.invoke(
      [{ role: 'user', content: [plainBlock('a'), marked('b')] }],
      { telemetry: telemetryFor(rec.observer) },
    ).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(Error)
    expect((error as Error).message).toBe(lastBlockError)
    expect(rec.events).toEqual([])
    expect(mockCreate).not.toHaveBeenCalled()
    expect(mockRetrieve).not.toHaveBeenCalled()
  })

  it('throws when a tool result merged into the marked user turn leaves the marked block last', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    await expect(claude.invoke([
      { role: 'user', content: [marked('a')] },
      { role: 'tool', toolCallId: 'tc-1', content: 'result' },
    ])).rejects.toThrow(lastBlockError)
    expect(mockCreate).not.toHaveBeenCalled()
  })

  it.each<[string, Message[], TextBlock[] | undefined]>([
    ['the marked block is not last', [{ role: 'user', content: [marked('a'), plainBlock('b')] }], undefined],
    ['the request ends with a tool result in its own user turn', [
      { role: 'user', content: [marked('a')] },
      { role: 'assistant', toolCalls: [{ id: 'tc-1', name: 'search', input: {} }] },
      { role: 'tool', toolCallId: 'tc-1', content: 'result' },
    ], undefined],
    ['the last message is a string and an earlier one is marked', [
      { role: 'user', content: [plainBlock('a'), marked('b')] },
      { role: 'assistant', content: 'answer' },
      { role: 'user', content: 'next question' },
    ], undefined],
    ['the last message is a string and the system is marked', [{ role: 'user', content: 'hi' }], [plainBlock('s1'), marked('s2')]],
  ])('sends mixed TTLs when %s', async (_label, messages, system) => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    await claude.invoke(messages, system !== undefined ? { system } : {})

    const blocks = [...(system !== undefined ? sentSystem() : []), ...sentMessages().flatMap(m => typeof m.content === 'string' ? [] : m.content)]
    const marks = blocks.filter(b => 'cache_control' in b).map(b => b.cache_control)
    expect(marks).toEqual([oneHour])
    expect(params().cache_control).toStrictEqual(ephemeral)
  })

  it('throws when there are no messages and the last system block is marked', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    await expect(claude.invoke([], { system: [plainBlock('s1'), marked('s2')] })).rejects.toThrow(lastBlockError)
    expect(mockCreate).not.toHaveBeenCalled()
  })

  it('does not check when there are no messages and the system is a string', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    await claude.invoke([], { system: 'be brief' })

    expect(params().cache_control).toStrictEqual(ephemeral)
  })

  it('allows a cache point on the last block when both TTLs are the same', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', autoCache: true, cacheTtl: { points: '1h', auto: '1h' } })

    await claude.invoke([{ role: 'user', content: [plainBlock('a'), marked('b')] }])

    expect(sentBlocks(0)[1]!.cache_control).toEqual(oneHour)
    expect(params().cache_control).toEqual(oneHour)
  })

  it('reports too many cache points before a last-block TTL conflict', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', ...mixed })

    await expect(claude.invoke(
      [{ role: 'user', content: [marked('1'), marked('2'), marked('3')] }],
      { system: [marked('s1')] },
    )).rejects.toThrow('Too many cache points for Anthropic: 4 and autoCache. At most 4 are allowed per request, and autoCache uses one of them.')
  })

})

describe('Claude — system prompt', () => {

  it('sends a string system prompt as the system param', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { system: 'Be brief.' })

    expect(params().system).toBe('Be brief.')
    expect(params().messages).toEqual([{ role: 'user', content: 'hi' }])
  })

  it('sends system blocks as text blocks, marking the one with cachePoint', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { system: [{ type: 'text', text: 'rules', cachePoint: true }, { type: 'text', text: 'task' }] })

    expect(params().system).toEqual([
      { type: 'text', text: 'rules', cache_control: { type: 'ephemeral' } },
      { type: 'text', text: 'task' },
    ])
  })

  it('omits the system param when no system is given', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }])

    expect(params()).not.toHaveProperty('system')
  })

  it.each([
    ['an empty string', ''],
    ['an empty array', []],
  ])('passes %s system prompt through unchanged', async (_label, system) => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { system: system as string | TextBlock[] })

    expect(params()).toHaveProperty('system')
    expect(params().system).toEqual(system)
  })

  it('puts system on llm.request only with captureIO', async () => {
    const system: TextBlock[] = [{ type: 'text', text: 'rules' }]
    const on = recordingObserver()
    const off = recordingObserver()

    await new Claude('claude-sonnet-4-6', { apiKey: 'k', captureIO: true }).invoke([{ role: 'user', content: 'hi' }], { system, telemetry: telemetryFor(on.observer) })
    await new Claude('claude-sonnet-4-6', { apiKey: 'k' }).invoke([{ role: 'user', content: 'hi' }], { system, telemetry: telemetryFor(off.observer) })

    expect(on.request().system).toBe(system)
    expect('system' in off.request()).toBe(false)
  })

})

describe('MockClaude — call controls', () => {

  const response = (usage: LLMResponse['usage']): LLMResponse => ({ text: 'ok', toolCalls: [], stopReason: 'end', usage })
  const plain = response({ inputTokens: 7, outputTokens: 3 })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('llm.response tokens mirror the returned usage, cache fields included', async () => {
    const rec = recordingObserver()
    const mock = new MockClaude(response({ inputTokens: 60, outputTokens: 5, cacheReadTokens: 30, cacheWriteTokens: 20 }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 60, output: 5, cacheRead: 30, cacheWrite: 20 })
  })

  it('llm.response tokens mirror the reasoning count of the returned usage', async () => {
    const rec = recordingObserver()
    const mock = new MockClaude(response({ inputTokens: 60, outputTokens: 40, reasoningTokens: 32 }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 60, output: 40, reasoning: 32 })
  })

  it('llm.response tokens mirror the TTL split of the returned usage', async () => {
    const rec = recordingObserver()
    const mock = new MockClaude(response({ inputTokens: 60, outputTokens: 5, cacheWriteTokens: 3, cacheWriteTokensByTtl: { '5m': 1, '1h': 2 } }))

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toHaveProperty('cacheWriteByTtl', { '5m': 1, '1h': 2 })
  })

  it('llm.response tokens have no cache fields when the usage has none', async () => {
    const rec = recordingObserver()
    const mock = new MockClaude(plain)

    await mock.invoke([], { telemetry: telemetryFor(rec.observer) })

    expect(rec.response().tokens).toEqual({ input: 7, output: 3 })
    expect(rec.response().tokens).not.toHaveProperty('cacheWriteByTtl')
  })

  it('waits latencyMs before answering', async () => {
    vi.useFakeTimers()
    const mock = new MockClaude(plain, { latencyMs: 100 })
    let settled = false

    const pending = mock.invoke([]).then((r) => { settled = true; return r })
    await vi.advanceTimersByTimeAsync(99)
    expect(settled).toBe(false)
    await vi.advanceTimersByTimeAsync(1)

    expect(settled).toBe(true)
    expect(await pending).toBe(plain)
  })

  it('rejects with the reason and emits llm.error when the signal aborts during latencyMs', async () => {
    vi.useFakeTimers()
    const controller = new AbortController()
    const rec = recordingObserver()
    const mock = new MockClaude(plain, { latencyMs: 100 })

    const pending = mock.invoke([], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)
    await vi.advanceTimersByTimeAsync(50)
    controller.abort()
    const error = await pending

    expect(error).toBe(controller.signal.reason)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
    expect(rec.error().error).toBe(controller.signal.reason)
  })

  it('rejects with the reason and emits nothing when the signal is already aborted', async () => {
    const controller = new AbortController()
    const reason = new Error('cancelled')
    controller.abort(reason)
    const rec = recordingObserver()
    const mock = new MockClaude(plain)

    const error = await mock.invoke([], { signal: controller.signal, telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBe(reason)
    expect(rec.events).toEqual([])
  })

  it('rejects with the reason when the signal aborts after llm.request but before the wait starts', async () => {
    const controller = new AbortController()
    const rec = recordingObserver()
    const abortingWithin: TelemetryContext['within'] = async (_type, _payload, fn) => {
      controller.abort()
      return fn()
    }
    const mock = new MockClaude(plain, { latencyMs: 100 })

    const error = await mock.invoke([], { signal: controller.signal, telemetry: { observer: rec.observer, stepContext: stepCtx, within: abortingWithin } }).catch((e: unknown) => e)

    expect(error).toBe(controller.signal.reason)
    expect(rec.types()).toEqual(['llm.request', 'llm.error'])
  })

  it('removes its abort listener when the wait finishes', async () => {
    vi.useFakeTimers()
    const finished = new AbortController()
    const aborted = new AbortController()
    const mock = new MockClaude(plain, { latencyMs: 100 })

    const ok = mock.invoke([], { signal: finished.signal })
    await vi.advanceTimersByTimeAsync(100)
    await ok
    const cut = mock.invoke([], { signal: aborted.signal }).catch(() => undefined)
    await vi.advanceTimersByTimeAsync(10)
    aborted.abort()
    await cut

    expect(getEventListeners(finished.signal, 'abort')).toHaveLength(0)
    expect(getEventListeners(aborted.signal, 'abort')).toHaveLength(0)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('lastOptions holds tools, signal and system without telemetry', async () => {
    const tools = [{ name: 'search', description: 'web search', inputSchema: {} }]
    const signal = new AbortController().signal
    const system = 'Be brief.'
    const mock = new MockClaude(plain)
    expect(mock.lastOptions).toEqual({})

    await mock.invoke([], { tools, signal, system, telemetry: telemetryFor(recordingObserver().observer) })
    expect(mock.lastOptions).toEqual({ tools, signal, system })
    expect(mock.lastOptions.signal).toBe(signal)
    expect('telemetry' in mock.lastOptions).toBe(false)

    await mock.invoke([])
    expect(mock.lastOptions).toEqual({})
  })

  it('puts system on llm.request only with captureIO', async () => {
    const system: TextBlock[] = [{ type: 'text', text: 'rules' }]
    const on = recordingObserver()
    const off = recordingObserver()

    await new MockClaude(plain, { captureIO: true }).invoke([], { system, telemetry: telemetryFor(on.observer) })
    await new MockClaude(plain).invoke([], { system, telemetry: telemetryFor(off.observer) })

    expect(on.request().system).toBe(system)
    expect('system' in off.request()).toBe(false)
  })

  it('records lastMessages and lastOptions even when the call fails', async () => {
    const messages: Message[] = [{ role: 'user', content: 'hi' }]
    const signal = new AbortController().signal
    const mock = new MockClaude()

    const error = await mock.invoke(messages, { signal }).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(MockClaudeEmptyQueueError)
    expect(mock.lastMessages).toBe(messages)
    expect(mock.lastOptions.signal).toBe(signal)
  })

})
