import { describe, it, expect, vi, beforeEach } from 'vitest'
import { Claude } from './claude.js'
import { MockClaude, MockClaudeEmptyQueueError } from './mock-claude.js'
import type { Observer, TelemetryContext } from '@noetaris/harness'

const endTurn = {
  content: [{ type: 'text', text: 'ok' }],
  stop_reason: 'end_turn',
  usage: { input_tokens: 3, output_tokens: 2 },
}

const mockCreate = vi.fn()
const mockRetrieve = vi.fn()
vi.mock('@anthropic-ai/sdk', () => {
  function MockAnthropic() { return { messages: { create: mockCreate }, models: { retrieve: mockRetrieve } } }
  return { default: MockAnthropic }
})

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(endTurn)
})

const stepCtx = { agentId: 'a1', sessionId: 's1', runId: 'r1', stepName: 'callModel' }
type Call = [unknown, string, Record<string, unknown>]

type Within = TelemetryContext['within']
const passthrough: Within = (_type, _payload, fn) => fn()

// A TelemetryContext for this step, as core builds it: observer, stepContext and a within scope.
function telemetryFor(observer: Observer, within: Within = passthrough): TelemetryContext {
  return { observer, stepContext: stepCtx, within }
}

// A within that logs its entry/exit into `log` and records each call and the value fn resolved.
function recordingWithin(log: string[]) {
  const calls: Array<{ type: string; payload: unknown; result?: unknown }> = []
  const within: Within = async (type, payload, fn) => {
    const call: { type: string; payload: unknown; result?: unknown } = { type, payload }
    calls.push(call)
    log.push('within>')
    try {
      const result = await fn()
      call.result = result
      return result
    } finally {
      log.push('<within')
    }
  }
  return { within, calls }
}

// An observer that logs event names into `log` and keeps each payload.
function recordingObserver(log: string[]) {
  const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const observer: Observer = {
    onEvent: (_ctx, type, payload) => { log.push(type); events.push({ type, payload: payload as Record<string, unknown> }) },
  }
  return { observer, events, request: () => events.find(e => e.type === 'llm.request')!.payload, response: () => events.find(e => e.type === 'llm.response')!.payload }
}

describe('Claude — per-call telemetry (RA)', () => {
  it('emits llm.request then llm.response on telemetry.stepContext, sharing one callId', async () => {
    const onEvent = vi.fn()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({ onEvent }) })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
    expect(calls[1]![0]).toEqual(stepCtx)
    const reqId = calls[0]![2].callId
    const resId = calls[1]![2].callId
    expect(typeof reqId).toBe('string')
    expect((reqId as string).length).toBeGreaterThan(0)
    expect(resId).toBe(reqId)
    expect(calls[1]![2]).toMatchObject({
      tokens: { input: 3, output: 2 },
      modelId: 'claude-sonnet-4-6',
      providerName: 'anthropic',
      stopReason: 'end',
    })
  })

  it('mints a distinct callId per invoke', async () => {
    const onEvent = vi.fn()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })
    const telemetry = telemetryFor({ onEvent })

    await claude.invoke([{ role: 'user', content: 'a' }], { telemetry })
    await claude.invoke([{ role: 'user', content: 'b' }], { telemetry })

    const resIds = (onEvent.mock.calls as Call[]).filter(c => c[1] === 'llm.response').map(c => c[2].callId)
    expect(resIds).toHaveLength(2)
    expect(resIds[0]).not.toBe(resIds[1])
  })

  it('withTelemetry(tc).invoke(m) emits the same as invoke(m, { telemetry: tc })', async () => {
    const onEvent = vi.fn()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const scoped = claude.withTelemetry(telemetryFor({ onEvent }))
    await scoped.invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[1]![0]).toEqual(stepCtx)
  })

  it('telemetry-less invoke returns a normal response without throwing', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })
    await expect(claude.invoke([{ role: 'user', content: 'hi' }])).resolves.toBeDefined()
  })

  it('provider error propagates and no llm.response is emitted', async () => {
    mockCreate.mockRejectedValue(new Error('AuthErr'))
    const onEvent = vi.fn()
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await expect(
      claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({ onEvent }) }),
    ).rejects.toThrow('AuthErr')

    expect((onEvent.mock.calls as Call[]).map(c => c[1])).not.toContain('llm.response')
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })
    await expect(
      claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({}) }),
    ).resolves.toBeDefined()
  })
})

describe('MockClaude — per-call telemetry (MK)', () => {
  it('emits llm.request then llm.response on telemetry.stepContext, sharing one callId', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })

    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({ onEvent }) })

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[0]![0]).toEqual(stepCtx)
    expect(calls[1]![0]).toEqual(stepCtx)
    expect(typeof calls[0]![2].callId).toBe('string')
    expect(calls[1]![2].callId).toBe(calls[0]![2].callId)
  })

  it('telemetry-less invoke returns the queued response without throwing', async () => {
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    await expect(mock.invoke([{ role: 'user', content: 'hi' }])).resolves.toMatchObject({ text: 'x' })
  })

  it('withTelemetry(tc).invoke(m) forwards telemetry', async () => {
    const onEvent = vi.fn()
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })

    await mock.withTelemetry(telemetryFor({ onEvent })).invoke([{ role: 'user', content: 'hi' }])

    const calls = onEvent.mock.calls as Call[]
    expect(calls.map(c => c[1])).toEqual(['llm.request', 'llm.response'])
    expect(calls[1]![0]).toEqual(stepCtx)
  })

  it('does not throw when telemetry.observer has no onEvent', async () => {
    const mock = new MockClaude({ text: 'x', toolCalls: [], stopReason: 'end', usage: { inputTokens: 0, outputTokens: 0 } })
    await expect(
      mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({}) }),
    ).resolves.toBeDefined()
  })
})

const tools = [{ name: 'search', description: 'search the web', inputSchema: { type: 'object' } }]
const mockResponse = { text: 'x', toolCalls: [], stopReason: 'end' as const, usage: { inputTokens: 0, outputTokens: 0 } }

describe('Claude — llm.request scope and captureIO', () => {
  it('runs the provider request inside within for the llm.request callId', async () => {
    const log: string[] = []
    mockCreate.mockImplementation(async () => { log.push('provider'); return endTurn })
    const { within, calls } = recordingWithin(log)
    const rec = recordingObserver(log)
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer, within) })

    expect(calls).toHaveLength(1)
    expect(calls[0]!.type).toBe('llm.request')
    expect(calls[0]!.payload).toEqual({ callId: rec.request().callId })
    expect(rec.response().callId).toBe(rec.request().callId)
    expect(log).toEqual(['llm.request', 'within>', 'provider', '<within', 'llm.response'])
  })

  it('keeps the one-time context-window fetch outside the scope', async () => {
    const log: string[] = []
    mockRetrieve.mockImplementation(async () => { log.push('retrieve'); return { max_input_tokens: 1000 } })
    mockCreate.mockImplementation(async () => { log.push('provider'); return endTurn })
    const { within } = recordingWithin(log)
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor({}, within) })

    expect(log).toEqual(['retrieve', 'within>', 'provider', '<within'])
  })

  it('emits llm.error and propagates a provider error through the scope unchanged', async () => {
    const failure = new Error('AuthErr')
    mockCreate.mockRejectedValue(failure)
    const { within, calls } = recordingWithin([])
    const rec = recordingObserver([])
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await expect(claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer, within) })).rejects.toBe(failure)

    expect(calls).toHaveLength(1)
    expect(rec.events.map(e => e.type)).toEqual(['llm.request', 'llm.error'])
    expect(rec.events[1]!.payload).toEqual({ callId: rec.request().callId, modelId: 'claude-sonnet-4-6', providerName: 'anthropic', error: failure })
  })

  it('omits content without captureIO', async () => {
    const rec = recordingObserver([])
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await claude.invoke([{ role: 'user', content: 'hi' }], { tools, telemetry: telemetryFor(rec.observer) })

    expect('messages' in rec.request()).toBe(false)
    expect('tools' in rec.request()).toBe(false)
    expect('output' in rec.response()).toBe(false)
  })

  it('puts the invoke messages and tools and the returned response on events with captureIO', async () => {
    const rec = recordingObserver([])
    const llm = new Claude('claude-sonnet-4-6', { apiKey: 'k', captureIO: true })
    const messages = [{ role: 'user' as const, content: 'hi' }]

    const result = await llm.invoke(messages, { tools, telemetry: telemetryFor(rec.observer) })

    expect(rec.request().messages).toBe(messages)
    expect(rec.request().tools).toBe(tools)
    expect(rec.response().output).toBe(result)
  })

  it('omits tools with captureIO when none are given', async () => {
    const rec = recordingObserver([])
    const claude = new Claude('claude-sonnet-4-6', { apiKey: 'k', captureIO: true })

    await claude.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect('messages' in rec.request()).toBe(true)
    expect('tools' in rec.request()).toBe(false)
  })
})

describe('MockClaude — llm.request scope and captureIO', () => {
  it('runs the dequeue inside within for the llm.request callId', async () => {
    const { within, calls } = recordingWithin([])
    const rec = recordingObserver([])
    const mock = new MockClaude(mockResponse)

    await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer, within) })

    expect(calls).toHaveLength(1)
    expect(calls[0]!.type).toBe('llm.request')
    expect(calls[0]!.payload).toEqual({ callId: rec.request().callId })
    expect(calls[0]!.result).toBe(mockResponse)
  })

  it('honours captureIO', async () => {
    const messages = [{ role: 'user' as const, content: 'hi' }]
    const on = recordingObserver([])
    const off = recordingObserver([])

    const result = await new MockClaude(mockResponse, { captureIO: true }).invoke(messages, { tools, telemetry: telemetryFor(on.observer) })
    await new MockClaude(mockResponse).invoke(messages, { tools, telemetry: telemetryFor(off.observer) })

    expect(on.request().messages).toBe(messages)
    expect(on.request().tools).toBe(tools)
    expect(on.response().output).toBe(result)
    expect('messages' in off.request()).toBe(false)
    expect('tools' in off.request()).toBe(false)
    expect('output' in off.response()).toBe(false)
  })

  it('omits tools with captureIO when none are given', async () => {
    const rec = recordingObserver([])

    await new MockClaude(mockResponse, { captureIO: true }).invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) })

    expect('messages' in rec.request()).toBe(true)
    expect('tools' in rec.request()).toBe(false)
  })
})

describe('Claude — llm.error', () => {
  it('emits llm.error when the response cannot be normalized (no usage)', async () => {
    mockCreate.mockResolvedValue({ content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn' })
    const rec = recordingObserver([])
    const llm = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    const error = await llm.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(Error)
    expect(rec.events.map(e => e.type)).toEqual(['llm.request', 'llm.error'])
    expect(rec.events[1]!.payload).toEqual({ callId: rec.request().callId, modelId: 'claude-sonnet-4-6', providerName: 'anthropic', error })
  })

  it('rejects with the provider error unchanged without telemetry', async () => {
    const failure = new Error('AuthErr')
    mockCreate.mockRejectedValue(failure)
    const llm = new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    await expect(llm.invoke([{ role: 'user', content: 'hi' }])).rejects.toBe(failure)
  })

  it('MockClaude emits llm.error when its queue is empty', async () => {
    const rec = recordingObserver([])
    const mock = new MockClaude()

    const error = await mock.invoke([{ role: 'user', content: 'hi' }], { telemetry: telemetryFor(rec.observer) }).catch((e: unknown) => e)

    expect(error).toBeInstanceOf(MockClaudeEmptyQueueError)
    expect(rec.events.map(e => e.type)).toEqual(['llm.request', 'llm.error'])
    expect(rec.events[1]!.payload).toEqual({ callId: rec.request().callId, modelId: 'mock', providerName: 'mock', error })
  })
})
