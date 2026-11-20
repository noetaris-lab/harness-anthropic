import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { Message, ToolCall } from '@noetaris/harness-types'
import { Claude } from './claude.js'

const mockCreate = vi.fn()

vi.mock('@anthropic-ai/sdk', () => {
  // Anthropic is a class; the mock must be a constructor
  function MockAnthropic() {
    return { messages: { create: mockCreate } }
  }
  return { default: MockAnthropic }
})

const endTurn = {
  content: [{ type: 'text', text: 'ok' }],
  stop_reason: 'end_turn',
  usage: { input_tokens: 1, output_tokens: 1 },
}

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(endTurn)
})

function reply(content: unknown[], stopReason = 'tool_use') {
  return { content, stop_reason: stopReason, usage: { input_tokens: 10, output_tokens: 20 } }
}

const thinkingA = { type: 'thinking', thinking: 'I need the weather.', signature: 'sig-a' }
const redacted = { type: 'redacted_thinking', data: 'EncryptedBlob==' }
const thinkingB = { type: 'thinking', thinking: 'Now the time.', signature: 'sig-b' }

async function respond(content: unknown[], stopReason?: string) {
  mockCreate.mockResolvedValueOnce(reply(content, stopReason))
  return new Claude('claude-opus-4-7', { apiKey: 'test-key' }).invoke([{ role: 'user', content: 'go' }])
}

async function sentAssistant(messages: Message[]) {
  await new Claude('claude-opus-4-7', { apiKey: 'test-key' }).invoke(messages)
  return mockCreate.mock.calls[0]?.[0].messages[1]
}

// true when the value holds only strings, finite numbers, booleans, null, arrays and plain objects
function isPlainJson(value: unknown): boolean {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return true
  if (typeof value === 'number') return Number.isFinite(value)
  if (Array.isArray(value)) return value.every(isPlainJson)
  if (typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    return Object.values(value).every((v) => v !== undefined && isPlainJson(v))
  }
  return false
}

describe('thinking blocks kept on tool calls', () => {

  describe('reading the response', () => {

    it('puts the thinking and redacted_thinking blocks before a tool_use on that tool call', async () => {
      const result = await respond([
        thinkingA,
        redacted,
        { type: 'text', text: 'Let me check.' },
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: { city: 'Hanoi' } },
      ])

      expect(result.toolCalls).toEqual([{
        id: 'tc_1',
        name: 'weather',
        input: { city: 'Hanoi' },
        providerState: { anthropic: { blocks: [thinkingA, redacted] } },
      }])
    })

    it('puts blocks that come between two tool_use blocks on the second call only', async () => {
      const result = await respond([
        thinkingA,
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
        thinkingB,
        { type: 'tool_use', id: 'tc_2', name: 'time', input: {} },
      ])

      expect(result.toolCalls[0]?.providerState).toEqual({ anthropic: { blocks: [thinkingA] } })
      expect(result.toolCalls[1]?.providerState).toEqual({ anthropic: { blocks: [thinkingB] } })
    })

    it('adds no providerState to a tool call with no blocks before it', async () => {
      const result = await respond([
        thinkingA,
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
        { type: 'tool_use', id: 'tc_2', name: 'time', input: {} },
      ])

      expect(result.toolCalls[1]).not.toHaveProperty('providerState')
    })

    it('does not keep blocks that come after the last tool_use', async () => {
      const result = await respond([
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
        thinkingA,
      ])

      expect(result.toolCalls[0]).not.toHaveProperty('providerState')
    })

    it('keeps nothing from a reply with no tool calls, but still returns the reasoning', async () => {
      const result = await respond([thinkingA, { type: 'text', text: 'Done.' }], 'end_turn')

      expect(result.toolCalls).toEqual([])
      expect(result.reasoning).toBe('I need the weather.')
    })

    it('copies only the fields the API needs back, as plain JSON', async () => {
      const result = await respond([
        { ...thinkingA, extra: undefined, citations: new Date(0) },
        { type: 'redacted_thinking', data: 'Blob', note: undefined },
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
      ])

      const state = result.toolCalls[0]?.providerState
      expect(state).toStrictEqual({
        anthropic: {
          blocks: [
            { type: 'thinking', thinking: 'I need the weather.', signature: 'sig-a' },
            { type: 'redacted_thinking', data: 'Blob' },
          ],
        },
      })
      expect(isPlainJson(state)).toBe(true)
    })
  })

  describe('building the request', () => {

    it('sends the first call\'s blocks before the text, and each later call\'s blocks right before it', async () => {
      const toolCalls: ToolCall[] = [
        { id: 'tc_1', name: 'weather', input: {}, providerState: { anthropic: { blocks: [thinkingA, redacted] } } },
        { id: 'tc_2', name: 'time', input: {}, providerState: { anthropic: { blocks: [thinkingB] } } },
      ]

      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        { role: 'assistant', content: 'Let me check.', toolCalls },
      ])

      expect(sent).toEqual({
        role: 'assistant',
        content: [
          thinkingA,
          redacted,
          { type: 'text', text: 'Let me check.' },
          { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
          thinkingB,
          { type: 'tool_use', id: 'tc_2', name: 'time', input: {} },
        ],
      })
    })

    it('sends the tool_use blocks without providerState', async () => {
      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        { role: 'assistant', toolCalls: [{ id: 'tc_1', name: 'weather', input: {}, providerState: { anthropic: { blocks: [thinkingA] } } }] },
      ])

      expect(sent.content[1]).toStrictEqual({ type: 'tool_use', id: 'tc_1', name: 'weather', input: {} })
    })

    it('skips stored blocks that are badly shaped', async () => {
      const bad = [
        { type: 'thinking', thinking: 'no signature' },
        { type: 'thinking', thinking: 3, signature: 'sig' },
        { type: 'redacted_thinking' },
        { type: 'text', text: 'not a thinking block' },
        'a string',
        null,
      ]
      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        { role: 'assistant', toolCalls: [{ id: 'tc_1', name: 'weather', input: {}, providerState: { anthropic: { blocks: [...bad, thinkingA] } } }] },
      ])

      expect(sent.content).toEqual([thinkingA, { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} }])
    })

    it('sends only the known fields of a stored block', async () => {
      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        { role: 'assistant', toolCalls: [{ id: 'tc_1', name: 'weather', input: {}, providerState: { anthropic: { blocks: [{ ...thinkingA, extra: 'x' }] } } }] },
      ])

      expect(sent.content[0]).toStrictEqual(thinkingA)
    })

    it.each([
      ['not an object', { anthropic: 'blob' }],
      ['blocks not an array', { anthropic: { blocks: 'blob' } }],
      ['null', { anthropic: null }],
    ])('ignores an anthropic value that is %s', async (_label, providerState) => {
      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        { role: 'assistant', toolCalls: [{ id: 'tc_1', name: 'weather', input: {}, providerState }] },
      ])

      expect(sent.content).toEqual([{ type: 'tool_use', id: 'tc_1', name: 'weather', input: {} }])
    })

    it('ignores other providers\' keys', async () => {
      const sent = await sentAssistant([
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: 'Checking.',
          toolCalls: [{ id: 'tc_1', name: 'weather', input: {}, providerState: { gemini: { thoughtSignature: 'c2ln' }, openai: { items: [{ type: 'reasoning' }] } } }],
        },
      ])

      expect(sent.content).toEqual([
        { type: 'text', text: 'Checking.' },
        { type: 'tool_use', id: 'tc_1', name: 'weather', input: {} },
      ])
    })
  })

  it('builds the same request after a JSON round trip of the conversation', async () => {
    const first = await respond([
      thinkingA,
      { type: 'text', text: 'Let me check.' },
      { type: 'tool_use', id: 'tc_1', name: 'weather', input: { city: 'Hanoi' } },
      thinkingB,
      { type: 'tool_use', id: 'tc_2', name: 'time', input: {} },
    ])
    const messages: Message[] = [
      { role: 'user', content: 'go' },
      { role: 'assistant', content: first.text, toolCalls: first.toolCalls },
      { role: 'tool', toolCallId: 'tc_1', content: 'sunny' },
      { role: 'tool', toolCallId: 'tc_2', content: 'noon' },
    ]

    mockCreate.mockClear()
    await new Claude('claude-opus-4-7', { apiKey: 'test-key' }).invoke(messages)
    await new Claude('claude-opus-4-7', { apiKey: 'test-key' }).invoke(JSON.parse(JSON.stringify(messages)) as Message[])

    const original = mockCreate.mock.calls[0]?.[0].messages
    const roundTripped = mockCreate.mock.calls[1]?.[0].messages
    expect(roundTripped).toEqual(original)
    expect(original[1].content).toEqual([
      thinkingA,
      { type: 'text', text: 'Let me check.' },
      { type: 'tool_use', id: 'tc_1', name: 'weather', input: { city: 'Hanoi' } },
      thinkingB,
      { type: 'tool_use', id: 'tc_2', name: 'time', input: {} },
    ])
  })
})
