import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { Message } from '@noetaris/harness-types'
import { Claude } from './claude.js'

// A TelemetryContext `within` with no observer scope: runs fn directly.
const passthroughWithin = <T>(_type: string, _payload: unknown, fn: () => Promise<T>): Promise<T> => fn()

// minimal end-turn response used across multiple test cases
const minimalEndTurnResponse = {
  content: [{ type: 'text', text: 'ok' }],
  stop_reason: 'end_turn',
  usage: { input_tokens: 1, output_tokens: 1 },
}

const mockCreate = vi.fn()

vi.mock('@anthropic-ai/sdk', () => {
  // Anthropic is a class; the mock must be a constructor
  function MockAnthropic() {
    return { messages: { create: mockCreate } }
  }
  return { default: MockAnthropic }
})

beforeEach(() => {
  vi.clearAllMocks()
  mockCreate.mockResolvedValue(minimalEndTurnResponse)
})

describe('Claude', () => {

  describe('Group 1: Basic Invocation and Tool Translation', () => {

    it('passes model string and user message to SDK and returns normalized text response', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [{ type: 'text', text: 'Hello back' }],
        stop_reason: 'end_turn',
        usage: { input_tokens: 10, output_tokens: 5 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'hello' }])

      // assert
      expect(mockCreate).toHaveBeenCalledWith(
        expect.objectContaining({
          model: 'claude-sonnet-4-6',
          messages: [{ role: 'user', content: 'hello' }],
        })
      )
      expect(result.text).toBe('Hello back')
      expect(result.toolCalls).toEqual([])
      expect(result.stopReason).toBe('end')
    })

    it('translates Tool.inputSchema to input_schema in SDK call', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const harnessTool = {
        name: 'get_weather',
        description: 'Fetch weather',
        inputSchema: { type: 'object', properties: { city: { type: 'string' } } },
      }

      // act
      await claude.invoke(
        [{ role: 'user', content: "What's the weather?" }],
        { tools: [harnessTool] }
      )

      // assert
      expect(mockCreate).toHaveBeenCalledWith(
        expect.objectContaining({
          tools: [
            {
              name: 'get_weather',
              description: 'Fetch weather',
              input_schema: { type: 'object', properties: { city: { type: 'string' } } },
            },
          ],
        })
      )
    })

    it('omits tools field entirely from SDK call when no options provided', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([{ role: 'user', content: 'hi' }])

      // assert
      expect(mockCreate).toHaveBeenCalledOnce()
      const callArg = mockCreate.mock.calls[0]?.[0]
      expect(callArg).not.toHaveProperty('tools')
    })

  })

  describe('Group 2: Response Normalization', () => {

    it('returns populated toolCalls, empty text, and stopReason "tool_use" when response is tool-use only', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [{ type: 'tool_use', id: 'tu_1', name: 'get_weather', input: { city: 'Paris' } }],
        stop_reason: 'tool_use',
        usage: { input_tokens: 20, output_tokens: 8 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'call a tool' }])

      // assert
      expect(result.text).toBe('')
      expect(result.toolCalls).toEqual([{ id: 'tu_1', name: 'get_weather', input: { city: 'Paris' } }])
      expect(result.stopReason).toBe('tool_use')
    })

    it('returns both text and toolCalls with stopReason "tool_use" for mixed response', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [
          { type: 'text', text: "I'll call the tool" },
          { type: 'tool_use', id: 'tu_2', name: 'lookup', input: {} },
        ],
        stop_reason: 'tool_use',
        usage: { input_tokens: 15, output_tokens: 12 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'do it' }])

      // assert
      expect(result.text).toBe("I'll call the tool")
      expect(result.toolCalls).toHaveLength(1)
      expect(result.toolCalls[0]).toEqual({ id: 'tu_2', name: 'lookup', input: {} })
      expect(result.stopReason).toBe('tool_use')
    })

    it('concatenates multiple text blocks without separator', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [
          { type: 'text', text: 'Part A' },
          { type: 'text', text: 'Part B' },
        ],
        stop_reason: 'end_turn',
        usage: { input_tokens: 10, output_tokens: 10 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'multi' }])

      // assert
      expect(result.text).toBe('Part APart B')
      expect(result.toolCalls).toEqual([])
    })

    it('maps stop_reason "max_tokens" to stopReason "max_tokens"', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [{ type: 'text', text: 'truncated' }],
        stop_reason: 'max_tokens',
        usage: { input_tokens: 100, output_tokens: 200 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'long prompt' }])

      // assert
      expect(result.stopReason).toBe('max_tokens')
    })

    it('maps unrecognized stop_reason to "end" as safe fallback', async () => {
      // arrange
      mockCreate.mockResolvedValue({
        content: [{ type: 'text', text: 'done' }],
        stop_reason: 'stop_sequence',
        usage: { input_tokens: 5, output_tokens: 3 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = await claude.invoke([{ role: 'user', content: 'stop seq' }])

      // assert
      expect(result.stopReason).toBe('end')
    })

    it.each([
      ['end_turn', 'end'],
      ['tool_use', 'tool_use'],
      ['max_tokens', 'max_tokens'],
      ['stop_sequence', 'end'],
      ['pause_turn', 'end'],
      ['refusal', 'refusal'],
      ['model_context_window_exceeded', 'max_tokens'],
      ['some_future_reason', 'end'],
    ])('maps stop_reason "%s" to stopReason "%s" and keeps the raw value', async (raw, expected) => {
      mockCreate.mockResolvedValue({
        content: [],
        stop_reason: raw,
        usage: { input_tokens: 5, output_tokens: 0 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      const result = await claude.invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe(expected)
      expect(result.providerStopReason).toBe(raw)
    })

    it('omits providerStopReason when the response has no stop_reason', async () => {
      mockCreate.mockResolvedValue({
        content: [{ type: 'text', text: 'ok' }],
        stop_reason: null,
        usage: { input_tokens: 5, output_tokens: 1 },
      })
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      const result = await claude.invoke([{ role: 'user', content: 'hi' }])

      expect(result.stopReason).toBe('end')
      expect(result).not.toHaveProperty('providerStopReason')
    })

    it('returns the text of thinking blocks as reasoning, apart from text', async () => {
      mockCreate.mockResolvedValue({
        content: [
          { type: 'thinking', thinking: 'The user wants a sum. ', signature: 'sig-1' },
          { type: 'redacted_thinking', data: 'opaque' },
          { type: 'thinking', thinking: 'Two plus two is four.', signature: 'sig-2' },
          { type: 'text', text: '4' },
        ],
        stop_reason: 'end_turn',
        usage: { input_tokens: 10, output_tokens: 60 },
      })

      const result = await new Claude('claude-sonnet-4-6', { apiKey: 'test-key' }).invoke([{ role: 'user', content: '2+2?' }])

      expect(result.reasoning).toBe('The user wants a sum. Two plus two is four.')
      expect(result.text).toBe('4')
    })

    it('sets no reasoning when thinking text is empty, as with display omitted', async () => {
      mockCreate.mockResolvedValue({
        content: [
          { type: 'thinking', thinking: '', signature: 'sig-1' },
          { type: 'text', text: '4' },
        ],
        stop_reason: 'end_turn',
        usage: { input_tokens: 10, output_tokens: 60 },
      })

      const result = await new Claude('claude-sonnet-4-6', { apiKey: 'test-key' }).invoke([{ role: 'user', content: '2+2?' }])

      expect(result).not.toHaveProperty('reasoning')
    })

    it('sets no reasoning and no reasoningTokens when the response has no thinking', async () => {
      const result = await new Claude('claude-sonnet-4-6', { apiKey: 'test-key' }).invoke([{ role: 'user', content: 'hi' }])

      expect(result).not.toHaveProperty('reasoning')
      expect(result.usage).not.toHaveProperty('reasoningTokens')
    })

  })

  // Group 3 (Observer Integration) moved to telemetry.test.ts — the old bindObserver/
  // setStepContext contract is gone; per-call telemetry emission, stepContext attribution,
  // token-count mapping, and the NOOP-observer case are covered there.

  describe('Group 4: Message Translation', () => {

    it('translates assistant message with toolCalls only to tool_use content blocks with no text block', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages = [
        { role: 'user' as const, content: 'call it' },
        { role: 'assistant' as const, toolCalls: [{ id: 'tc_1', name: 'lookup', input: { q: 'x' } }] },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[1]).toEqual({
        role: 'assistant',
        content: [{ type: 'tool_use', id: 'tc_1', name: 'lookup', input: { q: 'x' } }],
      })
      expect(sentMessages[1].content).not.toContainEqual(expect.objectContaining({ type: 'text' }))
    })

    it('translates assistant message with both content and toolCalls to text block followed by tool_use blocks', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages = [
        { role: 'user' as const, content: 'go' },
        { role: 'assistant' as const, content: 'I will call', toolCalls: [{ id: 'tc_2', name: 'run', input: {} }] },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[1]).toEqual({
        role: 'assistant',
        content: [
          { type: 'text', text: 'I will call' },
          { type: 'tool_use', id: 'tc_2', name: 'run', input: {} },
        ],
      })
    })

    it('groups consecutive tool messages after assistant into a single Anthropic user message', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages = [
        { role: 'user' as const, content: 'go' },
        {
          role: 'assistant' as const,
          toolCalls: [
            { id: 'tc_a', name: 'fnA', input: {} },
            { id: 'tc_b', name: 'fnB', input: {} },
          ],
        },
        { role: 'tool' as const, toolCallId: 'tc_a', content: 'result-A' },
        { role: 'tool' as const, toolCallId: 'tc_b', content: 'result-B' },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages).toHaveLength(3)
      expect(sentMessages[2]).toEqual({
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tc_a', content: 'result-A' },
          { type: 'tool_result', tool_use_id: 'tc_b', content: 'result-B' },
        ],
      })
    })

    it('merges user message immediately preceding tool messages into a single Anthropic user message', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages = [
        { role: 'user' as const, content: 'start' },
        { role: 'assistant' as const, toolCalls: [{ id: 'tc_c', name: 'fn', input: {} }] },
        { role: 'user' as const, content: 'here is context' },
        { role: 'tool' as const, toolCallId: 'tc_c', content: 'tool-result' },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[sentMessages.length - 1]).toEqual({
        role: 'user',
        // the API requires tool_result blocks before any text in a user turn
        content: [
          { type: 'tool_result', tool_use_id: 'tc_c', content: 'tool-result' },
          { type: 'text', text: 'here is context' },
        ],
      })
    })

    it('places tool_result before text and image blocks when merging into a user message with image content', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages: Message[] = [
        { role: 'user', content: 'start' },
        { role: 'assistant', toolCalls: [{ id: 'tc_e', name: 'fn', input: {} }] },
        { role: 'user', content: [{ type: 'text', text: 'look at this' }, { type: 'image', data: 'AAAA', mediaType: 'image/png' }] },
        { role: 'tool', toolCallId: 'tc_e', content: 'result-E' },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[sentMessages.length - 1]).toEqual({
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tc_e', content: 'result-E' },
          { type: 'text', text: 'look at this' },
          { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' } },
        ],
      })
    })

    it('keeps tool_result order and places all of them before text when several tool messages merge into one user message', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages: Message[] = [
        { role: 'user', content: 'start' },
        { role: 'assistant', toolCalls: [{ id: 'tc_a', name: 'fn', input: {} }, { id: 'tc_b', name: 'fn', input: {} }] },
        { role: 'user', content: 'ctx' },
        { role: 'tool', toolCallId: 'tc_a', content: 'result-A' },
        { role: 'tool', toolCallId: 'tc_b', content: 'result-B' },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[sentMessages.length - 1]).toEqual({
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'tc_a', content: 'result-A' },
          { type: 'tool_result', tool_use_id: 'tc_b', content: 'result-B' },
          { type: 'text', text: 'ctx' },
        ],
      })
    })

    it('wraps tool messages in a new user message when no user message precedes them', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages = [
        { role: 'user' as const, content: 'start' },
        { role: 'assistant' as const, toolCalls: [{ id: 'tc_d', name: 'fn', input: {} }] },
        { role: 'tool' as const, toolCallId: 'tc_d', content: 'result-D' },
      ]

      // act
      await claude.invoke(messages)

      // assert
      const sentMessages = mockCreate.mock.calls[0]?.[0].messages
      expect(sentMessages[sentMessages.length - 1]).toEqual({
        role: 'user',
        content: [{ type: 'tool_result', tool_use_id: 'tc_d', content: 'result-D' }],
      })
      expect(sentMessages[sentMessages.length - 1].content[0]).not.toHaveProperty('type', 'text')
    })

  })

  describe('Group 5: Error Propagation', () => {

    // "propagates API error and does not emit llm.response" → telemetry.test.ts.

    it('propagates network error and returns no LLMResponse', async () => {
      // arrange
      const networkError = new Error('ECONNRESET')
      mockCreate.mockRejectedValue(networkError)
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const act = () => claude.invoke([{ role: 'user', content: 'hi' }])

      // assert
      await expect(act()).rejects.toThrow('ECONNRESET')
    })

  })

  describe('Group 7: Generation Params', () => {

    describe('default behavior with no generation params', () => {

      it('sends max_tokens: 16384 and omits optional params when no generation options are given', async () => {
        // arrange
        mockCreate.mockResolvedValue({
          id: 'msg_test',
          type: 'message',
          role: 'assistant',
          content: [{ type: 'text', text: 'hello' }],
          model: 'claude-3-5-haiku-20241022',
          stop_reason: 'end_turn',
          usage: { input_tokens: 10, output_tokens: 5 },
        })
        const claude = new Claude('claude-3-5-haiku-20241022')

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        expect(mockCreate).toHaveBeenCalledOnce()
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ max_tokens: 16384 })
        expect(callArg).not.toHaveProperty('temperature')
        expect(callArg).not.toHaveProperty('top_p')
        expect(callArg).not.toHaveProperty('thinking')
      })

    })

    describe('forwarding individual and combined generation params', () => {

      it('sends max_tokens: 8192 when maxTokens: 8192 is set', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', { maxTokens: 8192 })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ max_tokens: 8192 })
      })

      it('sends temperature: 0.7 and preserves default max_tokens: 16384 when temperature is set', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', { temperature: 0.7 })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ temperature: 0.7, max_tokens: 16384 })
      })

      it('sends top_p: 0.9 when topP: 0.9 is set', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', { topP: 0.9 })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ top_p: 0.9 })
        expect(callArg).not.toHaveProperty('topP')
      })

      it('sends thinking with budget_tokens when thinking.budgetTokens is set', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', { thinking: { type: 'enabled', budgetTokens: 2000 } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ thinking: { type: 'enabled', budget_tokens: 2000 } })
        expect(callArg.thinking).not.toHaveProperty('budgetTokens')
      })

      it('sends adaptive thinking with display when thinking.type is adaptive', async () => {
        // arrange
        const claude = new Claude('claude-opus-5-5', { thinking: { type: 'adaptive', display: 'summarized' } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.thinking).toStrictEqual({ type: 'adaptive', display: 'summarized' })
      })

      it('sends adaptive thinking without display when display is omitted', async () => {
        // arrange
        const claude = new Claude('claude-opus-5-5', { thinking: { type: 'adaptive' } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.thinking).toStrictEqual({ type: 'adaptive' })
      })

      it('sends disabled thinking when thinking.type is disabled', async () => {
        // arrange
        const claude = new Claude('claude-haiku-5-5', { thinking: { type: 'disabled' } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.thinking).toStrictEqual({ type: 'disabled' })
      })

      it('sends between_tools thinking with no other field when thinking.type is between_tools', async () => {
        // arrange
        const claude = new Claude('claude-sonnet-5-5', { thinking: { type: 'between_tools' } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.thinking).toStrictEqual({ type: 'between_tools' })
      })

      it('sends enabled thinking with only type and budget_tokens', async () => {
        // arrange
        const claude = new Claude('claude-sonnet-4-5', { thinking: { type: 'enabled', budgetTokens: 1024 } })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.thinking).toStrictEqual({ type: 'enabled', budget_tokens: 1024 })
      })

      it('sends effort as output_config.effort when effort is set', async () => {
        // arrange
        const claude = new Claude('claude-opus-5-5', { effort: 'low' })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg.output_config).toStrictEqual({ effort: 'low' })
        expect(callArg).not.toHaveProperty('effort')
      })

      it('sends all four generation params with correct provider-form field names when all options are set', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {
          temperature: 0.5,
          maxTokens: 8192,
          topP: 0.8,
          thinking: { type: 'enabled', budgetTokens: 1500 },
        })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({
          temperature: 0.5,
          max_tokens: 8192,
          top_p: 0.8,
          thinking: { type: 'enabled', budget_tokens: 1500 },
        })
      })

    })

    describe('absent options use defaults or are omitted', () => {

      it('omits temperature from body when temperature is omitted', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {})

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).not.toHaveProperty('temperature')
        expect(callArg).toMatchObject({ max_tokens: 16384 })
      })

      it('sends max_tokens: 16384 when maxTokens is omitted', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {})

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ max_tokens: 16384 })
      })

      it('omits top_p from body when topP is omitted', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {})

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).not.toHaveProperty('top_p')
      })

      it('omits thinking from body when thinking is omitted', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {})

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).not.toHaveProperty('thinking')
      })

      it('omits output_config from body when effort is omitted', async () => {
        // arrange
        const claude = new Claude('claude-3-5-haiku-20241022', {})

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }])

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).not.toHaveProperty('output_config')
      })

    })

    describe('generation params coexist with tools', () => {

      it('includes both thinking and tools in request body when both are provided', async () => {
        // arrange
        const tool = {
          name: 'get_weather',
          description: 'Returns weather for a city',
          inputSchema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
        }
        const claude = new Claude('claude-3-5-haiku-20241022', { thinking: { type: 'enabled', budgetTokens: 1000 } })

        // act
        await claude.invoke([{ role: 'user', content: 'What is the weather?' }], { tools: [tool] })

        // assert
        const callArg = mockCreate.mock.calls[0]?.[0]
        expect(callArg).toMatchObject({ thinking: { type: 'enabled', budget_tokens: 1000 } })
        expect(callArg.tools).toHaveLength(1)
        expect(callArg.tools[0]).toMatchObject({ name: 'get_weather' })
      })

    })

    describe('observer event integrity', () => {

      it('emits llm.response event with correct token counts and metadata when generation params are set', async () => {
        // arrange
        mockCreate.mockResolvedValue({
          id: 'msg_obs',
          type: 'message',
          role: 'assistant',
          content: [{ type: 'text', text: 'result' }],
          model: 'claude-3-5-haiku-20241022',
          stop_reason: 'end_turn',
          usage: { input_tokens: 20, output_tokens: 15 },
        })
        const mockObserver = { onEvent: vi.fn() }
        const claude = new Claude('claude-3-5-haiku-20241022', { temperature: 0.9, maxTokens: 2048, topP: 0.7 })

        // act
        await claude.invoke([{ role: 'user', content: 'hi' }], {
          telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
        })

        // assert
        expect(mockObserver.onEvent).toHaveBeenCalledWith(
          expect.anything(),
          'llm.response',
          expect.objectContaining({
            tokens: { input: 20, output: 15, cacheRead: 0, cacheWrite: 0 },
            modelId: 'claude-3-5-haiku-20241022',
            stopReason: 'end',
            providerName: 'anthropic',
          })
        )
      })

    })

  })

  describe('Group 8: "llm.request" emission', () => {

    it('emits "llm.request" with modelId and providerName before client.messages.create', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const adapter = new Claude('claude-3-5-haiku-20241022')

      // act
      await adapter.invoke([{ role: 'user', content: 'hello' }], {
        tools: [{ name: 'search', description: 'search', inputSchema: {} }],
        telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })

      // assert
      const calls = mockObserver.onEvent.mock.calls
      expect(calls[0]?.[1]).toBe('llm.request')
      expect(calls[0]?.[2]).toMatchObject({ modelId: 'claude-3-5-haiku-20241022', providerName: 'anthropic' })
      expect(mockCreate).toHaveBeenCalledOnce()
      expect(mockObserver.onEvent.mock.invocationCallOrder[0] ?? 0).toBeLessThan(mockCreate.mock.invocationCallOrder[0] ?? 0)
    })

    it('"llm.request" payload excludes messages and tools; "llm.response" payload excludes output', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const adapter = new Claude('claude-3-5-haiku-20241022')

      // act
      await adapter.invoke([{ role: 'user', content: 'hi' }], {
        telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin },
      })

      // assert
      const requestPayload = mockObserver.onEvent.mock.calls[0]?.[2]
      expect(requestPayload).not.toHaveProperty('messages')
      expect(requestPayload).not.toHaveProperty('tools')
      const responsePayload = mockObserver.onEvent.mock.calls[1]?.[2]
      expect(responsePayload).not.toHaveProperty('output')
    })

    it('resolves normally and does not throw when no telemetry is passed', async () => {
      // arrange
      const adapter = new Claude('claude-3-5-haiku-20241022')

      // act
      const result = await adapter.invoke([{ role: 'user', content: 'hi' }])

      // assert
      expect(result).toBeDefined()
      expect(result.stopReason).toBe('end')
    })

    it('two consecutive invocations produce request/response/request/response sequence', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const adapter = new Claude('claude-3-5-haiku-20241022')
      const telemetry = { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin }

      // act
      await adapter.invoke([{ role: 'user', content: 'first' }], { telemetry })
      await adapter.invoke([{ role: 'user', content: 'second' }], { telemetry })

      // assert
      expect(mockObserver.onEvent).toHaveBeenCalledTimes(4)
      expect(mockObserver.onEvent.mock.calls.map(c => c[1])).toEqual(['llm.request', 'llm.response', 'llm.request', 'llm.response'])
    })

    // "before llm.response", "before SDK throw", and "carry StepContext" → telemetry.test.ts.

  })

  describe('Group 6: Edge Cases and Repeated Calls', () => {

    it('forwards empty messages array to SDK without modification', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([]).catch(() => {})

      // assert
      expect(mockCreate).toHaveBeenCalledWith(expect.objectContaining({ messages: [] }))
    })

    // "uses second observer when bindObserver called twice" and "most recently set
    // StepContext" tested a per-instance rebinding mechanism that no longer exists — telemetry
    // is per call now, so there is nothing to rebind. Per-call attribution is in telemetry.test.ts.

  })

  describe('Group 9: Image Input', () => {

    const SUPPORTED = 'image/jpeg, image/png, image/gif, image/webp'
    const unsupportedMessage = (mediaType: string) =>
      `Unsupported image media type "${mediaType}" for Anthropic. Supported: ${SUPPORTED}.`

    it('maps [text, image] to a text block and a base64 image source block', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([
        { role: 'user', content: [{ type: 'text', text: 'Check my work' }, { type: 'image', data: 'iVBORw0KGgo=', mediaType: 'image/png' }] },
      ])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages).toEqual([
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Check my work' },
            { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'iVBORw0KGgo=' } },
          ],
        },
      ])
    })

    it('keeps block order and maps every image when the array has several images', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([
        {
          role: 'user',
          content: [
            { type: 'image', data: 'IMG1', mediaType: 'image/jpeg' },
            { type: 'text', text: 'compare' },
            { type: 'image', data: 'IMG2', mediaType: 'image/webp' },
          ],
        },
      ])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image', source: { type: 'base64', media_type: 'image/jpeg', data: 'IMG1' } },
        { type: 'text', text: 'compare' },
        { type: 'image', source: { type: 'base64', media_type: 'image/webp', data: 'IMG2' } },
      ])
    })

    it.each(['image/jpeg', 'image/gif', 'image/webp'])('accepts %s and sends it as media_type', async (mediaType) => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType }] }])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image', source: { type: 'base64', media_type: mediaType, data: 'AAAA' } },
      ])
    })

    it.each(['image/bmp', 'image/PNG', ''])('rejects unsupported media type "%s" with a clear error and does not call the SDK', async (mediaType) => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = claude.invoke([{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType }] }])

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage(mediaType))
      expect(mockCreate).not.toHaveBeenCalled()
    })

    it('emits no observer event when an image media type is rejected', async () => {
      // arrange
      const mockObserver = { onEvent: vi.fn() }
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      const result = claude.invoke(
        [{ role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] }],
        { telemetry: { observer: mockObserver, stepContext: { agentId: 'a', sessionId: 's', runId: 'r', stepName: 'call' }, within: passthroughWithin } },
      )

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage('image/bmp'))
      expect(mockObserver.onEvent).not.toHaveBeenCalled()
    })

    it('rejects an unsupported image in an earlier message even when the last message is valid', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages: Message[] = [
        { role: 'user', content: [{ type: 'image', data: 'AAAA', mediaType: 'image/bmp' }] },
        { role: 'assistant', content: 'I see it' },
        { role: 'user', content: [{ type: 'text', text: 'and now?' }, { type: 'image', data: 'BBBB', mediaType: 'image/png' }] },
      ]

      // act
      const result = claude.invoke(messages)

      // assert
      await expect(result).rejects.toThrow(unsupportedMessage('image/bmp'))
      expect(mockCreate).not.toHaveBeenCalled()
    })

    it('does not mutate the caller\'s messages when a tool message merges into a user message with image content', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const messages: Message[] = [
        { role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'image', data: 'AAAA', mediaType: 'image/png' }] },
        { role: 'tool', toolCallId: 'tc_m', content: 'result-M' },
      ]
      const snapshot = structuredClone(messages)

      // act
      await claude.invoke(messages)

      // assert
      expect(messages).toEqual(snapshot)
    })

    it('sends data verbatim without validating or rewriting it', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })
      const prefixed = 'data:image/png;base64,AAA'

      // act
      await claude.invoke([{ role: 'user', content: [{ type: 'image', data: prefixed, mediaType: 'image/png' }] }])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages[0].content).toEqual([
        { type: 'image', source: { type: 'base64', media_type: 'image/png', data: prefixed } },
      ])
    })

    it('passes an empty block array and an empty text block through unchanged', async () => {
      // arrange
      const claude = new Claude('claude-sonnet-4-6', { apiKey: 'test-key' })

      // act
      await claude.invoke([
        { role: 'user', content: [] },
        { role: 'user', content: [{ type: 'text', text: '' }] },
      ])

      // assert
      expect(mockCreate.mock.calls[0]?.[0].messages).toEqual([
        { role: 'user', content: [] },
        { role: 'user', content: [{ type: 'text', text: '' }] },
      ])
    })

  })

})
