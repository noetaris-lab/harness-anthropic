import { randomUUID } from 'node:crypto'
import type { LLM, Message, ContentBlock, TextBlock, Tool, ToolCall, LLMResponse, LLMUsageEvent, LLMRequestEvent, LLMErrorEvent, InvokeOptions } from '@noetaris/harness-types'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'
import Anthropic from '@anthropic-ai/sdk'
import type { Tool as AnthropicSDKTool } from '@anthropic-ai/sdk/resources/messages/messages.js'
import { eventTokens } from './usage.js'

const PROVIDER_NAME = 'anthropic'

/** Options for {@link Claude}. */
export interface ClaudeOptions {
  /** Anthropic API key. Defaults to the `ANTHROPIC_API_KEY` environment variable. */
  apiKey?: string
  /**
   * Sampling temperature in [0, 1]. Higher values produce more varied output.
   * When absent, the provider default applies.
   */
  temperature?: number
  /**
   * Maximum number of tokens to generate.
   * Defaults to `4096` when absent.
   */
  maxTokens?: number
  /**
   * Top-p nucleus sampling probability. When absent, the provider default applies.
   */
  topP?: number
  /**
   * Extended thinking configuration for supported models.
   * When present, enables extended thinking mode with the specified token budget.
   */
  thinking?: {
    type: 'enabled'
    budgetTokens: number
  }
  /**
   * Put the prompt (the `messages` and `tools` passed to `invoke`, not the translated
   * provider payload) on the `"llm.request"` event and the normalised response (`output`)
   * on `"llm.response"`. They may contain sensitive data. An OTel observer also needs
   * `captureInputs` / `captureOutputs` to record them. The `system` option is put there too.
   * Default: `false`.
   */
  captureIO?: boolean
  /**
   * Send a top-level `cache_control: { type: 'ephemeral' }` on every request, so Anthropic caches
   * the request up to its last cacheable block without any `cachePoint`. It uses one of
   * Anthropic's 4 cache slots, so with it on at most 3 `cachePoint`s are allowed; more throw before
   * `"llm.request"`. Default: `false`.
   */
  autoCache?: boolean
}

/** Anthropic allows at most this many cache breakpoints per request. */
const MAX_CACHE_POINTS = 4

const EPHEMERAL = { type: 'ephemeral' } as const

const SUPPORTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'] as const

type SupportedImageType = typeof SUPPORTED_IMAGE_TYPES[number]

type CacheControl = { cache_control?: typeof EPHEMERAL }

type AnthropicTextBlock = { type: 'text'; text: string } & CacheControl

type AnthropicContentBlock =
  | AnthropicTextBlock
  | ({ type: 'image'; source: { type: 'base64'; media_type: SupportedImageType; data: string } } & CacheControl)
  | { type: 'tool_use'; id: string; name: string; input: unknown }
  | { type: 'tool_result'; tool_use_id: string; content: string }

type AnthropicMessage = {
  role: 'user' | 'assistant'
  content: string | AnthropicContentBlock[]
}

// Use SDK's Tool type for the translated tools array passed to client.messages.create
type AnthropicTool = AnthropicSDKTool

function isSupportedImageType(mediaType: string): mediaType is SupportedImageType {
  // as: includes() on a readonly tuple of literals only accepts those literals; mediaType is any string
  return (SUPPORTED_IMAGE_TYPES as readonly string[]).includes(mediaType)
}

// cachePoint: true becomes Anthropic's cache_control marker; an unmarked block gets no key
function cacheControl(block: ContentBlock): CacheControl {
  return block.cachePoint === true ? { cache_control: EPHEMERAL } : {}
}

function translateTextBlock(block: TextBlock): AnthropicTextBlock {
  return { type: 'text', text: block.text, ...cacheControl(block) }
}

// string in, string out; a block array always maps to a NEW array so later merges never touch the caller's content
function translateUserContent(content: string | ContentBlock[]): string | AnthropicContentBlock[] {
  if (typeof content === 'string') return content

  return content.map((block): AnthropicContentBlock => {
    if (block.type === 'text') return translateTextBlock(block)

    if (!isSupportedImageType(block.mediaType)) {
      throw new Error(
        `Unsupported image media type "${block.mediaType}" for Anthropic. Supported: ${SUPPORTED_IMAGE_TYPES.join(', ')}.`
      )
    }
    return { type: 'image', source: { type: 'base64', media_type: block.mediaType, data: block.data }, ...cacheControl(block) }
  })
}

function translateSystem(system: string | TextBlock[]): string | AnthropicTextBlock[] {
  return typeof system === 'string' ? system : system.map(translateTextBlock)
}

function countCachePoints(messages: Message[], system: string | TextBlock[] | undefined): number {
  const blocks: ContentBlock[] = Array.isArray(system) ? [...system] : []
  for (const msg of messages) {
    if (msg.role === 'user' && typeof msg.content !== 'string') blocks.push(...msg.content)
  }
  return blocks.filter((b) => b.cachePoint === true).length
}

// the API requires tool_result blocks before any other block in a user turn
function insertToolResult(blocks: AnthropicContentBlock[], toolResult: AnthropicContentBlock): void {
  const firstOther = blocks.findIndex((b) => b.type !== 'tool_result')
  if (firstOther === -1) {
    blocks.push(toolResult)
  } else {
    blocks.splice(firstOther, 0, toolResult)
  }
}

function translateMessages(messages: Message[]): AnthropicMessage[] {
  const result: AnthropicMessage[] = []

  for (const msg of messages) {
    if (msg.role === 'user') {
      result.push({ role: 'user', content: translateUserContent(msg.content) })
    } else if (msg.role === 'assistant') {
      if (msg.toolCalls && msg.toolCalls.length > 0) {
        const blocks: AnthropicContentBlock[] = []
        if (msg.content) {
          blocks.push({ type: 'text', text: msg.content })
        }
        for (const tc of msg.toolCalls) {
          blocks.push({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.input })
        }
        result.push({ role: 'assistant', content: blocks })
      } else {
        result.push({ role: 'assistant', content: msg.content ?? '' })
      }
    } else if (msg.role === 'tool') {
      const toolResultBlock: AnthropicContentBlock = {
        type: 'tool_result',
        tool_use_id: msg.toolCallId,
        content: msg.content,
      }

      const last = result[result.length - 1]
      if (last !== undefined && last.role === 'user') {
        // last message is a user message — merge into it
        if (typeof last.content === 'string') {
          // convert string content to an array with the text block after the tool_result
          last.content = [{ type: 'text', text: last.content }]
        }
        insertToolResult(last.content, toolResultBlock)
      } else {
        // no preceding user message — wrap in a new user turn
        result.push({ role: 'user', content: [toolResultBlock] })
      }
    }
  }

  return result
}

function translateTools(tools: Tool[]): AnthropicTool[] {
  return tools.map((t) => ({
    name: t.name,
    description: t.description,
    // as: harness Tool.inputSchema is Record<string,unknown>; SDK requires InputSchema with type:'object'
    // which is always present at runtime — cannot be statically verified from the generic type
    input_schema: t.inputSchema as AnthropicSDKTool['input_schema'],
  }))
}

function mapStopReason(stopReason: string): LLMResponse['stopReason'] {
  if (stopReason === 'end_turn') return 'end'
  if (stopReason === 'tool_use') return 'tool_use'
  if (stopReason === 'max_tokens') return 'max_tokens'
  return 'end'
}

function normalizeResponse(response: Anthropic.Message): Omit<LLMResponse, 'usage'> {
  let text = ''
  const toolCalls: ToolCall[] = []

  for (const block of response.content) {
    if (block.type === 'text') {
      text += block.text
    } else if (block.type === 'tool_use') {
      toolCalls.push({ id: block.id, name: block.name, input: block.input })
    }
  }

  return {
    text,
    toolCalls,
    stopReason: mapStopReason(response.stop_reason ?? ''),
  }
}

/**
 * {@link LLM} adapter for the Anthropic Messages API.
 *
 * Implements {@link ObserverAware} — when invoked with a `telemetry` context the adapter
 * emits `'llm.request'`, then `'llm.response'` or, when the call throws, `'llm.error'`
 * (each carrying a per-call `callId`) to that context's observer, attributed to its step.
 *
 * @example
 * ```ts
 * const llm = new Claude('claude-3-5-haiku-20241022')
 * const response = await llm.invoke(messages)
 * ```
 */
export class Claude implements LLM, ObserverAware {
  private readonly client: Anthropic
  private readonly model: string
  private readonly options: ClaudeOptions | undefined
  private contextWindowSize: number | undefined = undefined
  private contextWindowFetched = false

  /**
   * @param model - Anthropic model ID, e.g. `'claude-3-5-haiku-20241022'`.
   * @param options - Optional configuration including API key and generation params.
   */
  constructor(model: string, options?: ClaudeOptions) {
    this.model = model
    this.options = options
    this.client = new Anthropic({ apiKey: options?.apiKey })
  }

  private async fetchContextWindow(): Promise<void> {
    try {
      const response = await this.client.models.retrieve(this.model)
      this.contextWindowSize = response.max_input_tokens ?? undefined
    } catch {
      // silent: suppress to avoid leaking API key metadata from SDK error messages
    } finally {
      this.contextWindowFetched = true
    }
  }

  /**
   * Return a view of this adapter scoped to the given telemetry. The harness installs the
   * returned value as the `ctx` slot for a step, so `invoke` carries that step's telemetry
   * by value — no shared instance state, safe across concurrent fork branches.
   */
  withTelemetry(tc: TelemetryContext): LLM {
    return { invoke: (messages, options) => this.invoke(messages, { ...options, telemetry: tc }) }
  }

  async invoke(messages: Message[], options?: InvokeOptions & { telemetry?: TelemetryContext }): Promise<LLMResponse> {
    const signal = options?.signal
    // A call cancelled before it starts does no work at all.
    signal?.throwIfAborted()

    const system = options?.system
    const cachePoints = countCachePoints(messages, system)
    // Anthropic counts the top-level autoCache marker as one of its cache slots.
    const autoCache = this.options?.autoCache === true
    if (cachePoints + (autoCache ? 1 : 0) > MAX_CACHE_POINTS) {
      throw new Error(autoCache
        ? `Too many cache points for Anthropic: ${cachePoints} and autoCache. At most ${MAX_CACHE_POINTS} are allowed per request, and autoCache uses one of them.`
        : `Too many cache points for Anthropic: ${cachePoints}. At most ${MAX_CACHE_POINTS} are allowed per request (system and messages together).`
      )
    }
    const translatedMessages = translateMessages(messages)
    const translatedSystem = system !== undefined ? translateSystem(system) : undefined
    const tools = options?.tools
    const tc = options?.telemetry
    const callId = randomUUID()

    if (!this.contextWindowFetched) {
      // Not given the signal: the lookup swallows its errors and runs once, so an abort here
      // would leave the context window unknown for the life of this instance.
      await this.fetchContextWindow()
    }
    // Checked again so a signal that aborted during the lookup still ends before "llm.request".
    signal?.throwIfAborted()

    const translatedTools = tools !== undefined ? translateTools(tools) : undefined
    const captureIO = this.options?.captureIO === true
    const requestEvent: LLMRequestEvent = {
      modelId: this.model,
      providerName: PROVIDER_NAME,
      callId,
      ...(captureIO ? { messages } : {}),
      ...(captureIO && tools !== undefined ? { tools } : {}),
      ...(captureIO && system !== undefined ? { system } : {}),
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', requestEvent)

    let result: LLMResponse
    let event: LLMUsageEvent
    try {
      const params = {
        model: this.model,
        messages: translatedMessages,
        ...(translatedSystem !== undefined ? { system: translatedSystem } : {}),
        max_tokens: this.options?.maxTokens ?? 4096,
        ...(this.options?.temperature !== undefined ? { temperature: this.options.temperature } : {}),
        ...(this.options?.topP !== undefined ? { top_p: this.options.topP } : {}),
        ...(this.options?.thinking !== undefined ? { thinking: { type: this.options.thinking.type, budget_tokens: this.options.thinking.budgetTokens } } : {}),
        ...(translatedTools !== undefined ? { tools: translatedTools } : {}),
        ...(autoCache ? { cache_control: EPHEMERAL } : {}),
      }
      const request = () => signal !== undefined
        ? this.client.messages.create(params, { signal })
        : this.client.messages.create(params)
      // The provider call runs inside the chat span's scope, so HTTP instrumentation nests under it.
      const response = tc !== undefined ? await tc.within('llm.request', { callId }, request) : await request()

      const normalized = normalizeResponse(response)
      const contextWindowSize = this.contextWindowSize

      // Anthropic's input_tokens counts only the uncached part; the cache counts are null when unused.
      const cacheReadTokens = response.usage.cache_read_input_tokens ?? 0
      const cacheWriteTokens = response.usage.cache_creation_input_tokens ?? 0

      result = {
        ...normalized,
        usage: {
          inputTokens: response.usage.input_tokens + cacheReadTokens + cacheWriteTokens,
          outputTokens: response.usage.output_tokens,
          cacheReadTokens,
          cacheWriteTokens,
          ...(contextWindowSize !== undefined ? { contextWindowSize } : {}),
        },
      }

      event = {
        tokens:     eventTokens(result.usage),
        modelId:    this.model,
        stopReason: result.stopReason,
        providerName: PROVIDER_NAME,
        callId,
        ...(contextWindowSize !== undefined ? { contextWindowSize } : {}),
        ...(captureIO ? { output: result } : {}),
      }
    } catch (caught) {
      // The SDK reports an abort with its own error and drops the reason; report the reason instead.
      const error = signal?.aborted === true ? signal.reason : caught
      const errorEvent: LLMErrorEvent = { callId, modelId: requestEvent.modelId, providerName: PROVIDER_NAME, error }
      tc?.observer.onEvent?.(tc.stepContext, 'llm.error', errorEvent)
      throw error
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', event)

    return result
  }
}
