import { randomUUID } from 'node:crypto'
import type { LLM, Message, ContentBlock, TextBlock, Tool, ToolCall, LLMResponse, LLMUsageEvent, LLMRequestEvent, LLMErrorEvent, InvokeOptions } from '@noetaris/harness-types'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'
import Anthropic from '@anthropic-ai/sdk'
import type { Tool as AnthropicSDKTool, OutputConfig, ThinkingConfigParam } from '@anthropic-ai/sdk/resources/messages/messages.js'
import { eventTokens } from './usage.js'

const PROVIDER_NAME = 'anthropic'

/** The key this adapter reads and writes in `ToolCall.providerState`. */
const PROVIDER_STATE_KEY = 'anthropic'

// Above about 21,333 the SDK refuses a non-streaming request, so this stays below that.
const DEFAULT_MAX_TOKENS = 16384

/** The `thinking` option of {@link ClaudeOptions}. */
export type ClaudeThinking =
  | { type: 'enabled'; budgetTokens: number }
  | { type: 'adaptive'; display?: 'summarized' | 'omitted' }
  | { type: 'disabled' }
  | { type: 'between_tools' }

/** The `effort` option of {@link ClaudeOptions}. */
export type ClaudeEffort = NonNullable<OutputConfig['effort']>

/** Options for {@link Claude}. */
export interface ClaudeOptions {
  /** Anthropic API key. Defaults to the `ANTHROPIC_API_KEY` environment variable. */
  apiKey?: string
  /**
   * How many times the Anthropic SDK retries a failed request (connection errors, 408, 409, 429
   * and 5xx), passed to the SDK client as `maxRetries`. `0` turns retries off, for a caller that
   * owns its own retry policy. When absent, the SDK default applies (2 retries).
   */
  maxRetries?: number
  /**
   * Sampling temperature in [0, 1]. Higher values produce more varied output.
   * When absent, the provider default applies.
   */
  temperature?: number
  /**
   * Maximum number of tokens to generate. Thinking tokens count toward it.
   * Defaults to `16384` when absent.
   */
  maxTokens?: number
  /**
   * Top-p nucleus sampling probability. When absent, the provider default applies.
   */
  topP?: number
  /**
   * How the model thinks. Sent as-is; each model accepts only some types, and a type it does not
   * accept gives a 400 error. When absent, the model default applies.
   * - `enabled`: extended thinking with a token budget (`budgetTokens`). Claude 4.5 and 4.6 only.
   * - `adaptive`: the model decides when and how much to think. Claude 4.6 and later.
   *   `display` is `'summarized'` (thinking text is returned as `LLMResponse.reasoning`) or
   *   `'omitted'` (empty thinking text, so no `reasoning`).
   * - `disabled`: thinking off, on models that allow it.
   * - `between_tools`: no up-front thinking; Claude Sonnet 5.5 only.
   */
  thinking?: ClaudeThinking
  /**
   * How much effort the model spends, sent as `output_config.effort`: `'low'`, `'medium'`,
   * `'high'`, `'xhigh'`, or `'max'`. Not every model accepts every level.
   * When absent, the provider default applies.
   */
  effort?: ClaudeEffort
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
   * the request up to its last cacheable block without any `cachePoint`. Its TTL comes from
   * `cacheTtl.auto`. It uses one of Anthropic's 4 cache slots, so with it on at most 3
   * `cachePoint`s are allowed; more throw before `"llm.request"`. Default: `false`.
   */
  autoCache?: boolean
  /**
   * How long Anthropic keeps a cache entry: `points` for the `cachePoint` markers, `auto` for the
   * `autoCache` marker. Each is `'5m'` (the default, sent with no `ttl` field) or `'1h'`. A 1-hour
   * write costs more than a 5-minute one. `auto` is ignored when `autoCache` is off.
   *
   * A longer TTL must come before a shorter one, and the `autoCache` marker is always last, so:
   * - `autoCache` with `points: '5m'` and `auto: '1h'` throws here, in the constructor;
   * - with `autoCache` on and different TTLs, a `cachePoint` on the request's last block (the block
   *   `autoCache` marks) throws in `invoke`, before `"llm.request"`.
   */
  cacheTtl?: { points?: '5m' | '1h'; auto?: '5m' | '1h' }
}

type CacheTtl = '5m' | '1h'

/** Anthropic allows at most this many cache breakpoints per request. */
const MAX_CACHE_POINTS = 4

const EPHEMERAL = { type: 'ephemeral' } as const

const EPHEMERAL_1H = { type: 'ephemeral', ttl: '1h' } as const

type Marker = typeof EPHEMERAL | typeof EPHEMERAL_1H

// '5m' is Anthropic's default, so it sends no ttl field
function marker(ttl: CacheTtl): Marker {
  return ttl === '1h' ? EPHEMERAL_1H : EPHEMERAL
}

const SUPPORTED_IMAGE_TYPES = ['image/jpeg', 'image/png', 'image/gif', 'image/webp'] as const

type SupportedImageType = typeof SUPPORTED_IMAGE_TYPES[number]

type CacheControl = { cache_control?: Marker }

type AnthropicTextBlock = { type: 'text'; text: string } & CacheControl

type AnthropicContentBlock =
  | AnthropicTextBlock
  | ({ type: 'image'; source: { type: 'base64'; media_type: SupportedImageType; data: string } } & CacheControl)
  | { type: 'tool_use'; id: string; name: string; input: unknown }
  | { type: 'tool_result'; tool_use_id: string; content: string }
  | ThinkingBlock

/** A thinking block as the API returned it, kept on a tool call to send back unchanged. */
type ThinkingBlock =
  | { type: 'thinking'; thinking: string; signature: string }
  | { type: 'redacted_thinking'; data: string }

type AnthropicMessage = {
  role: 'user' | 'assistant'
  content: string | AnthropicContentBlock[]
}

// Use SDK's Tool type for the translated tools array passed to client.messages.create
type AnthropicTool = AnthropicSDKTool

function translateThinking(thinking: ClaudeThinking): ThinkingConfigParam {
  switch (thinking.type) {
    case 'enabled':
      return { type: 'enabled', budget_tokens: thinking.budgetTokens }
    case 'adaptive':
      return thinking.display !== undefined ? { type: 'adaptive', display: thinking.display } : { type: 'adaptive' }
    case 'disabled':
      return { type: 'disabled' }
    case 'between_tools':
      // as: the API accepts between_tools, but the SDK's ThinkingConfigParam does not list it yet
      return { type: 'between_tools' } as unknown as ThinkingConfigParam
  }
}

function isSupportedImageType(mediaType: string): mediaType is SupportedImageType {
  // as: includes() on a readonly tuple of literals only accepts those literals; mediaType is any string
  return (SUPPORTED_IMAGE_TYPES as readonly string[]).includes(mediaType)
}

// cachePoint: true becomes Anthropic's cache_control marker; an unmarked block gets no key
function cacheControl(block: ContentBlock, mark: Marker): CacheControl {
  return block.cachePoint === true ? { cache_control: mark } : {}
}

function translateTextBlock(block: TextBlock, mark: Marker): AnthropicTextBlock {
  return { type: 'text', text: block.text, ...cacheControl(block, mark) }
}

// string in, string out; a block array always maps to a NEW array so later merges never touch the caller's content
function translateUserContent(content: string | ContentBlock[], mark: Marker): string | AnthropicContentBlock[] {
  if (typeof content === 'string') return content

  return content.map((block): AnthropicContentBlock => {
    if (block.type === 'text') return translateTextBlock(block, mark)

    if (!isSupportedImageType(block.mediaType)) {
      throw new Error(
        `Unsupported image media type "${block.mediaType}" for Anthropic. Supported: ${SUPPORTED_IMAGE_TYPES.join(', ')}.`
      )
    }
    return { type: 'image', source: { type: 'base64', media_type: block.mediaType, data: block.data }, ...cacheControl(block, mark) }
  })
}

function translateSystem(system: string | TextBlock[], mark: Marker): string | AnthropicTextBlock[] {
  return typeof system === 'string' ? system : system.map((block) => translateTextBlock(block, mark))
}

// Whether the block a top-level cache_control lands on (the last block of the request as sent)
// already has a marker. A string has no block; the system counts only when there are no messages.
function lastBlockMarked(messages: AnthropicMessage[], system: string | AnthropicTextBlock[] | undefined): boolean {
  const content = messages.length > 0 ? messages[messages.length - 1]!.content : system
  const last = Array.isArray(content) ? content[content.length - 1] : undefined
  return last !== undefined && 'cache_control' in last && last.cache_control !== undefined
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

// A fresh copy with only the fields the API needs back, or undefined when the shape is wrong.
// Stored state may be old or edited, so nothing is trusted.
function toThinkingBlock(value: unknown): ThinkingBlock | undefined {
  if (typeof value !== 'object' || value === null) return undefined
  // as: any non-null object can be read by key; every field is checked before use
  const b = value as Record<string, unknown>
  if (b['type'] === 'thinking' && typeof b['thinking'] === 'string' && typeof b['signature'] === 'string') {
    return { type: 'thinking', thinking: b['thinking'], signature: b['signature'] }
  }
  if (b['type'] === 'redacted_thinking' && typeof b['data'] === 'string') {
    return { type: 'redacted_thinking', data: b['data'] }
  }
  return undefined
}

// The thinking blocks stored on a tool call under the 'anthropic' key; other keys are ignored.
function storedThinking(tc: ToolCall): ThinkingBlock[] {
  const state: unknown = tc.providerState?.[PROVIDER_STATE_KEY]
  if (typeof state !== 'object' || state === null) return []
  // as: a non-null object may or may not have blocks; the value is checked right below
  const blocks = (state as { blocks?: unknown }).blocks
  if (!Array.isArray(blocks)) return []
  return blocks.map(toThinkingBlock).filter((b): b is ThinkingBlock => b !== undefined)
}

function translateMessages(messages: Message[], mark: Marker): AnthropicMessage[] {
  const result: AnthropicMessage[] = []

  for (const msg of messages) {
    if (msg.role === 'user') {
      result.push({ role: 'user', content: translateUserContent(msg.content, mark) })
    } else if (msg.role === 'assistant') {
      if (msg.toolCalls && msg.toolCalls.length > 0) {
        // Thinking must come first: blocks placed after the text are ignored by the API. So the
        // first call's blocks go before the text, and each later call's blocks right before it.
        const blocks: AnthropicContentBlock[] = []
        msg.toolCalls.forEach((tc, i) => {
          blocks.push(...storedThinking(tc))
          if (i === 0 && msg.content) {
            blocks.push({ type: 'text', text: msg.content })
          }
          blocks.push({ type: 'tool_use', id: tc.id, name: tc.name, input: tc.input })
        })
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

// pause_turn maps to 'end': it only follows server tools, which this adapter never sends.
// The raw value stays on providerStopReason.
function mapStopReason(stopReason: string | null): LLMResponse['stopReason'] {
  if (stopReason === 'tool_use') return 'tool_use'
  if (stopReason === 'max_tokens' || stopReason === 'model_context_window_exceeded') return 'max_tokens'
  if (stopReason === 'refusal') return 'refusal'
  return 'end'
}

function normalizeResponse(response: Anthropic.Message): Omit<LLMResponse, 'usage'> {
  let text = ''
  let reasoning = ''
  const toolCalls: ToolCall[] = []
  // thinking blocks since the last tool_use; they go on the next one
  let pending: ThinkingBlock[] = []

  for (const block of response.content) {
    if (block.type === 'text') {
      text += block.text
    } else if (block.type === 'thinking') {
      reasoning += block.thinking
      pending.push({ type: 'thinking', thinking: block.thinking, signature: block.signature })
    } else if (block.type === 'redacted_thinking') {
      pending.push({ type: 'redacted_thinking', data: block.data })
    } else if (block.type === 'tool_use') {
      toolCalls.push({
        id: block.id,
        name: block.name,
        input: block.input,
        ...(pending.length > 0 ? { providerState: { [PROVIDER_STATE_KEY]: { blocks: pending } } } : {}),
      })
      pending = []
    }
  }
  // Blocks after the last tool_use, or in a reply with no tool calls, are not kept.

  return {
    text,
    // Empty with display 'omitted'; redacted_thinking blocks carry no readable text.
    ...(reasoning !== '' ? { reasoning } : {}),
    toolCalls,
    stopReason: mapStopReason(response.stop_reason),
    ...(response.stop_reason != null ? { providerStopReason: response.stop_reason } : {}),
  }
}

/**
 * {@link LLM} adapter for the Anthropic Messages API.
 *
 * Implements {@link ObserverAware} — when invoked with a `telemetry` context the adapter
 * emits `'llm.request'`, then `'llm.response'` or, when the call throws, `'llm.error'`
 * (each carrying a per-call `callId`) to that context's observer, attributed to its step.
 *
 * In the tool loop, the `thinking` and `redacted_thinking` blocks that come before a tool call
 * are kept on that call as `providerState.anthropic`, as plain JSON. The next `invoke` sends
 * them back before that call, so the model keeps its reasoning.
 *
 * @example
 * ```ts
 * const llm = new Claude('claude-sonnet-4-6')
 * const response = await llm.invoke(messages)
 * ```
 */
export class Claude implements LLM, ObserverAware {
  private readonly client: Anthropic
  private readonly model: string
  private readonly options: ClaudeOptions | undefined
  private readonly pointsTtl: CacheTtl
  private readonly autoTtl: CacheTtl
  private contextWindowSize: number | undefined = undefined
  private contextWindowFetched = false

  /**
   * @param model - Anthropic model ID, e.g. `'claude-sonnet-4-6'`.
   * @param options - Optional configuration including API key and generation params.
   */
  constructor(model: string, options?: ClaudeOptions) {
    // Anything other than '1h' is sent as the default, so the checks below see it as '5m' too.
    this.pointsTtl = options?.cacheTtl?.points === '1h' ? '1h' : '5m'
    this.autoTtl = options?.cacheTtl?.auto === '1h' ? '1h' : '5m'
    if (options?.autoCache === true && this.pointsTtl === '5m' && this.autoTtl === '1h') {
      throw new Error(
        `Invalid cacheTtl for Anthropic: auto is '1h' but points is '5m'. A longer TTL must come before a shorter one, and the autoCache marker is always last. Set points to '1h', or auto to '5m'.`
      )
    }
    this.model = model
    this.options = options
    this.client = new Anthropic({
      apiKey: options?.apiKey,
      ...(options?.maxRetries !== undefined ? { maxRetries: options.maxRetries } : {}),
    })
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
    const pointsMarker = marker(this.pointsTtl)
    const translatedMessages = translateMessages(messages, pointsMarker)
    const translatedSystem = system !== undefined ? translateSystem(system, pointsMarker) : undefined
    // Anthropic rejects a block marker whose TTL differs from the autoCache marker on the same block.
    if (autoCache && this.pointsTtl !== this.autoTtl && lastBlockMarked(translatedMessages, translatedSystem)) {
      throw new Error(
        `Cache point on the last block conflicts with autoCache for Anthropic: the cache point's TTL is '${this.pointsTtl}' and autoCache's is '${this.autoTtl}', and Anthropic rejects a different TTL on the block autoCache marks. Move the cache point off the last block, or give cacheTtl.points and cacheTtl.auto the same value.`
      )
    }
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
        max_tokens: this.options?.maxTokens ?? DEFAULT_MAX_TOKENS,
        ...(this.options?.temperature !== undefined ? { temperature: this.options.temperature } : {}),
        ...(this.options?.topP !== undefined ? { top_p: this.options.topP } : {}),
        ...(this.options?.thinking !== undefined ? { thinking: translateThinking(this.options.thinking) } : {}),
        ...(this.options?.effort !== undefined ? { output_config: { effort: this.options.effort } } : {}),
        ...(translatedTools !== undefined ? { tools: translatedTools } : {}),
        ...(autoCache ? { cache_control: marker(this.autoTtl) } : {}),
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
      const cacheCreation = response.usage.cache_creation

      result = {
        ...normalized,
        usage: {
          inputTokens: response.usage.input_tokens + cacheReadTokens + cacheWriteTokens,
          // Thinking tokens are inside output_tokens; Anthropic reports no separate count.
          outputTokens: response.usage.output_tokens,
          cacheReadTokens,
          cacheWriteTokens,
          ...(cacheCreation != null
            ? { cacheWriteTokensByTtl: { '5m': cacheCreation.ephemeral_5m_input_tokens, '1h': cacheCreation.ephemeral_1h_input_tokens } }
            : {}),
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
