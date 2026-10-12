import { randomUUID } from 'node:crypto'
import type { LLM, Message, LLMResponse, LLMUsageEvent, LLMRequestEvent, LLMErrorEvent, InvokeOptions } from '@noetaris/harness-types'
import type { ObserverAware, TelemetryContext } from '@noetaris/harness'
import { eventTokens } from './usage.js'

const PROVIDER_NAME = 'mock'

/** Thrown by {@link MockClaude} when `invoke` is called with no responses queued. */
export class MockClaudeEmptyQueueError extends Error {
  constructor() {
    super('MockClaude has no responses configured — call new MockClaude(response) or enqueue(response) before invoke')
    this.name = 'MockClaudeEmptyQueueError'
  }
}

/** Options for {@link MockClaude}. */
export interface MockClaudeOptions {
  /**
   * Put the `messages`, `tools` and `system` passed to `invoke` on `"llm.request"` and the returned
   * response (`output`) on `"llm.response"`, as the real adapter's `captureIO` does. Default: `false`.
   */
  captureIO?: boolean
  /**
   * Wait this many milliseconds before answering, inside the same scope as the real provider call.
   * The wait listens to the call's `signal`: an abort ends it at once. Default: no wait.
   */
  latencyMs?: number
}

// Resolves after ms; rejects with the signal's reason as soon as it aborts. Leaves no timer or listener behind.
function wait(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted === true) {
      reject(signal.reason)
      return
    }
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal?.reason)
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/**
 * In-memory test double for {@link Claude}.
 *
 * Pre-load one or more {@link LLMResponse} objects; each `invoke()` call
 * dequeues the next response.  The last response is **sticky** — once only
 * one remains it repeats indefinitely rather than throwing.
 *
 * `lastMessages` and `lastOptions` are set at the start of each `invoke()` call, even one that
 * then fails, allowing assertions on what a step passed to the adapter (e.g. that it forwarded
 * `ctx.signal`).
 *
 * `"llm.response"` reports the `usage` of the response it returns as its `tokens`. An abort of the
 * call's `signal` behaves as in the real adapter: `invoke()` rejects with `signal.reason`.
 *
 * @example
 * ```ts
 * const llm = new MockClaude({ text: 'hello', toolCalls: [], stopReason: 'end' })
 * ```
 */
export class MockClaude implements LLM, ObserverAware {
  /** The message list from the most recent `invoke()` call. */
  lastMessages: Message[] = []
  /** The options of the most recent `invoke()` call (`tools`, `signal`, `system`), without `telemetry`. */
  lastOptions: InvokeOptions = {}

  private queue: LLMResponse[] = []
  private readonly captureIO: boolean
  private readonly latencyMs: number

  /**
   * @param responses - One or more responses to queue up front. May also be
   *   added later via {@link enqueue}.
   * @param options - See {@link MockClaudeOptions}.
   */
  constructor(responses?: LLMResponse | LLMResponse[], options?: MockClaudeOptions) {
    this.captureIO = options?.captureIO === true
    this.latencyMs = options?.latencyMs ?? 0
    if (responses !== undefined) {
      this.enqueue(responses)
    }
  }

  /** Add one or more responses to the end of the queue. */
  enqueue(response: LLMResponse | LLMResponse[]): void {
    const items = Array.isArray(response) ? response : [response]
    this.queue.push(...items)
  }

  withTelemetry(tc: TelemetryContext): LLM {
    return { invoke: (messages, options) => this.invoke(messages, { ...options, telemetry: tc }) }
  }

  async invoke(messages: Message[], options?: InvokeOptions & { telemetry?: TelemetryContext }): Promise<LLMResponse> {
    const { telemetry: tc, ...callOptions } = options ?? {}
    this.lastMessages = messages
    this.lastOptions = callOptions
    const { tools, signal, system } = callOptions
    signal?.throwIfAborted()

    const callId = randomUUID()
    const requestEvent: LLMRequestEvent = {
      modelId: 'mock',
      providerName: PROVIDER_NAME,
      callId,
      ...(this.captureIO ? { messages } : {}),
      ...(this.captureIO && tools !== undefined ? { tools } : {}),
      ...(this.captureIO && system !== undefined ? { system } : {}),
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.request', requestEvent)

    let response: LLMResponse
    let event: LLMUsageEvent
    try {
      // Answer inside the same scope a real adapter gives its provider call.
      const respond = async (): Promise<LLMResponse> => {
        if (this.latencyMs > 0) {
          await wait(this.latencyMs, signal)
        }
        if (this.queue.length === 0) {
          throw new MockClaudeEmptyQueueError()
        }
        // sticky-last: dequeue only when more than one element remains
        return this.queue.length > 1
          ? (this.queue.shift() as LLMResponse) // as: shift() on non-empty array is always defined; length > 1 is checked above
          : (this.queue[0] as LLMResponse) // as: queue.length === 1 guaranteed by the empty check; index 0 is always defined
      }
      response = tc !== undefined ? await tc.within('llm.request', { callId }, respond) : await respond()

      event = {
        tokens:     eventTokens(response.usage),
        modelId:    'mock',
        stopReason: response.stopReason,
        providerName: PROVIDER_NAME,
        callId,
        ...(this.captureIO ? { output: response } : {}),
      }
    } catch (caught) {
      const error = signal?.aborted === true ? signal.reason : caught
      const errorEvent: LLMErrorEvent = { callId, modelId: requestEvent.modelId, providerName: PROVIDER_NAME, error }
      tc?.observer.onEvent?.(tc.stepContext, 'llm.error', errorEvent)
      throw error
    }
    tc?.observer.onEvent?.(tc.stepContext, 'llm.response', event)

    return response
  }
}
