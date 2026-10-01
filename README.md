# @noetaris/harness-anthropic

Anthropic Claude adapter for [@noetaris/harness](../core).

## Overview

`@noetaris/harness-anthropic` provides a `Claude` class that implements the `LLM` and `ObserverAware` interfaces from `@noetaris/harness`. It handles translation between the harness message format and the Anthropic SDK format, and emits telemetry events (token usage, model ID) through an attached `Observer`.

## Installation

```sh
pnpm add @noetaris/harness-anthropic
```

Peer dependencies:

```sh
pnpm add @noetaris/harness @noetaris/harness-types
```

Requires Node.js ≥ 22 and `@noetaris/harness` 0.7.0 or later (the provider request runs inside `TelemetryContext.within`).

## Usage

```ts
import { Claude } from '@noetaris/harness-anthropic'

// The model ID is the required first argument; options are optional.
const llm = new Claude('claude-3-5-haiku-20241022', {
  apiKey: process.env.ANTHROPIC_API_KEY, // defaults to the ANTHROPIC_API_KEY env var
})

// Wire into a harness provider slot
h.provide('model', runtime())

const agent = createAgent(h, { prompts: { system: '...' } })
const run = agent.run(initialState, { model: llm })
```

## API

### `Claude`

```ts
new Claude(model: string, options?: ClaudeOptions)
```

Implements `LLM` and `ObserverAware`. `ClaudeOptions` accepts `apiKey` and the
generation parameters `temperature`, `maxTokens` (default `4096`), `topP`, and
`thinking` (extended-thinking budget for supported models), and `captureIO` (below).

- **`invoke(messages, options?)`** — translates harness `Message[]` and `Tool[]` to Anthropic SDK format, calls `client.messages.create()`, and maps the response back to an `LLMResponse` (including a required `usage: { inputTokens, outputTokens, contextWindowSize? }` field).
- **`withTelemetry(telemetry)`** — returns a per-call-scoped view of the adapter (an `LLM`). The harness calls it once per step, and once per branch, and installs the result as `ctx.llm`, so telemetry travels with each call — concurrent fork branches that share one instance are attributed to their own branch, with no shared field to race on. Callers outside `agent.run()` can instead pass `telemetry` on `invoke`'s options. Each `invoke` emits an `"llm.request"` event (`{ modelId, providerName: 'anthropic', callId }`) before the call and an `"llm.response"` event (`{ tokens: { input, output }, modelId, stopReason, providerName, contextWindowSize?, callId }`) after it. If the call throws after `"llm.request"`, an `"llm.error"` event (`{ modelId, providerName, callId, error }`, with the thrown value) is emitted instead of `"llm.response"`, and the error then propagates unchanged. Each `"llm.request"` is followed by exactly one of the two, with the same `callId`, so an observer can pair them.
- **Request scope** — inside `agent.run()`, the provider request (`client.messages.create()`) runs inside `tc.within('llm.request', { callId })`, the scope of the `"llm.request"` event. With the OTel observer and its GenAI extension ([`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai)) the `chat` span is the active span there, so auto-instrumented HTTP calls nest under it. The one-time context-window lookup runs before the request, outside that scope. A provider error emits `"llm.error"` instead of `"llm.response"` and propagates unchanged.
- **`captureIO`** (default `false`) — with `true`, `"llm.request"` also carries `messages` and `tools` (the harness `messages` and `tools` passed to `invoke`, not the translated provider payload; `tools` only when you passed some) and `"llm.response"` carries `output`, the `LLMResponse` returned to you. They may contain sensitive data. The GenAI extension records them only when its `captureInputs` / `captureOutputs` option is on as well — see [Content capture](https://github.com/noetaris-lab/harness-otel-genai#content-capture).

### Image input

Image input needs `@noetaris/harness-types` 0.5.0 or later.

A `user` message can carry images next to text. Pass blocks instead of a string:

```ts
import { readFileSync } from 'node:fs'
import { Claude } from '@noetaris/harness-anthropic'

const llm = new Claude('claude-3-5-haiku-20241022')

const response = await llm.invoke([
  {
    role: 'user',
    content: [
      { type: 'image', data: readFileSync('photo.png').toString('base64'), mediaType: 'image/png' },
      { type: 'text', text: 'What is in this picture?' },
    ],
  },
])
```

- **Accepted types:** `image/jpeg`, `image/png`, `image/gif`, `image/webp`. The match is exact and case-sensitive.
- **Anything else throws** before any request is sent, and no `llm.request` event is emitted:
  `Error: Unsupported image media type "image/bmp" for Anthropic. Supported: image/jpeg, image/png, image/gif, image/webp.`
- **`data`** is raw base64. The adapter passes it through unchanged, so do not add a `data:` prefix. Only base64 data is supported.
- **Order** is kept as you give it. Anthropic's vision guide says Claude works best when images come before text.
- **String content** is sent as before. An array becomes one Anthropic content block per block, in the same order.
- **Tool results:** when a `tool` message follows a user message, the adapter puts its `tool_result` block before the other blocks of that turn.
- The adapter does not check that the model can read images. The provider decides.
- Images kept in session state are stored again on every run. See [Large media in session state](https://github.com/noetaris-lab/harness/blob/main/LIMITATIONS.md).

### `MockClaude`

A deterministic test double for use in tests and demos without a real API key.

`new MockClaude(responses?, { captureIO })` — with `captureIO: true`, `"llm.request"` carries the `messages` and `tools` passed to `invoke` as given (the mock does no translation) and `"llm.response"` carries the returned response as `output`. Like the adapter, it answers inside `tc.within('llm.request', { callId })`. When its queue is empty it emits `"llm.error"` with the empty-queue error, then throws it.

## Related Packages

- [`@noetaris/harness`](https://github.com/noetaris-lab/harness) — core execution engine
- [`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types) — shared LLM type contract
- [`@noetaris/harness-openai`](https://github.com/noetaris-lab/harness-openai) — OpenAI adapter
- [`@noetaris/harness-google`](https://github.com/noetaris-lab/harness-google) — Google Gemini adapter
- [`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel) — OpenTelemetry observer bridge
- [`@noetaris/harness-otel-genai`](https://github.com/noetaris-lab/harness-otel-genai) — GenAI semantic-conventions extension (`chat` spans, token metrics)

## License

MIT
