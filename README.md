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

Requires Node.js ≥ 22.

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
`thinking` (extended-thinking budget for supported models).

- **`invoke(messages, options?)`** — translates harness `Message[]` and `Tool[]` to Anthropic SDK format, calls `client.messages.create()`, and maps the response back to an `LLMResponse` (including a required `usage: { inputTokens, outputTokens, contextWindowSize? }` field).
- **`bindObserver(observer)`** — attaches an `Observer`. Each `invoke` emits an `"llm.request"` event (`{ modelId, providerName: 'anthropic' }`) before the call and an `"llm.response"` event (`{ tokens: { input, output }, modelId, stopReason, providerName, contextWindowSize? }`) after it.
- **`setStepContext(ctx)`** — sets the `StepContext` attached to emitted events; called by the harness before each step.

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

> **Known limitation (fork/join branches):** `setStepContext` stores the given `StepContext` in an instance field and `invoke()` reads it back when emitting `onEvent`. This is safe when one step runs at a time, but not when a single `Claude` instance is shared across concurrent fork branches (the normal setup — one instance provided once via `h.provide('llm', ...)`): concurrent branches can race on that stored field, and telemetry may be attributed to the wrong branch/step. Not fixed in this release — a correct fix means passing `StepContext` through the call instead of storing it, which is a larger, separate change. If you use `@noetaris/harness`'s fork/join feature with this adapter, treat per-step LLM telemetry as unreliable for concurrently-running branches.

### `MockClaude`

A deterministic test double for use in tests and demos without a real API key.

## Related Packages

- [`@noetaris/harness`](https://github.com/noetaris-lab/harness) — core execution engine
- [`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types) — shared LLM type contract
- [`@noetaris/harness-openai`](https://github.com/noetaris-lab/harness-openai) — OpenAI adapter
- [`@noetaris/harness-google`](https://github.com/noetaris-lab/harness-google) — Google Gemini adapter
- [`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel) — OpenTelemetry observer bridge

## License

MIT
