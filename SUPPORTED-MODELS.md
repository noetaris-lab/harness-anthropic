# Supported models

Which Claude models work with `@noetaris/harness-anthropic`, and what is missing.

- Last checked: 2026-11-19
- Version: `@noetaris/harness-anthropic` 0.9.0
- Model list: `GET /v1/models` on the test account, plus Anthropic's models overview page

The adapter uses the Messages API. Context windows come from the Models API at run time.

## How a model is checked

Each model runs through the real adapter (`invoke`) on the live API, with the workspace spike
script (`scripts/model-spike.mjs` at the workspace root: `node scripts/model-spike.mjs anthropic <model> ...`):

1. **text**: a one-line prompt; also records `usage.contextWindowSize`.
2. **tool call**: a prompt with one tool; the model must return a tool call.
3. **tool result**: the tool result is sent back; the model must answer.
4. **options**: `thinking: { type: 'enabled', budgetTokens: 1024 }`, `temperature: 0`, and a `cachePoint`.

## Legend

| Mark | Meaning |
|------|---------|
| ✅ | Supported: text and the tool loop work; no known gap |
| ⚠️ | Partial: works with a limit (see notes) |
| ❌ | Not supported by the current adapter |

## Models

Applies to every model: thinking blocks are not sent back in the tool loop, so the model loses its
earlier reasoning (A2). Not an error.

| Model ID | Status | Notes |
|----------|--------|-------|
| `claude-fable-5-2`, `claude-fable-5-1`, `claude-fable-5` | ✅ | Text, tools, `cachePoint` work. Thinking is always on: `thinking: adaptive` and `effort` work; `enabled` and `disabled` give 400. Rejects `temperature` and `topP` |
| `claude-opus-5-5` | ✅ | Same as Fable |
| `claude-sonnet-5-5` | ✅ | Same as Fable. `thinking: between_tools` also works, at `effort` `high` or below |
| `claude-opus-5`, `claude-sonnet-5`, `claude-haiku-5-5` | ✅ | Same as Fable. `thinking: disabled` also works |
| `claude-opus-4-8`, `claude-opus-4-7` | ✅ | Text, tools, `cachePoint` work; thinking off by default. `thinking: adaptive`, `disabled` and `effort` work; `enabled` gives 400. Rejects `temperature` and `topP` |
| `claude-opus-4-6`, `claude-sonnet-4-6` | ✅ | `thinking: adaptive` and `effort` work. `enabled` works too, with a deprecation warning |
| `claude-opus-4-5`, `claude-sonnet-4-5`, `claude-haiku-4-5` | ✅ | Aliases of dated IDs (`-20251101`, `-20250929`, `-20251001`) |
| `claude-mythos-5-2`, `claude-mythos-5-1`, `claude-mythos-5` | — | Limited access; not on the test account. Expected to match Fable |
| `claude-opus-4-1`, `claude-opus-4`, `claude-sonnet-4`, Claude 3.x | ❌ | Retired: 404 |

## Known gaps

| ID | Gap | Models hit | Tracked in |
|----|-----|------------|------------|
| A2 | Thinking blocks are dropped and not sent back in the tool loop. No error, but the model loses its reasoning: on `claude-opus-4-7` the second call's input was 908 tokens instead of 1079 | all models with thinking on | harness-anthropic#4 |
| A5 | Unknown provider stop reasons (refusal, safety, content filter, malformed call) are reported as `'end'` | all | harness-types#13 |
| A6 | No reasoning token count or reasoning text on `LLMResponse` | all | harness-types#14 |

## Sources

- https://platform.claude.com/docs/en/about-claude/models/overview
- https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
- https://platform.claude.com/docs/en/build-with-claude/thinking
