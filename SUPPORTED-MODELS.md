# Supported models

Which Claude models work with `@noetaris/harness-anthropic`, and what is missing.

- Last checked: 2026-11-19
- Version: `@noetaris/harness-anthropic` 0.9.0
- Model list: Anthropic's models overview page

The adapter uses the Messages API. Context windows come from the Models API at run time.

**Not verified live yet**: the API key used for the spike had expired. The rows below come from
Anthropic's docs and a read of `src/claude.ts`. Re-run the workspace spike script
(`scripts/model-spike.mjs` at the workspace root: `node scripts/model-spike.mjs anthropic <model> ...`)
once a key is available, then replace ❔ with a result.

## Legend

| Mark | Meaning |
|------|---------|
| ✅ | Supported: text and the tool loop work; no known gap |
| ⚠️ | Partial: works with a limit (see notes) |
| ❌ | Not supported by the current adapter |
| ❔ | Not verified live (static check only) |

## Models

| Model ID | Status | Notes |
|----------|--------|-------|
| `claude-fable-5-2`, `claude-fable-5-1`, `claude-fable-5` | ❔ | Thinking always on (adaptive). The `thinking` option gives 400 (A1). Thinking blocks are dropped (A2) |
| `claude-opus-5-5` | ❔ | Same as Fable |
| `claude-mythos-5-2`, `claude-mythos-5-1`, `claude-mythos-5` | ❔ | Same as Fable. Limited access |
| `claude-opus-5`, `claude-sonnet-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` | ❔ | Thinking on by default (adaptive). A1, A2 |
| `claude-opus-4-8`, `claude-opus-4-7` | ❔ | Thinking off by default. The `thinking` option gives 400 (A1) |
| `claude-opus-4-6`, `claude-sonnet-4-6` | ❔ | The `thinking` option works but is deprecated on these models |
| `claude-opus-4-5`, `claude-sonnet-4-5`, `claude-haiku-4-5` | ❔ | The `thinking` option works. Aliases of dated IDs (`-20251101`, `-20250929`, `-20251001`) |
| `claude-opus-4-1`, `claude-opus-4`, `claude-sonnet-4`, Claude 3.x | ❌ | Retired on the Claude API |

## Known gaps

| ID | Gap | Models hit | Tracked in |
|----|-----|------------|------------|
| A1 | `thinking` accepts only `{ type: 'enabled', budgetTokens }`. Missing `adaptive`, `disabled`, `between_tools`, `display`, and `effort` | Opus 4.7+, all Claude 5 | — (pending live check) |
| A2 | Thinking blocks in responses are dropped and not sent back in the tool loop. Docs say the API then silently turns thinking off for that request (lower quality, not an error) | Claude 5 (thinking on by default) | — (pending live check) |

## Sources

- https://platform.claude.com/docs/en/about-claude/models/overview
- https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
- https://platform.claude.com/docs/en/build-with-claude/thinking
