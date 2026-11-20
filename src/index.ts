/**
 * `@noetaris/harness-anthropic` — Anthropic Claude LLM adapter.
 *
 * @packageDocumentation
 */
export { Claude } from './claude.js'
export type { ClaudeOptions, ClaudeThinking, ClaudeEffort } from './claude.js'
export { MockClaude, MockClaudeEmptyQueueError, type MockClaudeOptions } from './mock-claude.js'
