import type { LLMResponse, LLMUsageEvent } from '@noetaris/harness-types'

/** The `"llm.response"` token counts for a usage: the same numbers, optional fields only when present. */
export function eventTokens(usage: LLMResponse['usage']): LLMUsageEvent['tokens'] {
  return {
    input: usage.inputTokens,
    output: usage.outputTokens,
    ...(usage.reasoningTokens !== undefined ? { reasoning: usage.reasoningTokens } : {}),
    ...(usage.cacheReadTokens !== undefined ? { cacheRead: usage.cacheReadTokens } : {}),
    ...(usage.cacheWriteTokens !== undefined ? { cacheWrite: usage.cacheWriteTokens } : {}),
    ...(usage.cacheWriteTokensByTtl !== undefined ? { cacheWriteByTtl: usage.cacheWriteTokensByTtl } : {}),
  }
}
