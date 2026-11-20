import { describe, it, expect, vi, beforeEach } from 'vitest'

const clientOptions = vi.fn()

vi.mock('@anthropic-ai/sdk', () => {
  function MockAnthropic(opts: unknown) {
    clientOptions(opts)
    return { messages: { create: vi.fn() } }
  }
  return { default: MockAnthropic }
})

import { Claude } from './claude.js'

beforeEach(() => {
  clientOptions.mockClear()
})

describe('Claude — SDK client options', () => {

  it.each([0, 5])('passes maxRetries %i to the SDK client', (maxRetries) => {
    new Claude('claude-sonnet-4-6', { apiKey: 'k', maxRetries })

    expect(clientOptions).toHaveBeenCalledWith({ apiKey: 'k', maxRetries })
  })

  it('passes no maxRetries when the option is absent, so the SDK default applies', () => {
    new Claude('claude-sonnet-4-6', { apiKey: 'k' })

    expect(clientOptions).toHaveBeenCalledWith({ apiKey: 'k' })
    expect(clientOptions.mock.calls[0]![0]).not.toHaveProperty('maxRetries')
  })

})
