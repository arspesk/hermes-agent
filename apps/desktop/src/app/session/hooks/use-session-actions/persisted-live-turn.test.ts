import { expect, it } from 'vitest'

import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { reconcilePersistedLiveTurn } from './persisted-live-turn'

// Switching tabs mid-turn and back re-reads the stored transcript and the live
// snapshot. Each of these drew part of the running turn twice (2026-11-20).

const live = (text: string): ChatMessage => ({
  id: 'assistant-stream-9',
  role: 'assistant',
  pending: true,
  parts: [{ type: 'text', text }]
})

const projection = (user: string, assistant: string): Pick<SessionResumeResult, 'inflight' | 'session_id'> => ({
  session_id: 'runtime',
  inflight: { user, assistant, streaming: true }
})

// The owner path stamps the send's id on the stored prompt (display_metadata.submission_id).
const stampedPrompt = (id: number, content: string, submissionId: string) =>
  ({ id, role: 'user', content, display_metadata: { submission_id: submissionId } }) as SessionMessage

const occurrences = (messages: ChatMessage[], text: string) =>
  messages.filter(message => chatMessageText(message).includes(text)).length

it('anchors a live turn whose stored prompt the @-reference prologue rewrote', () => {
  const typed = '@url:`https://example.test/board/` have you lost the board designs'

  const rows: SessionMessage[] = [
    {
      id: 1,
      role: 'user',
      content: `${typed}\n\n--- Context Warnings ---\n- @url:\`https://example.test/board/\`: Blocked: URL targets a private or internal network address`
    },
    {
      id: 2,
      role: 'assistant',
      content: 'Reading the notes.',
      tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: 3, role: 'tool', content: 'ok', tool_call_id: 'call-1', tool_name: 'terminal' }
  ]

  const result = reconcilePersistedLiveTurn(
    toChatMessages(rows),
    [],
    rows,
    projection(typed, 'Reading the notes.\n\nChecking the links.')
  )

  // Unanchored, the caller fell back to a path that projected the whole snapshot
  // again under the stored narration.
  expect(result).not.toBeNull()
  expect(occurrences(result!, 'Reading the notes.')).toBe(1)
  expect(occurrences(result!, 'Checking the links.')).toBe(1)
  expect(result!.filter(message => message.role === 'user')).toHaveLength(1)
})

it('does not count the live reply a long-chat graft carried past the page as stored', () => {
  const rows: SessionMessage[] = [{ id: 1, role: 'user', content: 'please check the logs' }]
  const prompt: ChatMessage = { id: 'user-s1', role: 'user', rowId: 1, parts: [{ type: 'text', text: 'please check the logs' }] }

  // The refresh grafts the newest page onto the cached view; the cached live
  // reply is newer than every stored row, so it rides along after the prompt.
  const grafted = [...toChatMessages(rows), live('Reading the notes')]

  const result = reconcilePersistedLiveTurn(
    grafted,
    [prompt, live('Reading the notes')],
    rows,
    projection('please check the logs', 'Reading the notes')
  )!

  expect(result.map(message => message.id).filter(id => id === 'assistant-stream-9')).toHaveLength(1)
  expect(occurrences(result, 'Reading the notes')).toBe(1)
  expect(new Set(result.map(message => message.id)).size).toBe(result.length)
})

it('pairs an optimistic prompt without a row id through the submission id its stored row records', () => {
  const rows = [stampedPrompt(1, 'please check the logs', 's1')]

  const optimistic: ChatMessage = { id: 'user-s1', role: 'user', parts: [{ type: 'text', text: 'please check the logs' }] }

  const result = reconcilePersistedLiveTurn(
    toChatMessages(rows),
    [optimistic, live('Reading the notes')],
    rows,
    projection('please check the logs', 'Reading the notes')
  )!

  // The cached stream row stays the live bubble (its id keeps taking deltas).
  expect(result.filter(message => message.role === 'assistant').map(message => message.id)).toEqual([
    'assistant-stream-9'
  ])
  expect(occurrences(result, 'Reading the notes')).toBe(1)
})

it('still keeps a different send with the same text apart', () => {
  const rows = [stampedPrompt(1, 'continue', 's2')]

  // A cached prompt from another send (another id, no row) is not this turn's.
  const other: ChatMessage = { id: 'user-s1', role: 'user', parts: [{ type: 'text', text: 'continue' }] }

  const result = reconcilePersistedLiveTurn(toChatMessages(rows), [other], rows, projection('continue', 'Working'))!

  expect(result.filter(message => message.role === 'assistant').map(message => message.id)).toEqual([
    'assistant-stream-runtime'
  ])
})
