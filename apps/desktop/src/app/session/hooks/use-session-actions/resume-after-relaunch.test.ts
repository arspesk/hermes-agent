import { expect, it } from 'vitest'

import { chatMessageText } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { reconcileAuthoritativeMessages } from './resume-reconcile'

// Live repro (2026-11-21, MBP): the app was relaunched mid-turn, after row
// 433335 (a reply segment beside a tool call) was saved. The resume snapshot's
// in-flight text still carried that segment, and the reply painted twice.

const PROMPT = 'i still can see the quota limits, it it stil lagging'
const SEGMENT = 'No live reload, so the app has to restart. You approved that. Deploying the widget to the MBP now:'
const UID = 'u-reply-433335'
const call = (id: string) => [{ id, type: 'function', function: { name: 'terminal', arguments: '{}' } }]

// Shape of the real turn: a prompt, an empty tool round, then the reply segment beside its tool call.
const rows = [
  { id: 433299, row_id: 433299, role: 'user', content: PROMPT, timestamp: 1795299711, message_uid: 'u-prompt' },
  { id: 433301, row_id: 433301, role: 'assistant', content: '', tool_calls: call('call_a'), timestamp: 1795299726, message_uid: 'u-round-1' },
  { id: 433302, row_id: 433302, role: 'tool', content: 'ok', tool_call_id: 'call_a', timestamp: 1795299727, message_uid: 'u-tool-1' },
  { id: 433335, row_id: 433335, role: 'assistant', content: SEGMENT, tool_calls: call('call_b'), timestamp: 1795299784, message_uid: UID },
  { id: 433336, row_id: 433336, role: 'tool', content: 'ok', tool_call_id: 'call_b', timestamp: 1795299785, message_uid: 'u-tool-2' }
] as unknown as SessionMessage[]

const occurrences = (messages: ReturnType<typeof reconcileAuthoritativeMessages>) =>
  messages.filter(message => message.role === 'assistant' && chatMessageText(message).includes(SEGMENT.slice(0, 40))).length

// The server's in-flight snapshot joins every streamed segment of the turn with no separator.
const WHOLE_TURN = rows
  .filter(row => row.role === 'assistant' && typeof row.content === 'string')
  .map(row => String(row.content))
  .join('')

it('paints each saved segment once when the snapshot holds the whole turn so far', () => {
  const merged = reconcileAuthoritativeMessages(rows, [], {
    session_id: 'local-72575d2f',
    inflight: { user: PROMPT, assistant: WHOLE_TURN, streaming: true }
  } as never)

  expect(occurrences(merged)).toBe(1)
  expect(merged.filter(message => message.role === 'assistant' && message.id.startsWith('live-')).map(chatMessageText)).toEqual([])
})

it('paints a saved reply segment once when a relaunched app resumes the running turn', () => {
  const merged = reconcileAuthoritativeMessages(rows, [], {
    session_id: 'local-72575d2f',
    inflight: { user: PROMPT, assistant: SEGMENT, streaming: true }
  } as never)

  expect(occurrences(merged)).toBe(1)
})
