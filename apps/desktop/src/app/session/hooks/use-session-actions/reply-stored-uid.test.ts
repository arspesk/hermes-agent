import { describe, expect, it } from 'vitest'

import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { reconcileAuthoritativeMessages } from './resume-reconcile'
import { preserveLocalPendingTurnMessages, reconcileDurableHistory, reconcileResumeMessages } from './utils'

// Live repro (2026-11-21, MBP): a reply streamed, was saved (row 433335, uid u-reply), then the
// session compacted and every carried row got a new row id (433560) under the same uid. The
// live bubble, still bound to the old row id and holding words the store renders differently,
// painted next to its stored copy.
const SEGMENT = 'No live reload, so the app has to restart. You approved that. Deploying the widget to the MBP now:'

const prompt = (rowId: number): SessionMessage =>
  ({ id: rowId, row_id: rowId, role: 'user', content: 'it is still lagging', timestamp: 1000, message_uid: 'u-prompt' }) as never

const storedRows = (shift: number): SessionMessage[] =>
  [
    prompt(433299 + shift),
    {
      id: 433335 + shift,
      row_id: 433335 + shift,
      role: 'assistant',
      content: `${SEGMENT}\n\n`,
      timestamp: 1010,
      message_uid: 'u-reply',
      tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: 433336 + shift, row_id: 433336 + shift, role: 'tool', content: 'ok', tool_call_id: 'call_1', timestamp: 1011, message_uid: 'u-tool' }
  ] as never

const liveTurn = (): ChatMessage[] => {
  const [user] = toChatMessages(storedRows(0))

  return [
    user!,
    {
      id: 'assistant-stream-7',
      role: 'assistant',
      // The stream's words differ from the stored render (an interrupted turn's last flush).
      parts: [{ type: 'text', text: SEGMENT.replace('MBP now:', 'MBP now: (stopped)') }],
      pending: false,
      interim: true,
      rowId: 433335,
      storedMessageUids: ['u-reply'],
      timestamp: 1010
    } as ChatMessage
  ]
}

const copiesOfReply = (messages: ChatMessage[]) =>
  messages.filter(message => message.role === 'assistant' && chatMessageText(message).includes('No live reload')).length

describe('a streamed reply binds to its stored row by message_uid', () => {
  const compacted = () => toChatMessages(storedRows(225))

  it('history after a compaction paints the reply once', () => {
    expect(copiesOfReply(preserveLocalPendingTurnMessages(compacted(), liveTurn()))).toBe(1)
  })

  it('a resume after a compaction paints the reply once', () => {
    expect(copiesOfReply(reconcileResumeMessages(compacted(), liveTurn()))).toBe(1)
  })

  it('a durable refresh after a compaction paints the reply once', () => {
    expect(copiesOfReply(reconcileDurableHistory(compacted(), liveTurn()))).toBe(1)
  })

  it('the authoritative resume merge paints the reply once', () => {
    expect(copiesOfReply(reconcileAuthoritativeMessages(storedRows(225), liveTurn(), undefined as never))).toBe(1)
  })

  it('keeps a live bubble whose uid no stored row holds yet', () => {
    const fresh = liveTurn().map(message =>
      message.role === 'assistant' ? { ...message, rowId: undefined, storedMessageUids: ['u-not-saved'] } : message
    )

    expect(copiesOfReply(preserveLocalPendingTurnMessages(toChatMessages(storedRows(225)).slice(0, 1), fresh))).toBe(1)
  })
})
