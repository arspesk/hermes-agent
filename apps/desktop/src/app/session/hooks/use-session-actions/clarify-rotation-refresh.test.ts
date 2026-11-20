import { describe, expect, it } from 'vitest'

import { type ChatMessage, type ChatMessagePart, textPart } from '@/lib/chat-messages'

import { preserveLocalPendingTurnMessages } from './utils'

/**
 * An answered clarify turn that compacts with session rotation before it
 * finishes: the live stream bubble holds [first segment, clarify tool call,
 * final reply] and its completion receipt names the PARENT's row ids. The
 * child's page carries the same turn under new row ids, as two assistant rows
 * (the call row, the final row). The refresh must pair the live bubble with
 * them, not keep it beside them.
 */
const clarify = (): ChatMessagePart =>
  ({
    type: 'tool-call',
    toolCallId: 'call_clarify_1',
    toolName: 'clarify',
    args: { questions: [{ question: 'which drink', choices: ['a', 'b'] }] },
    result: { responses: [{ question: 'which drink', answer: 'a' }] }
  }) as ChatMessagePart

const row = (
  id: string,
  role: ChatMessage['role'],
  parts: ChatMessagePart[],
  extra: Partial<ChatMessage> = {}
): ChatMessage => ({ id, role, parts, ...extra }) as ChatMessage

const FIRST = 'first segment words '.repeat(20).trim()

describe('a live clarify turn that rotated the session mid-turn', () => {
  const previous = [
    row('user-sub-1', 'user', [textPart('ask me')], { rowId: 12, timestamp: 1000.471 }),
    row('assistant-stream-1', 'assistant', [textPart(FIRST), clarify(), textPart('noted your choice')], {
      rowId: 15,
      timestamp: 1000.583,
      pending: false,
      durableComplete: false,
      persistedTurn: { complete: true, final_assistant_row_id: 15, row_ids: [12, 13, 14, 15], user_row_id: 12 }
    } as Partial<ChatMessage>)
  ]

  const next = [
    row('c-u', 'user', [{ ...textPart('ask me'), sourceRowId: 12 } as ChatMessagePart], {
      rowId: 12,
      timestamp: 1000.511
    }),
    row('c-call', 'assistant', [{ ...textPart(FIRST), sourceRowId: 13 } as ChatMessagePart, clarify()], {
      rowId: 13,
      timestamp: 1000.641
    }),
    row('c-final', 'assistant', [{ ...textPart('noted your choice'), sourceRowId: 15 } as ChatMessagePart], {
      rowId: 15,
      timestamp: 1001.842
    })
  ]

  it('draws the turn once', () => {
    const merged = preserveLocalPendingTurnMessages(next, previous)
    const finals = merged.filter(m => m.parts.some(p => p.type === 'text' && p.text.includes('noted your choice')))

    expect(merged.map(m => m.id)).toEqual(['c-u', 'c-call', 'c-final'])
    expect(finals).toHaveLength(1)
  })
})
