import { describe, expect, it } from 'vitest'

import { type ChatMessage, textPart } from '@/lib/chat-messages'

import { preserveLocalPendingTurnMessages } from './utils'

/**
 * A prompt the user sent once must paint once after the transcript refreshes.
 *
 * Two shapes used to leave the optimistic `user-*` bubble beside its committed
 * twin: a compaction rotation (the refresh targets the NEW child session, where
 * the carried user row has a fresh row id while the submit receipt still names
 * the parent's id — ids are not comparable across that boundary) and an
 * interrupted streaming turn (the supersede reset the local turn state, but the
 * committed copy is there). The receipt's row id is not durable identity across
 * either boundary; the committed row's timestamp is what proves it is this send
 * and not a genuinely repeated older prompt.
 */
const message = (
  id: string,
  role: ChatMessage['role'],
  text: string,
  extra: Partial<ChatMessage> = {}
): ChatMessage => ({ id, role, parts: [textPart(text)], ...extra }) as ChatMessage

const userRows = (messages: ChatMessage[]) => messages.filter(message => message.role === 'user')

describe('optimistic user twin across a compaction rotation', () => {
  it('folds the optimistic send into the carried copy in the new child session', () => {
    // The live receipt bound rowId 421040 in the parent's id space; the child's
    // page carries the same turn under its own numbering (100/101). The pagination
    // rule cannot prove either way across the rotation, so identity must come from
    // the committed timestamp, not the receipt id.
    const previous = [
      message('u-old', 'user', 'earlier', { rowId: 420100, timestamp: 900 }),
      message('a-old', 'assistant', 'earlier answer', { rowId: 420101, timestamp: 901 }),
      message('user-sub-1', 'user', 'ok continue dispatching the rest of the cards', {
        rowId: 421040,
        timestamp: 1000
      }),
      message('assistant-stream-1', 'assistant', 'done', {
        rowId: 421041,
        timestamp: 1001,
        pending: false,
        durableComplete: true
      })
    ]

    const next = [
      message('c-u-old', 'user', 'earlier', { rowId: 100, timestamp: 900 }),
      message('c-a-old', 'assistant', 'earlier answer', { rowId: 101, timestamp: 901 }),
      message('c-u', 'user', 'ok continue dispatching the rest of the cards', { rowId: 130, timestamp: 1000 }),
      message('c-a', 'assistant', 'done', { rowId: 131, timestamp: 1001 })
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.map(message => message.id)).toEqual(['c-u-old', 'c-a-old', 'c-u', 'c-a'])
    expect(userRows(merged)).toHaveLength(2)
    expect(merged.some(message => message.id.startsWith('user-'))).toBe(false)
  })

  it('folds an attachment send whose carried copy was rewritten into marker lines', () => {
    const previous = [
      message('u-old', 'user', 'first', { rowId: 10, timestamp: 900 }),
      message('a-old', 'assistant', 'first answer', { rowId: 11, timestamp: 901 }),
      message('user-sub-att', 'user', 'unable to publish', {
        rowId: 901,
        timestamp: 1000,
        attachmentRefs: ['data:image/png;base64,AAAA']
      })
    ]

    const next = [
      message('c-u-old', 'user', 'first', { rowId: 100, timestamp: 900 }),
      message('c-a-old', 'assistant', 'first answer', { rowId: 101, timestamp: 901 }),
      message('c-u-att', 'user', 'unable to publish\n\n[Image attached at: /tmp/shot.png]\n[screenshot]', {
        rowId: 130,
        timestamp: 1000
      })
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.map(message => message.id)).toEqual(['c-u-old', 'c-a-old', 'c-u-att'])
    expect(merged.some(message => message.id.startsWith('user-'))).toBe(false)
  })
})

describe('optimistic user twin across an interrupted streaming turn', () => {
  it('folds the send into its committed copy after the supersede reset the local turn', () => {
    const previous = [
      message('u-1', 'user', 'first', { rowId: 10, timestamp: 900 }),
      message('a-1', 'assistant', 'first answer', { rowId: 11, timestamp: 901 }),
      message('user-sub-2', 'user', 'saying the word', { rowId: 900, timestamp: 1000 }),
      message('assistant-stream-2', 'assistant', 'I said', { rowId: 901, timestamp: 1001, pending: true })
    ]

    const next = [
      message('s-u1', 'user', 'first', { rowId: 100, timestamp: 900 }),
      message('s-a1', 'assistant', 'first answer', { rowId: 101, timestamp: 901 }),
      message('s-u2', 'user', 'saying the word', { rowId: 120, timestamp: 1000 }),
      message('s-a2', 'assistant', 'I said the word.', { rowId: 121, timestamp: 1002 })
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.map(message => message.id)).toEqual(['s-u1', 's-a1', 's-u2', 's-a2'])
    expect(userRows(merged)).toHaveLength(2)
  })
})

describe('a genuinely repeated prompt stays a new turn', () => {
  it('does not fold into an OLDER identical committed prompt', () => {
    const previous = [
      message('u-old', 'user', 'what time is it?', { rowId: 100, timestamp: 10 }),
      message('a-old', 'assistant', 'noon', { rowId: 101, timestamp: 11 }),
      message('user-sub-3', 'user', 'what time is it?', { rowId: 900, timestamp: 2000 })
    ]

    const next = [
      message('s-u-old', 'user', 'what time is it?', { rowId: 120, timestamp: 10 }),
      message('s-a-old', 'assistant', 'noon', { rowId: 121, timestamp: 11 })
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(merged.map(message => message.id)).toContain('user-sub-3')
  })
})
