import { describe, expect, it } from 'vitest'

import { type ChatMessage, textPart } from '@/lib/chat-messages'

import { optimisticUserFoldsInto } from './optimistic-user-dedup'
import { preserveLocalPendingTurnMessages } from './utils'

/**
 * A send's optimistic bubble is `user-<submission id>`, and the stored row
 * records that same id in `display_metadata.submission_id` (hydrated as
 * `submissionId`). That is exact identity, so it must fold the bubble even when
 * the stored text no longer resembles what was typed.
 *
 * Seen live (2026-11-21, MBP): a screenshot send is a multimodal turn, and the
 * backend persists the turn's injected context as a durable text part — the
 * `<memory-context>` block AND a plugin note (`[Conduit: …]`) — into the row's
 * content. The tolerant text compare strips the memory block and the image
 * markers but not an arbitrary plugin note, so the twin never matched and the
 * bubble painted a second time under the next message.
 */
const message = (
  id: string,
  role: ChatMessage['role'],
  text: string,
  extra: Partial<ChatMessage> = {}
): ChatMessage => ({ id, role, parts: [textPart(text)], ...extra }) as ChatMessage

const SUB = 'b45d4458-9b7a-4152-90e6-7ace86e7a14c'
const CAPTION = 'why message duplication happening again on my MBP clien?'
const IMAGE = '/Users/clawbro/.hermes/cache/documents/native-inputs/83a7/shot.png'

const STORED = [
  CAPTION,
  '',
  `[Image attached at: ${IMAGE}]`,
  '[screenshot]',
  '<memory-context>\n[System note: recalled memory]\n- a fact\n</memory-context>',
  '',
  "[Conduit: the user's iPhone shares their calendar with you. Use the Conduit tool first.]"
].join('\n')

const userRows = (messages: ChatMessage[]) => messages.filter(row => row.role === 'user')

describe('optimistic user bubble folds by submission id', () => {
  it('folds a screenshot send whose stored row carries injected plugin context', () => {
    const local = message(`user-${SUB}`, 'user', CAPTION, { attachmentRefs: [IMAGE], timestamp: 1000 })
    const committed = message('432490', 'user', STORED, { rowId: 432490, submissionId: SUB, timestamp: 1001 })

    expect(optimisticUserFoldsInto(local, committed)).toBe(true)
  })

  it('paints the send once after the refresh, with the next prompt after it', () => {
    const previous = [
      message(`user-${SUB}`, 'user', CAPTION, { attachmentRefs: [IMAGE], timestamp: 1000 }),
      message('assistant-stream-1', 'assistant', '', { pending: true, timestamp: 1002 })
    ]

    const next = [
      message('432490', 'user', STORED, { rowId: 432490, submissionId: SUB, timestamp: 1001 }),
      message('432517', 'assistant', 'looking', { rowId: 432517, timestamp: 1030 }),
      message('432518', 'user', 'also why quota plugin is lagging', {
        rowId: 432518,
        submissionId: 'other-sub',
        timestamp: 1040
      })
    ]

    const merged = preserveLocalPendingTurnMessages(next, previous)

    expect(userRows(merged).map(row => row.id)).toEqual(['432490', '432518'])
  })

  it('folds by submission id even when a compaction renumbered the row', () => {
    const local = message(`user-${SUB}`, 'user', CAPTION, { attachmentRefs: [IMAGE], rowId: 432490, timestamp: 1000 })
    const carried = message('c-1', 'user', STORED, { rowId: 900, submissionId: SUB, timestamp: 1001 })

    expect(optimisticUserFoldsInto(local, carried)).toBe(true)
  })

  it('never folds a different send that only shares the caption', () => {
    const local = message(`user-${SUB}`, 'user', CAPTION, { attachmentRefs: [IMAGE], timestamp: 1000 })
    const older = message('400000', 'user', STORED, { rowId: 400000, submissionId: 'older-sub', timestamp: 10 })

    expect(optimisticUserFoldsInto(local, older)).toBe(false)
  })
})
