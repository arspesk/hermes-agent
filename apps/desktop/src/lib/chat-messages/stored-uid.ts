import type { ChatMessage } from './types'

/**
 * Stable stored-row identity for assistant bubbles (ChatMessage.storedMessageUids).
 *
 * Row ids are rewritten when a session compacts; `message_uid` is not. A live
 * bubble bound to a uid therefore still finds its saved copy after a compaction,
 * a reconnect or an app relaunch, where row ids and word-for-word text both miss.
 */
export function storedUidsOf(message: ChatMessage): string[] {
  const uids = message.storedMessageUids ?? []

  return message.messageUid && !uids.includes(message.messageUid) ? [message.messageUid, ...uids] : uids
}

export function hasStoredMessageUid(message: ChatMessage, uid: string): boolean {
  return storedUidsOf(message).includes(uid)
}

export function withStoredMessageUid(message: ChatMessage, uid: string | undefined): ChatMessage {
  if (!uid || hasStoredMessageUid(message, uid)) {
    return message
  }

  return { ...message, storedMessageUids: [...(message.storedMessageUids ?? []), uid] }
}
