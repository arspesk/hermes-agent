import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { renderMessageStream } from './test-harness'

// Live repro (2026-11-21, MBP): the app relaunched mid-turn and hydrated the turn from history
// (row 433335 holds the reply segment, uid 4540…). The turn's late frames then landed on that
// hydrated view: the interim seal and the stopped turn's completion carrying the same words.
const SID = 'relaunch-reply'
const UID = 'u-reply-433335'
const SEGMENT = 'No live reload, so the app has to restart. You approved that. Deploying the widget to the MBP now:'

const PROMPT = 'i still can see the quota limits, it it stil lagging'
const call = (id: string) => [{ id, type: 'function', function: { name: 'terminal', arguments: '{}' } }]

// Shape of the real turn: a prompt, an empty tool round, then the reply segment beside its tool call.
const rows = [
  { id: 433299, row_id: 433299, role: 'user', content: PROMPT, timestamp: 1795299711, message_uid: 'u-prompt' },
  { id: 433301, row_id: 433301, role: 'assistant', content: '', tool_calls: call('call_a'), timestamp: 1795299726, message_uid: 'u-round-1' },
  { id: 433302, row_id: 433302, role: 'tool', content: 'ok', tool_call_id: 'call_a', timestamp: 1795299727, message_uid: 'u-tool-1' },
  { id: 433335, row_id: 433335, role: 'assistant', content: SEGMENT, tool_calls: call('call_b'), timestamp: 1795299784, message_uid: UID },
  { id: 433336, row_id: 433336, role: 'tool', content: 'ok', tool_call_id: 'call_b', timestamp: 1795299785, message_uid: 'u-tool-2' }
] as unknown as SessionMessage[]

afterEach(cleanup)

const hydrated = (): Map<string, ClientSessionState> =>
  new Map([[SID, { ...createClientSessionState(), busy: true, messages: toChatMessages(rows) }]])

const copies = (state: ClientSessionState) =>
  state.messages.filter(message => message.role === 'assistant' && chatMessageText(message).includes('No live reload')).length

describe('late frames after a relaunch fold into the stored reply by message_uid', () => {
  const uid = { message_uid: UID }

  const run = async (frames: [GatewayEvent['type'], Record<string, unknown>][]) => {
    const stream = renderMessageStream(SID, { states: hydrated() })

    for (const [type, payload] of frames) {
      await act(() => stream.handleEvent({ type, payload, session_id: SID } as GatewayEvent))
    }

    return stream.state()
  }

  it('a redelivered interim seal paints the stored reply once', async () => {
    expect(copies(await run([['message.interim', { text: SEGMENT, already_streamed: true, timestamp: 1795299784, ...uid }]]))).toBe(1)
  })

  it('the stopped turn completion paints the stored reply once', async () => {
    expect(
      copies(await run([['message.complete', { text: SEGMENT, status: 'interrupted', timestamp: 1795299790, ...uid }]]))
    ).toBe(1)
  })

  it('keeps a completion whose uid no stored bubble holds', async () => {
    const state = await run([['message.complete', { text: 'A different final answer.', status: 'complete', timestamp: 1795299790, message_uid: 'u-new' }]])

    expect(state.messages.filter(message => chatMessageText(message).includes('A different final answer.'))).toHaveLength(1)
    expect(copies(state)).toBe(1)
  })

  it('a fresh stream of the same words after a relaunch paints once', async () => {
    expect(
      copies(
        await run([
          ['message.start', {}],
          ['message.delta', { text: SEGMENT, timestamp: 1795299785 }],
          ['message.complete', { text: SEGMENT, status: 'interrupted', timestamp: 1795299790, ...uid }]
        ])
      )
    ).toBe(1)
  })
})
