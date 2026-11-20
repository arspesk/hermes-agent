import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import { $activeGatewayProfile } from '@/store/profile'
import {
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { useMessageStream } from './use-message-stream'
import { useSessionActions } from './use-session-actions'
import { useSessionStateCache } from './use-session-state-cache'

// Live receipt (2026-11-20, Desktop on the Mini): send a prompt, switch to another
// chat while the turn runs, switch back, and part of the running turn drew twice
// until it finished. A long chat (over one 120-row page) carried the live reply
// through the refresh graft and drew it again; a prompt with an `@url:` reference
// is stored with a `--- Context Warnings ---` footer, so the live turn never
// anchored and its narration was projected again under the stored copy.

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

const storedId = 'switch-stored'
const runtimeId = 'switch-runtime'
const submissionId = 'sub-b'
const streamId = 'assistant-stream-1763600000000-7'
const noop = async () => undefined
const NOTES = 'reading the notes'
const LINKS = 'checking the links'
const P = 132

// 131 stored rows of older turns, so the newest 120-row page starts mid-history.
const history: SessionMessage[] = Array.from({ length: 26 }, (_, turn) => {
  const b = turn * 5 + 1

  return [
    { id: b, role: 'user', content: `old prompt ${turn}`, timestamp: b },
    {
      id: b + 1,
      role: 'assistant',
      content: `old look ${turn}`,
      timestamp: b + 1,
      tool_calls: [{ id: `old-${turn}`, type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: b + 2, role: 'tool', content: 'ok', tool_call_id: `old-${turn}`, tool_name: 'terminal', timestamp: b + 2 },
    { id: b + 3, role: 'assistant', content: `old answer ${turn}`, timestamp: b + 3 },
    { id: b + 4, role: 'user', content: `old follow ${turn}`, timestamp: b + 4 }
  ] as SessionMessage[]
})
  .flat()
  .concat([{ id: 131, role: 'assistant', content: 'old final answer', timestamp: 131 } as SessionMessage])

const call = (round: number) => ({
  id: `live-${round}`,
  type: 'function',
  function: { name: 'terminal', arguments: '{"command":"echo"}' }
})

const liveCall = (round: number) => ({
  type: 'tool-call' as const,
  toolCallId: `live-${round}`,
  toolName: 'terminal',
  args: { command: 'echo' } as never,
  argsText: '{"command":"echo"}',
  result: 'ok',
  completedAt: 2_000
})

interface Case {
  /** How the optimistic prompt is tied to its stored row. */
  identity: 'row id' | 'submission id'
  /** Tool rounds the backend has already stored when the view comes back. */
  rounds: 0 | 1 | 2
  /** The stored prompt: as typed, or with the `@url:` prologue's warning footer. */
  stored: 'verbatim' | 'rewritten'
  page: 120 | 200
}

function scenario({ identity, rounds, stored, page }: Case) {
  const prompt = stored === 'rewritten' ? '@url:`https://example.test/r/board/` have you lost the board designs' : 'please check the logs'

  const storedPrompt =
    stored === 'rewritten'
      ? `${prompt}\n\n--- Context Warnings ---\n- @url:\`https://example.test/r/board/\`: Blocked: URL targets a private or internal network address`
      : prompt

  const rows: SessionMessage[] = [
    ...history,
    {
      id: P,
      role: 'user',
      content: storedPrompt,
      timestamp: 200,
      ...(identity === 'submission id' ? { display_metadata: { submission_id: submissionId } } : {})
    } as SessionMessage,
    ...(rounds >= 1
      ? ([
          { id: P + 1, role: 'assistant', content: NOTES, timestamp: 201, tool_calls: [call(1)] },
          { id: P + 2, role: 'tool', content: 'ok', tool_call_id: 'live-1', tool_name: 'terminal', timestamp: 202 }
        ] as SessionMessage[])
      : []),
    ...(rounds >= 2
      ? ([
          { id: P + 3, role: 'assistant', content: LINKS, timestamp: 203, tool_calls: [call(2)] },
          { id: P + 4, role: 'tool', content: 'ok', tool_call_id: 'live-2', tool_name: 'terminal', timestamp: 204 }
        ] as SessionMessage[])
      : [])
  ]

  // What this view painted before it switched away: the prompt it sent and the
  // reply streaming under it, as far as the turn has got.
  const painted: ChatMessage[] = [
    ...toChatMessages(history),
    {
      id: `user-${submissionId}`,
      role: 'user',
      parts: [{ type: 'text', text: prompt }],
      timestamp: 200,
      ...(identity === 'row id' ? { rowId: P } : {})
    },
    {
      id: streamId,
      role: 'assistant',
      pending: true,
      parts: [
        { type: 'text', text: NOTES },
        ...(rounds >= 1 ? [liveCall(1), { type: 'text' as const, text: LINKS }] : []),
        ...(rounds >= 2 ? [liveCall(2)] : [])
      ]
    }
  ]

  const activated = {
    session_id: runtimeId,
    session_key: storedId,
    resumed: storedId,
    messages: [],
    messages_omitted: true,
    message_count: 3,
    running: true,
    turn_started_at: 20.2,
    inflight: { user: prompt, assistant: rounds === 0 ? NOTES : `${NOTES}\n\n${LINKS}`, streaming: true },
    info: {}
  } as unknown as SessionResumeResult

  return { prompt, page: rows.slice(-page), painted, activated }
}

async function switchBack(c: Case) {
  const { prompt, page, painted, activated } = scenario(c)
  vi.mocked(getLatestSessionMessages).mockResolvedValue({ session_id: storedId, messages: page })

  const requestGateway = vi.fn(async (method: string) =>
    method === 'session.activate' || method === 'session.resume' ? activated : {}
  )

  const hook = renderHook(() => {
    const busyRef = useRef(false)
    const queryClient = useRef(new QueryClient()).current

    const cache = useSessionStateCache({
      activeSessionId: null,
      selectedStoredSessionId: null,
      busyRef,
      setMessages,
      setBusy,
      setAwaitingResponse
    })

    const actions = useSessionActions({
      ...cache,
      activeSessionId: null,
      selectedStoredSessionId: null,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken: () => 'B',
      getRoutedStoredSessionId: () => storedId,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: null
    })

    useMessageStream({
      ...cache,
      queryClient,
      hydrateFromStoredSession: noop,
      refreshHermesConfig: noop,
      refreshSessions: noop
    })

    return { cache, actions }
  })

  act(() => {
    hook.result.current.cache.updateSessionState(
      runtimeId,
      state => ({
        ...state,
        messages: painted,
        busy: true,
        awaitingResponse: true,
        turnLive: true,
        sawAssistantPayload: true,
        streamId
      }),
      storedId
    )
  })

  // The view is on another chat; coming back re-activates this one.
  hook.result.current.cache.activeSessionIdRef.current = 'other-runtime'
  hook.result.current.cache.selectedStoredSessionIdRef.current = 'other-stored'

  await act(async () => {
    await hook.result.current.actions.resumeSession(storedId, true)
  })

  return { prompt, messages: hook.result.current.cache.sessionStateByRuntimeIdRef.current.get(runtimeId)?.messages ?? [] }
}

const drawn = (messages: ChatMessage[], text: string) =>
  messages.filter(message => chatMessageText(message).includes(text)).length

beforeEach(() => {
  localStorage.clear()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  _resetSessionOwnerHintsForTests()
  $activeGatewayProfile.set('default')
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  setSessions([
    {
      id: storedId,
      title: storedId,
      source: 'desktop',
      message_count: 3,
      tool_call_count: 0,
      is_active: true,
      started_at: 1,
      last_active: 1,
      ended_at: null,
      model: null,
      preview: null,
      input_tokens: 0,
      output_tokens: 0
    }
  ])
  vi.mocked(getLatestSessionMessages).mockReset()
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  localStorage.clear()
  setSessions([])
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  vi.restoreAllMocks()
})

describe('switching back to a chat whose turn is still running draws the turn once', () => {
  for (const identity of ['row id', 'submission id'] as const) {
    for (const stored of ['verbatim', 'rewritten'] as const) {
      for (const rounds of [0, 1, 2] as const) {
        for (const page of [120, 200] as const) {
          it(`prompt tied by ${identity}, stored ${stored}, ${rounds} tool rounds stored, ${page === 120 ? 'long chat' : 'one page'}`, async () => {
            const { prompt, messages } = await switchBack({ identity, rounds, stored, page })

            expect(drawn(messages, prompt)).toBe(1)
            expect(drawn(messages, NOTES)).toBe(1)
            expect(drawn(messages, LINKS)).toBe(rounds === 0 ? 0 : 1)
            expect(new Set(messages.map(message => message.id)).size).toBe(messages.length)
          })
        }
      }
    }
  }
})
