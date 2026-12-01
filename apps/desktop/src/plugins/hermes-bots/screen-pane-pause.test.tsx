/**
 * The pane's half of the load budget: a pane nobody can see costs the Mini nothing.
 *
 * `visibilitychange` sends `{"op":"pause","paused":...}` on the display socket. The bridge stops
 * the picture server-side (no upstream update request, no encode, no send) while the socket and
 * the lease stay, so a minimised window or a background tab is not a silent 15 fps pull on the
 * console's own RFB server.
 */

import { act, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

const sockets = vi.hoisted(
  () =>
    [] as Array<{
      sent: string[]
      readyState: number
      closeCodes: number[]
      open: () => void
    }>
)

const rfbs = vi.hoisted(() => [] as Array<{ emit: (type: string, detail?: unknown) => void }>)

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')

  return {
    Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
      <button {...props}>{children}</button>
    ),
    Codicon: () => null,
    GlyphSpinner: () => null,
    Tip: ({ children }: { children: ReactNode }) => <>{children}</>,
    EmptyState: () => null,
    useValue: useStore,
    host: { onEvent: onGatewayEvent, retainProfile: async () => () => {} }
  }
})
vi.mock('./routing', () => {
  const route = { connectionId: 'host-a', mode: 'remote', profile: 'default', targetProfile: 'default' }

  return { botConnectionRoute: () => route, resolveBotConnectionRoute: () => ({ status: 'resolved', route }) }
})
vi.mock('./data', () => ({ botSelectionKey: (bot: RosterRow) => bot.name }))
vi.mock('./i18n', () => ({
  useBots: () => ({
    screen: {
      title: 'Screen',
      controlTaken: 'Another viewer took control',
      youControl: 'You control',
      handBack: 'Hand back',
      takeOver: 'Take over',
      reconnect: 'Reconnect',
      streamLost: 'Stream lost'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn(),
  resolveScreenWsUrl: vi.fn(async () => 'ws://localhost/api/display/ws'),
  isEventForBotScreen: () => false
}))
vi.mock('@novnc/novnc', () => ({
  default: class {
    viewOnly = true
    constructor(_target: HTMLElement) {
      rfbs.push(this)
    }
    addEventListener(type: string, callback: () => void) {
      if (type === 'connect') {
        queueMicrotask(() => callback())
      }
    }
    emit(_type: string, _detail?: unknown) {}
    disconnect() {}
    focus() {}
  }
}))

import { displayRequest } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { $screenState } from './screen-state'

const bot: RosterRow = { name: 'default' }

const status: DisplayStatus = {
  profile: 'default',
  profile_key: '/home/hermes/.hermes',
  supported: true,
  installed: true,
  missing: [],
  running: true,
  pid: 42,
  display: ':20',
  socket: '/tmp/rfb.sock',
  geometry: '1440x900',
  install_command: null,
  lease: { holder: 'human', viewer_id: null, viewer_hash: 'e0f9a555d558', since: 1, reason: '', epoch: 1 }
}

let hidden = false

function setHidden(next: boolean): void {
  hidden = next
  // eslint-disable-next-line no-restricted-globals -- jsdom's document IS the visibility source
  document.dispatchEvent(new Event('visibilitychange'))
}

beforeEach(() => {
  $screenState.set({})
  sockets.length = 0
  rfbs.length = 0
  hidden = false
  // eslint-disable-next-line no-restricted-globals -- jsdom's document IS the visibility source
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden })
  vi.mocked(displayRequest)
    .mockReset()
    .mockResolvedValue({ ...status, ticket: 'test-ticket', viewer_id: 'this-viewer' })
  vi.stubGlobal(
    'WebSocket',
    class {
      static uploads: string[] = []
      sent: string[] = []
      readyState = 0 // CONNECTING: noVNC's socket is dialled before the pane can speak on it
      closeCodes: number[] = []
      private onOpen: Array<() => void> = []
      constructor() {
        sockets.push(this)
      }
      addEventListener(type: string, listener: () => void) {
        if (type === 'open') {
          this.onOpen.push(listener)
        }
      }
      removeEventListener(type: string, listener: () => void) {
        if (type === 'open') {
          this.onOpen = this.onOpen.filter(entry => entry !== listener)
        }
      }

      open() {
        this.readyState = 1

        for (const listener of this.onOpen) {
          listener()
        }
      }

      send(data: string) {
        this.sent.push(data)
      }
      close(code?: number) {
        this.readyState = 3
        this.closeCodes.push(code ?? 1005)
      }
    }
  )
})

afterEach(() => vi.unstubAllGlobals())

it('stops the picture while the pane is hidden and asks for a whole frame when it comes back', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})

  act(() => sockets[0].open())

  // Visible, and the bridge knows it: the pane opened it, so the first answer is "do not pause".
  expect(sockets[0].sent).toEqual([JSON.stringify({ op: 'pause', paused: false })])

  act(() => setHidden(true))
  expect(sockets[0].sent.at(-1)).toBe(JSON.stringify({ op: 'pause', paused: true }))

  act(() => setHidden(false))
  expect(sockets[0].sent.at(-1)).toBe(JSON.stringify({ op: 'pause', paused: false }))
  expect(sockets[0].closeCodes).toEqual([])

  view.unmount()
})

it('pauses a pane that is opened in a background tab from its first frame', async () => {
  hidden = true
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})

  act(() => sockets[0].open())
  expect(sockets[0].sent).toEqual([JSON.stringify({ op: 'pause', paused: true })])

  act(() => setHidden(false))
  expect(sockets[0].sent.at(-1)).toBe(JSON.stringify({ op: 'pause', paused: false }))
  view.unmount()
})

it('stops listening when the attach it belongs to goes away', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})
  act(() => sockets[0].open())

  view.unmount()

  const sentAfterUnmount = sockets[0].sent.length
  setHidden(true)
  expect(sockets[0].sent.length).toBe(sentAfterUnmount)
})
