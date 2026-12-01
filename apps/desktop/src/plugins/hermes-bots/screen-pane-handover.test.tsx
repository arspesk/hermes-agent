/**
 * The login-window handover keeps the RFB connection (round 5).
 *
 * Every password-only connection starts in its OWN login-window session; when the human logs in
 * there, screensharingd switches that SAME TCP connection to the console and never answers the
 * update request that was in flight across the switch. The bridge re-asks on the same socket, so
 * the pane must not redial: a new connection lands in a fresh login window (#903).
 *
 * `host_state` is host-global (a second viewer can be the one in a login window), so it may only
 * RAISE the banner. The bridge's per-connection `host_session` frame — raised on evidence from
 * this very socket — is what clears it, once and for good.
 */
import { act, render, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

type FakeSocket = {
  onmessage: ((event: { data: unknown }) => void) | null
  deliver: (data: string | ArrayBuffer) => void
  closed: boolean
}

const sockets = vi.hoisted(() => [] as FakeSocket[])
const paints = vi.hoisted(() => ({ count: 0 }))
const retention = vi.hoisted(() => ({ held: 0 }))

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
    host: {
      onEvent: onGatewayEvent,
      retainProfile: async () => {
        retention.held += 1

        return () => {
          retention.held -= 1
        }
      }
    }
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
      streamLost: 'Stream lost',
      attaching: 'Attaching',
      virtualLoginBanner: 'Log in on this screen to reach the Mini’s desktop.'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  // Real pure helpers (viewerHash / leaseHeldBy); only the gateway legs are faked.
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn(),
  resolveScreenWsUrl: vi.fn(async () => 'ws://localhost/api/display/ws'),
  isEventForBotScreen: () => false
}))
vi.mock('@novnc/novnc', () => ({
  default: class {
    private listeners = new Map<string, Array<(event: { detail?: unknown }) => void>>()
    viewOnly = true
    constructor(
      _target: HTMLElement,
      private socket: { onmessage: ((event: { data: unknown }) => void) | null }
    ) {
      // noVNC 1.7 binds `onmessage` synchronously in its constructor: the pane's control-frame
      // router wraps exactly this handler, so a binary frame is the only thing that "paints".
      socket.onmessage = () => {
        paints.count += 1
      }
    }
    emit(type: string, detail?: unknown) {
      for (const listener of this.listeners.get(type) ?? []) {
        listener({ detail })
      }
    }
    addEventListener(type: string, callback: (event: { detail?: unknown }) => void) {
      this.listeners.set(type, [...(this.listeners.get(type) ?? []), callback])

      if (type === 'connect') {
        queueMicrotask(() => callback({}))
      }
    }
    disconnect() {
      this.socket.onmessage = null
    }
    focus() {}
  }
}))

import { displayRequest } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { $screenState } from './screen-state'

const bot: RosterRow = { name: 'default', connectionId: 'host-a' }
const otherBot: RosterRow = { name: 'other', connectionId: 'host-a' }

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
  placement: 'host-display',
  lease: { holder: 'human', viewer_id: null, viewer_hash: 'e0f9a555d558', since: 1, reason: '', epoch: 1 }
}

const BANNER = 'Log in on this screen to reach the Mini’s desktop.'

beforeEach(() => {
  $screenState.set({})
  sockets.length = 0
  paints.count = 0
  retention.held = 0
  vi.mocked(displayRequest)
    .mockReset()
    .mockResolvedValue({ ...status, ticket: 'test-ticket', viewer_id: 'this-viewer' })
  vi.stubGlobal(
    'WebSocket',
    class {
      onmessage: ((event: { data: unknown }) => void) | null = null
      closed = false
      constructor() {
        sockets.push(this as unknown as FakeSocket)
      }
      addEventListener() {}
      deliver(data: string | ArrayBuffer) {
        this.onmessage?.({ data })
      }
      close() {
        this.closed = true
      }
    }
  )
})

afterEach(() => vi.unstubAllGlobals())

const observes = () =>
  vi.mocked(displayRequest).mock.calls.filter(([, method]) => method === 'display.observe').length

const control = (index: number, payload: Record<string, unknown>) => {
  act(() => sockets[index].deliver(JSON.stringify(payload)))
}

const paint = (index: number) => {
  act(() => sockets[index].deliver(new ArrayBuffer(4)))
}

it('shows the banner in a login window, then clears it on its own connection and stays cleared', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  const pane = within(view.container)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})
  expect(observes()).toBe(1)

  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.getByText(BANNER)).toBeTruthy()

  paint(0)
  expect(paints.count).toBe(1)

  // The bridge saw THIS socket produce console pixels: clear, and keep the RFB connection.
  control(0, { op: 'host_session', switch: true })
  expect(pane.queryByText(BANNER)).toBeNull()
  expect(sockets).toHaveLength(1)
  expect(observes()).toBe(1)

  // The same connection keeps painting, and the host flag alone may not raise the banner again.
  paint(0)
  expect(paints.count).toBe(2)
  control(0, { op: 'host_state', locked: false, virtual_login: false })
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.queryByText(BANNER)).toBeNull()

  expect(sockets).toHaveLength(1)
  expect(observes()).toBe(1)
  view.unmount()
})

it('is per connection: a second viewer’s handover neither clears nor redials this one', async () => {
  const first = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})
  const second = render(<BotScreenPane bot={otherBot} />)
  await waitFor(() => expect(sockets).toHaveLength(2))
  await act(async () => {})
  expect(observes()).toBe(2)

  // Both viewers exist in a host that reports a login window: the host-global hint raises both.
  const a = within(first.container)
  const b = within(second.container)
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  control(1, { op: 'host_state', locked: true, virtual_login: true })
  expect(a.getAllByText(BANNER)).toHaveLength(1)
  expect(b.getAllByText(BANNER)).toHaveLength(1)

  // The console takes over viewer 0's connection only. The host still reports a login window (it
  // belongs to viewer 1), so the global flag says true for both — but only viewer 0's own socket
  // carries evidence for viewer 0, and viewer 1's banner must not move for it.
  control(0, { op: 'host_session', switch: true })
  expect(a.queryByText(BANNER)).toBeNull()
  expect(b.getAllByText(BANNER)).toHaveLength(1)
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(a.queryByText(BANNER)).toBeNull()

  control(1, { op: 'host_session', switch: true })
  expect(b.queryByText(BANNER)).toBeNull()

  // Zero new dials for either viewer across the whole handover.
  expect(sockets).toHaveLength(2)
  expect(observes()).toBe(2)
  first.unmount()
  second.unmount()
})
