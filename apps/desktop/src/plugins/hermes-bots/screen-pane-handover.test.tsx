/**
 * The login-window hint is latched per attach (round 6, #913).
 *
 * Every password-only connection starts in its OWN login-window session; when the human logs in
 * there, screensharingd switches that SAME TCP connection to the console and never answers the
 * update request that was in flight across the switch. The bridge re-asks on the same socket, so
 * the pane must not redial: a new connection lands in a fresh login window (#903).
 *
 * `host_state` is host-global (a second viewer can be the one in a login window), so it may only
 * RAISE the hint for this attach — a later `false` or unknown poll must not retract it, and in
 * round 5 a host-wide edge hid both viewers' banners while both canvases were still blue. The
 * gateway now claims the console only for the SOLE attached viewer (`host_session {"console":true}`,
 * a host-wide true→false edge with no other viewer to explain it); with two viewers the hint stays
 * up as an unconfirmed hint and each attach can dismiss its own.
 */
import { act, fireEvent, render, waitFor, within } from '@testing-library/react'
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
      virtualLoginBanner: 'If you see a login window, log in on it to reach the Mini’s desktop.',
      virtualLoginDismiss: 'Dismiss login hint'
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

const BANNER = 'If you see a login window, log in on it to reach the Mini’s desktop.'
const DISMISS = 'Dismiss login hint'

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
      removeEventListener() {}
      send() {}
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

it('clears the hint only on the sole-viewer console edge, and keeps it cleared', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  const pane = within(view.container)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})
  expect(observes()).toBe(1)

  // First poll of this attach: the host reports a login-window session somewhere.
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.getByText(BANNER)).toBeTruthy()

  // The same socket is also painting: the hint sits over real frames, not a dead stream.
  paint(0)
  expect(paints.count).toBe(1)

  // A later false poll on its own is NOT evidence about this connection.
  control(0, { op: 'host_state', locked: false, virtual_login: false })
  expect(pane.getByText(BANNER)).toBeTruthy()

  // The bridge saw the host edge while this was the only viewer: the console is here now.
  control(0, { op: 'host_session', console: true })
  expect(pane.queryByText(BANNER)).toBeNull()

  // Later polls cannot raise it again on this attach, and nothing redialled.
  control(0, { op: 'host_state', locked: false, virtual_login: true })
  control(0, { op: 'host_state', locked: false, virtual_login: false })
  expect(pane.queryByText(BANNER)).toBeNull()

  paint(0)
  expect(paints.count).toBe(2)
  expect(sockets).toHaveLength(1)
  expect(observes()).toBe(1)
  view.unmount()
})

it('a false or unknown poll alone never clears a latched banner', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  const pane = within(view.container)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})

  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.getByText(BANNER)).toBeTruthy()

  control(0, { op: 'host_state', locked: false, virtual_login: false })
  expect(pane.getByText(BANNER)).toBeTruthy()

  // ioreg unavailable: the answer is unknown, which is no answer at all.
  control(0, { op: 'host_state', locked: null, virtual_login: null })
  expect(pane.getByText(BANNER)).toBeTruthy()

  // No host_session was sent for any of it: still the same connection, no redial.
  expect(sockets).toHaveLength(1)
  expect(observes()).toBe(1)
  view.unmount()
})

it('with two viewers neither claims the takeover and dismiss is per viewer', async () => {
  const first = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})
  const second = render(<BotScreenPane bot={otherBot} />)
  await waitFor(() => expect(sockets).toHaveLength(2))
  await act(async () => {})
  expect(observes()).toBe(2)

  const a = within(first.container)
  const b = within(second.container)

  // Both viewers exist in a host that reports a login window: the hint raises on both.
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  control(1, { op: 'host_state', locked: true, virtual_login: true })
  expect(a.getAllByText(BANNER)).toHaveLength(1)
  expect(b.getAllByText(BANNER)).toHaveLength(1)

  // The host-wide edge arrives at both connections; with two viewers attached the gateway never
  // claims a takeover, so neither hint is hidden and neither pane invents a switch of its own.
  control(0, { op: 'host_state', locked: false, virtual_login: false })
  control(1, { op: 'host_state', locked: false, virtual_login: false })
  expect(a.getAllByText(BANNER)).toHaveLength(1)
  expect(b.getAllByText(BANNER)).toHaveLength(1)

  // Dismissing is local to one attach: the other viewer keeps its hint.
  fireEvent.click(a.getByLabelText(DISMISS))
  expect(a.queryByText(BANNER)).toBeNull()
  expect(b.getAllByText(BANNER)).toHaveLength(1)

  // And a later positive poll does not bring the dismissed hint back on that attach.
  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(a.queryByText(BANNER)).toBeNull()
  expect(b.getAllByText(BANNER)).toHaveLength(1)

  expect(sockets).toHaveLength(2)
  expect(observes()).toBe(2)
  first.unmount()
  second.unmount()
})

it('resets the latch and the dismissal on a genuinely new attach', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  const pane = within(view.container)
  await waitFor(() => expect(sockets).toHaveLength(1))
  await act(async () => {})

  control(0, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.getByText(BANNER)).toBeTruthy()
  fireEvent.click(pane.getByLabelText(DISMISS))
  expect(pane.queryByText(BANNER)).toBeNull()

  // A new attach is a new session: the old connection's dismissal does not carry over.
  fireEvent.click(pane.getByLabelText('Reconnect'))
  await waitFor(() => expect(sockets).toHaveLength(2))
  await act(async () => {})
  expect(pane.queryByText(BANNER)).toBeNull()  // nothing seen on this socket yet

  control(1, { op: 'host_state', locked: true, virtual_login: true })
  expect(pane.getByText(BANNER)).toBeTruthy()
  expect(observes()).toBe(2)
  view.unmount()
})
