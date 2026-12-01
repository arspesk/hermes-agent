/**
 * macOS host display: the pane shows this Mac's real console. There is nothing to install or start, so the
 * Start/Install flow never appears; an unset password and a switched-off Screen Sharing are plain states, and a
 * live console says what it is and that a normal Screen Sharing session bypasses the lease.
 */
import { act, render } from '@testing-library/react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type { RosterRow } from './types'

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')

  return {
    Button: (props: ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props} />,
    Codicon: () => null,
    GlyphSpinner: () => null,
    Tip: ({ children }: { children: ReactNode }) => <>{children}</>,
    EmptyState: ({ title, description }: { title: string; description: string }) => (
      <div>
        <h2>{title}</h2>
        <p>{description}</p>
      </div>
    ),
    useValue: useStore,
    host: { onEvent: onGatewayEvent, requestProfile: vi.fn() }
  }
})
vi.mock('./routing', () => {
  const route = { connectionId: 'mini', mode: 'local', profile: 'default', targetProfile: 'default' }

  return { botConnectionRoute: () => route, resolveBotConnectionRoute: () => ({ status: 'resolved', route }) }
})
vi.mock('./data', () => ({ botSelectionKey: (bot: RosterRow) => bot.name }))
vi.mock('./i18n', () => ({
  useBots: () => ({
    screen: {
      title: 'Screen',
      start: 'Start',
      install: 'Install on host',
      stoppedTitle: 'Screen is off',
      hostNotConfiguredTitle: 'Screen shows this Mac’s real console',
      hostNotConfiguredBody: (env: string) => `Store the VNC password in ${env}`,
      hostUnreachableTitle: 'Screen Sharing is off',
      hostUnreachableBody: 'Turn on Screen Sharing',
      hostRealConsole: 'Real console',
      hostBypassNote: 'A normal Screen Sharing session bypasses the lease',
      hostLockedNote: 'Console is locked'
    }
  })
}))

import { host } from '@hermes/plugin-sdk'

import { BotScreenPane } from './screen-pane'
import { $screenState, setScreenStatus } from './screen-state'

const bot: RosterRow = { name: 'default', connectionId: 'mini', connectionKind: 'local' }

const hostStatus = (running: boolean, hostDisplay: Partial<NonNullable<DisplayStatus['host_display']>>): DisplayStatus => ({
  profile: 'default',
  profile_key: '/profiles/test-host-display',
  supported: true,
  installed: true,
  missing: [],
  running,
  pid: null,
  display: null,
  socket: null,
  geometry: '1440x900',
  install_command: null,
  placement: 'host-display',
  host_display: { configured: true, reachable: true, locked: false, password_env: 'HERMES_HOST_VNC_PASSWORD', ...hostDisplay },
  lease: { holder: 'agent', viewer_id: null, viewer_hash: null, since: 1, reason: '', epoch: 0 }
})

async function mount(status: DisplayStatus) {
  setScreenStatus(bot, status)
  // The pane re-reads display.status on mount; answer with the same truth.
  vi.mocked(host.requestProfile).mockImplementation(() => Promise.resolve(status) as never)
  const view = render(<BotScreenPane bot={bot} />)
  await act(async () => {})

  return view
}

beforeEach(() => {
  $screenState.set({})
  vi.mocked(host.requestProfile).mockReset()
})

afterEach(() => vi.restoreAllMocks())

it('an unset VNC password is a plain "not configured" state naming the env var, with no Start or Install', async () => {
  const view = await mount(hostStatus(false, { configured: false }))

  expect(view.getByText('Store the VNC password in HERMES_HOST_VNC_PASSWORD')).toBeTruthy()
  expect(view.queryByText('Start')).toBeNull()
  expect(view.queryByText('Install on host')).toBeNull()
  view.unmount()
})

it('Screen Sharing switched off is a plain state with no Start button', async () => {
  const view = await mount(hostStatus(false, { reachable: false }))

  expect(view.getByText('Turn on Screen Sharing')).toBeTruthy()
  expect(view.queryByText('Start')).toBeNull()
  view.unmount()
})

it('a live console says it is the real console, that Screen Sharing bypasses the lease, and when it is locked', async () => {
  const view = await mount(hostStatus(true, { locked: true }))

  expect(view.getByText('Real console')).toBeTruthy()
  expect(view.getByText('A normal Screen Sharing session bypasses the lease')).toBeTruthy()
  expect(view.getByText(/Console is locked/)).toBeTruthy()
  view.unmount()
})

it('an unlocked live console shows no locked note', async () => {
  const view = await mount(hostStatus(true, { locked: false }))

  expect(view.getByText('Real console')).toBeTruthy()
  expect(view.queryByText(/Console is locked/)).toBeNull()
  view.unmount()
})

it('a config error is shown as the reason instead of being hidden behind "Screen Sharing is off"', async () => {
  const error = 'computer_use.host_display.vnc_password_env must be a plain environment variable name'
  const view = await mount(hostStatus(false, { configured: false, error }))

  expect(view.getByText(new RegExp(error))).toBeTruthy()
  view.unmount()

  const off = await mount(hostStatus(false, { reachable: false, error: 'refused: not a loopback endpoint' }))

  expect(off.getByText(/refused: not a loopback endpoint/)).toBeTruthy()
  off.unmount()
})
