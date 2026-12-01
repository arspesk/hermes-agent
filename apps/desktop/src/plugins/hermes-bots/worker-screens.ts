/**
 * Bot Mode → the gateway's existing `/worker-screens` page.
 *
 * Kanban test/dogfood runs start headless Chromes with throwaway profiles; the gateway already
 * serves a read-only live view of them at `/worker-screens` (same origin the Desktop talks to,
 * already tailnet-served — nothing new is exposed here). This is only the way IN from the
 * Desktop: resolve that origin exactly the way every sibling gateway route is resolved, then hand
 * the page to the system browser, because the page is HTML served by the gateway, not an app
 * route.
 */

import { resolveSiblingWsUrl } from '@hermes/plugin-sdk'

/** The gateway path this entry opens. */
export const WORKER_SCREENS_PATH = '/worker-screens'

/** A Desktop-bridge handle, when this window has one (the Webapp build does not). */
type DesktopBridge = { openExternal?: (url: string) => void | Promise<void> }

function desktopBridge(): DesktopBridge | undefined {
  return (globalThis as { hermesDesktop?: DesktopBridge }).hermesDesktop
}

/**
 * The page URL on the gateway this window already talks to.
 *
 * `resolveSiblingWsUrl` answers a ws(s) URL on the `/api/ws` origin; a page load is http(s) on
 * that same origin. The gateway credential is dropped: it is minted for `/api/ws`, and a spent
 * ticket in the query string is worse than none at all.
 */
export async function workerScreensUrl(): Promise<string> {
  const socketUrl = await resolveSiblingWsUrl({}, WORKER_SCREENS_PATH, { stripGatewayCredential: true })
  const url = new URL(socketUrl)

  url.protocol = url.protocol === 'wss:' ? 'https:' : 'http:'

  return url.toString()
}

/**
 * Open the worker-screens page in the system browser.
 *
 * Throws when this window has no Desktop bridge to open one — the caller reports it, because a
 * silently dead menu item is worse than an error that says why. The IPC call is awaited too: the
 * bridge answers a Promise, and a refused open must reach the caller instead of resolving with a
 * URL for a window that never appeared.
 */
export async function openWorkerScreens(): Promise<string> {
  const url = await workerScreensUrl()
  const open = desktopBridge()?.openExternal

  if (!open) {
    throw new Error('Hermes Desktop cannot open an external page from this window')
  }

  await open(url)

  return url
}
