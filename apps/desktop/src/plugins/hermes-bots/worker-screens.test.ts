import { beforeEach, describe, expect, it, vi } from 'vitest'

const { resolveSiblingWsUrl } = vi.hoisted(() => ({ resolveSiblingWsUrl: vi.fn() }))

vi.mock('@hermes/plugin-sdk', () => ({ resolveSiblingWsUrl }))

import { openWorkerScreens, workerScreensUrl } from './worker-screens'

beforeEach(() => {
  resolveSiblingWsUrl.mockReset()
})

describe('the worker-screens entry', () => {
  it('opens the gateway page on the origin this Desktop already talks to', async () => {
    resolveSiblingWsUrl.mockResolvedValue('ws://127.0.0.1:9119/worker-screens')

    await expect(workerScreensUrl()).resolves.toBe('http://127.0.0.1:9119/worker-screens')
    expect(resolveSiblingWsUrl).toHaveBeenCalledWith({}, '/worker-screens', {
      stripGatewayCredential: true
    })
  })

  it('keeps TLS on a tailnet gateway', async () => {
    resolveSiblingWsUrl.mockResolvedValue('wss://mini.tail1234.ts.net/worker-screens')

    await expect(workerScreensUrl()).resolves.toBe('https://mini.tail1234.ts.net/worker-screens')
  })

  it('hands the page to the system browser', async () => {
    resolveSiblingWsUrl.mockResolvedValue('ws://127.0.0.1:9119/worker-screens')
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })

    await expect(openWorkerScreens()).resolves.toBe('http://127.0.0.1:9119/worker-screens')
    expect(openExternal).toHaveBeenCalledWith('http://127.0.0.1:9119/worker-screens')

    vi.unstubAllGlobals()
  })

  it('says why it could not open, instead of doing nothing', async () => {
    resolveSiblingWsUrl.mockResolvedValue('ws://127.0.0.1:9119/worker-screens')
    vi.stubGlobal('hermesDesktop', undefined)

    await expect(openWorkerScreens()).rejects.toThrow(/cannot open an external page/)

    vi.unstubAllGlobals()
  })

  it('propagates a refused open instead of claiming it opened', async () => {
    resolveSiblingWsUrl.mockResolvedValue('ws://127.0.0.1:9119/worker-screens')
    const openExternal = vi.fn().mockRejectedValue(new Error('no handler registered'))
    vi.stubGlobal('hermesDesktop', { openExternal })

    // The IPC leg is a Promise: a rejected open must reach the caller, or the palette's error
    // handler never sees it and the menu item looks like it worked.
    await expect(openWorkerScreens()).rejects.toThrow(/no handler registered/)
    expect(openExternal).toHaveBeenCalledWith('http://127.0.0.1:9119/worker-screens')

    vi.unstubAllGlobals()
  })
})
