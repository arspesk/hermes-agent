import { describe, expect, it, vi } from 'vitest'


import { badgeKind, readControlFrame, routeControlFrames } from './screen-control'

describe('the bridge control channel', () => {
  it('reads the JSON frames the bridge sends beside the RFB bytes', () => {
    expect(readControlFrame('{"op":"input_capability","input":false,"reason":"pending"}')).toEqual({
      op: 'input_capability',
      input: false,
      reason: 'pending'
    })
    expect(readControlFrame('not json at all')).toBeNull()
    expect(readControlFrame('[]')).toBeNull()
    expect(readControlFrame('{"no":"op"}')).toBeNull()
  })

  it('keeps text frames away from noVNC and passes binary frames through untouched', () => {
    const toNoVnc = vi.fn()
    const socket: { onmessage: ((event: MessageEvent) => void) | null } = { onmessage: toNoVnc }
    const onControl = vi.fn()

    routeControlFrames(socket, onControl)

    socket.onmessage?.({ data: '{"op":"host_state","locked":false,"virtual_login":true}' } as MessageEvent)
    const binary = new ArrayBuffer(4)
    socket.onmessage?.({ data: binary } as MessageEvent)

    expect(onControl).toHaveBeenCalledWith({ op: 'host_state', locked: false, virtual_login: true })
    expect(toNoVnc).toHaveBeenCalledTimes(1)
    expect(toNoVnc.mock.calls[0][0].data).toBe(binary)
  })

  it('swallows a text frame noVNC could not survive', () => {
    const toNoVnc = vi.fn()
    const socket: { onmessage: ((event: MessageEvent) => void) | null } = { onmessage: toNoVnc }
    const onControl = vi.fn()

    routeControlFrames(socket, onControl)
    socket.onmessage?.({ data: 'garbage' } as MessageEvent)

    // noVNC would read these bytes as an RFB message; both sides must ignore them instead.
    expect(onControl).not.toHaveBeenCalled()
    expect(toNoVnc).not.toHaveBeenCalled()
  })
})

describe('what the pane may claim', () => {
  it('claims control only when the lease and the connection agree', () => {
    expect(badgeKind(true, true, false)).toBe('you')
    expect(badgeKind(true, false, false)).toBe('viewOnly')
    expect(badgeKind(false, true, true)).toBe('other')
    expect(badgeKind(false, true, false)).toBe('agent')
    // Someone else's turn is still "another viewer" even when this connection also cannot type.
    expect(badgeKind(false, false, true)).toBe('other')
  })
})
