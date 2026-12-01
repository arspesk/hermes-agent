/**
 * The bridge's out-of-band control channel, and what the pane may claim.
 *
 * Kept free of React and of the plugin SDK: this is wire decoding plus one decision, and both are
 * unit-tested on their own (the pane itself needs a whole mock host to render).
 */

/** What the control badge may claim. "You are in control" needs the lease AND a live input path. */
export type BadgeKind = 'you' | 'viewOnly' | 'other' | 'agent'

export function badgeKind(iHold: boolean, inputAvailable: boolean, humanOther: boolean): BadgeKind {
  if (iHold) {
    return inputAvailable ? 'you' : 'viewOnly'
  }

  return humanOther ? 'other' : 'agent'
}

/** Parse one out-of-band text frame from the bridge; null when it is not one of ours. */
export function readControlFrame(text: string): Record<string, unknown> | null {
  let parsed: unknown

  try {
    parsed = JSON.parse(text)
  } catch {
    return null
  }

  if (!parsed || typeof parsed !== 'object') {
    return null
  }

  const record = parsed as Record<string, unknown>

  return typeof record.op === 'string' ? record : null
}

/**
 * Route the bridge's out-of-band text frames away from noVNC.
 *
 * noVNC owns the socket: its `Websock` feeds EVERY message through `new Uint8Array(event.data)`,
 * so a text frame becomes a run of zero bytes inside its RFB parser and desynchronises the
 * stream. The bridge's control frames (`input_capability`, `host_state`, `host_session`) are
 * text, so the pane reads them itself. noVNC binds `onmessage` synchronously inside the RFB constructor, so
 * wrapping it immediately afterwards keeps every text frame out of noVNC while binary frames
 * flow into it untouched.
 */
export function routeControlFrames(
  socket: { onmessage: ((event: MessageEvent) => void) | null },
  onControl: (payload: Record<string, unknown>) => void
): void {
  const inner = socket.onmessage

  socket.onmessage = (event: MessageEvent) => {
    if (typeof event.data === 'string') {
      const payload = readControlFrame(event.data)

      if (payload) {
        onControl(payload)
      }

      return
    }

    inner?.call(socket, event)
  }
}
