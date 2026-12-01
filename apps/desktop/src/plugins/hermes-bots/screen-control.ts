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

/**
 * The pane's own control frame: stop or resume the picture without dropping the connection.
 *
 * The bridge answers it by pausing the pipeline — no upstream FramebufferUpdateRequest, no encode,
 * no send — while keeping the socket and the lease. Resume asks upstream for a whole frame, because
 * the screen moved while nobody was watching. Sent on `visibilitychange`, so a pane in a background
 * tab or a minimised window costs the Mini nothing.
 */
export function pauseFrame(paused: boolean): string {
  return JSON.stringify({ op: 'pause', paused })
}

/** What the pane does with one bridge control frame. */
export type ControlEffects = {
  input: (next: { input: boolean; reason: string | null }) => void
  /** The bridge saw this console's login window become the console (host-wide). */
  virtualLogin: () => void
  /** ...and it proved it was THIS viewer's own connection. */
  consoleTookOver: () => void
  /**
   * The bridge re-encodes this connection, so the two text capabilities exist here: `pause`
   * (stop the picture while the pane is hidden) and `flowControl` (acknowledge each frame).
   * A raw/passthrough route never sends this frame; sending either message there is a protocol
   * error (close 1003), so the pane must not speak before it is told it may.
   */
  capabilities: (next: { pause: boolean; flowControl: boolean }) => void
}

/**
 * Apply one bridge control frame — the same allowlist the pane has always honoured, out of the
 * component so every branch is one line and the latch rules stay in one place:
 *
 * * `input_capability` is this connection's own answer; it replaces the previous one.
 * * `host_state.virtual_login` is HOST-GLOBAL, so a positive answer only ever LATCHES the hint: a
 *   later false or unknown poll proves nothing about this connection and must not retract it.
 * * `host_session.console` is a claim about this attach (the bridge checked sole membership), so it
 *   answers the hint instead.
 * * `capabilities` is what the bridge will accept from this connection at all.
 */
export function applyControlFrame(payload: Record<string, unknown>, effects: ControlEffects): void {
  if (payload.op === 'input_capability') {
    effects.input({
      input: payload.input !== false,
      reason: typeof payload.reason === 'string' ? payload.reason : null
    })

    return
  }

  if (payload.op === 'capabilities') {
    effects.capabilities({
      pause: payload.pause === true,
      flowControl: payload.flow_control === true
    })

    return
  }

  if (payload.op === 'host_state' && payload.virtual_login === true) {
    effects.virtualLogin()

    return
  }

  if (payload.op === 'host_session' && payload.console === true) {
    effects.consoleTookOver()
  }
}

/**
 * The pane's delivery acknowledgement: one text frame per binary frame the socket received.
 *
 * The bridge allows at most `MAX_FRAMES_IN_FLIGHT` unacknowledged frames once it has seen one of
 * these, which is what bounds how old a picture can be when it reaches the canvas: an ASGI send
 * completes when the bytes enter the transport, not when the browser reads them, so without this
 * a slow reader could be handed seconds of stale frames. Only sent after the `capabilities` frame
 * advertised `flow_control`.
 */
export function frameAckFrame(): string {
  return JSON.stringify({ op: 'frame_ack' })
}

/**
 * Watch the document's visibility for one attach and tell the bridge each time it changes.
 *
 * Returns the teardown for that attach. The socket is dialled before the pane can speak on it, so
 * the first answer is sent on `open`; an already-open socket gets it immediately. A pane that opens
 * in a background tab is paused from its first frame.
 *
 * Arm this ONLY after the bridge's `capabilities` frame said `pause: true`. A raw/passthrough
 * route (Xvnc, another VNC endpoint) rejects text frames with close 1003 `RFB is binary`, and an
 * ordinary raw viewer that was sent this message before paint disconnected exactly that way.
 */
export function routeVisibility(
  socket: {
    readyState: number
    send: (data: string) => void
    addEventListener: (type: string, handler: () => void) => void
    removeEventListener: (type: string, handler: () => void) => void
  },
  doc: {
    hidden?: boolean
    addEventListener: (type: string, handler: () => void) => void
    removeEventListener: (type: string, handler: () => void) => void
  } = document
): () => void {
  const announce = () => {
    if (socket.readyState === 1 /* WebSocket.OPEN */) {
      socket.send(pauseFrame(doc.hidden === true))
    }
  }

  socket.addEventListener('open', announce)
  doc.addEventListener('visibilitychange', announce)
  announce()

  return () => {
    socket.removeEventListener('open', announce)
    doc.removeEventListener('visibilitychange', announce)
  }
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
 * stream. The bridge's control frames (`input_capability`, `host_state`, `host_session`,
 * `capabilities`) are text, so the pane reads them itself. noVNC binds `onmessage` synchronously
 * inside the RFB constructor, so wrapping it immediately afterwards keeps every text frame out of
 * noVNC while binary frames flow into it untouched.
 *
 * `onBinary` (optional) sees each binary frame the socket received before noVNC does — that is
 * where the pane counts the frames it must acknowledge for the bridge's freshness bound.
 */
export function routeControlFrames(
  socket: { onmessage: ((event: MessageEvent) => void) | null },
  onControl: (payload: Record<string, unknown>) => void,
  onBinary?: () => void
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

    onBinary?.()
    inner?.call(socket, event)
  }
}
