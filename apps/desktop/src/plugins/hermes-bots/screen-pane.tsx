/**
 * Bot Screen pane — live view of a bot's headless desktop with Take over / Hand back.
 *
 * State authority: the BACKEND owns runtime + lease (`display.status`, pushed
 * as `display.lease` events); this pane paints a cache of it. The RFB stream
 * is a sibling WebSocket handed to noVNC's RFB; `viewOnly` here is UX only —
 * the gateway drops input from anyone but the lease holder.
 *
 * Every attach spends a single-use ticket, so a lease flip that the bridge
 * answers with close 4000 (`control-taken`) re-attaches in watch mode on a
 * fresh ticket under a brief caption; a bridge that keeps evicting fresh
 * attaches is bounded to a few rapid retries before the error state.
 */

import { Button, Codicon, EmptyState, GlyphSpinner, host, Tip, useValue } from '@hermes/plugin-sdk'
import type { RpcEvent } from '@hermes/plugin-sdk'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useBots } from './i18n'
import {
  type DisplayLease,
  type DisplayObserveResult,
  displayRequest,
  type DisplayStatus,
  isDisplayUnavailable,
  isEventForBotScreen,
  isManagedBackend,
  leaseHeldBy,
  resolveScreenWsUrl,
  retainBotScreen,
  viewerHash
} from './screen-connection'
import { applyControlFrame, badgeKind, frameAckFrame, routeControlFrames, routeVisibility } from './screen-control'
import { ImageSwitchCard } from './screen-image-switch'
import { ScreenNotInstalled } from './screen-install'
import {
  $screenState,
  beginScreenStatusRequest,
  hostDisplayView,
  screenStateFor,
  setScreenLease,
  setScreenStatus,
  setScreenUnavailable,
  setScreenViewer
} from './screen-state'
import type { RosterRow } from './types'

type RfbLike = {
  viewOnly: boolean
  scaleViewport: boolean
  resizeSession: boolean
  focusOnClick: boolean
  background: string
  qualityLevel: number
  showDotCursor: boolean
  addEventListener: (type: string, handler: (event: { detail?: { clean?: boolean; reason?: string } }) => void) => void
  disconnect: () => void
  focus: () => void
  clipboardPasteFrom: (text: string) => void
}

type ConnState = 'idle' | 'attaching' | 'live' | 'error'

/** What the bridge says about this connection's input, per connection (`input_capability`). */
type InputCapability = { input: boolean; reason: string | null }

/** Bridge close code when another viewer took the lease (mirrors tui_gateway display bridge). */
const CLOSE_CONTROL_TAKEN = 4000
/** Evictions arriving this soon after dialing count toward the loop budget; slower ones reset it. */
const EVICTION_LOOP_WINDOW_MS = 10_000
const MAX_RAPID_EVICTIONS = 3
/** Mirrors tools/bot_desktop/rfb_filter.py's _MAX_CUT_TEXT: the bridge closes the display
 *  socket on any ClientCutText over this, so an oversized paste must never reach the client. */
const MAX_PASTE_CUT_TEXT = 256 * 1024

async function loadRfb(): Promise<
  new (target: HTMLElement, socket: WebSocket, options?: Record<string, unknown>) => RfbLike
> {
  const mod = (await import('@novnc/novnc')) as unknown as { default: new (...args: never[]) => RfbLike }

  return mod.default as unknown as new (
    target: HTMLElement,
    socket: WebSocket,
    options?: Record<string, unknown>
  ) => RfbLike
}

/** One physical display of this Mac's console (gateway `display.status` -> host_display.displays). */
type ScreenDisplay = { id: number; name: string; main?: boolean; width?: number; height?: number }

/** The picker remembers the last display per bot; the bridge receives it as `?display=<id>`. */
const DISPLAY_STORAGE_PREFIX = 'hermes.screen.display.'

function storedDisplayId(bot: RosterRow): number | null {
  try {
    const raw = globalThis.localStorage?.getItem(DISPLAY_STORAGE_PREFIX + bot.name)

    if (raw === null || raw === undefined) {
      return null
    }

    const parsed = Number(raw)

    return Number.isFinite(parsed) ? parsed : null
  } catch {
    return null
  }
}

function rememberDisplayId(bot: RosterRow, id: number | null): void {
  try {
    if (id === null) {
      globalThis.localStorage?.removeItem(DISPLAY_STORAGE_PREFIX + bot.name)
    } else {
      globalThis.localStorage?.setItem(DISPLAY_STORAGE_PREFIX + bot.name, String(id))
    }
  } catch {
    // Private mode / disabled storage: the choice just does not survive a reload.
  }
}

/** The viewer hashes its lease id with crypto.subtle and noVNC needs a secure context: over plain
 *  HTTP from another machine there is neither, so the pane says why instead of a stream. */
function ScreenNeedsHttps({ label }: { label: string }) {
  return globalThis.crypto?.subtle ? null : (
    <div className="absolute inset-0 grid place-items-center p-6 text-center text-xs text-white/70">{label}</div>
  )
}

export function BotScreenPane({ bot }: { bot: RosterRow }) {
  const t = useBots()
  const screen = useValue($screenState)
  const state = screenStateFor(screen, bot)
  const status = state?.status ?? null
  const lease = state?.lease ?? status?.lease ?? null
  // The server mints this window's viewer id per attach (`display.observe`); the lease
  // names its holder by hash, so a reload can never inherit a stale holder's authority.
  const viewer = state?.viewer ?? null
  const iHold = leaseHeldBy(lease, viewer)
  // macOS host display: which physical display this pane streams (null = the bridge's default).
  const displays: ScreenDisplay[] = (status?.host_display?.displays ?? []) as ScreenDisplay[]
  const [displayId, setDisplayId] = useState<number | null>(() => storedDisplayId(bot))

  const canvasHost = useRef<HTMLDivElement | null>(null)
  const rfb = useRef<RfbLike | null>(null)
  const socket = useRef<WebSocket | null>(null)
  // Pins the bot's pooled gateway socket for the attach lifetime so display.lease
  // events keep arriving for an inactive registry-routed bot.
  const retention = useRef<(() => void) | null>(null)
  // Removes the current attach's `paste` listener; torn down on every detach so a stale
  // one never outlives its RFB client.
  const pasteCleanup = useRef<(() => void) | null>(null)
  // Removes the current attach's `visibilitychange` listener (see the load budget below).
  const visibilityCleanup = useRef<(() => void) | null>(null)
  const [conn, setConn] = useState<ConnState>('idle')
  const [error, setError] = useState<null | string>(null)
  const [busy, setBusy] = useState(false)
  // Caption after a 4000 eviction; cleared once the watch-mode re-attach paints live frames.
  const [evicted, setEvicted] = useState(false)
  // The bridge's per-connection answers, both delivered as text frames beside the RFB bytes:
  // whether THIS connection can forward input at all (and why not), and what the console is doing.
  const [input, setInput] = useState<InputCapability | null>(null)
  // The login hint is latched per ATTACH, not mirrored from the host. `host_state.virtual_login` is
  // HOST-GLOBAL — another viewer can be the one in a login window — so a positive answer is the
  // only thing that frame may do here: a later `false` or unknown poll alone never dismisses a
  // banner this attach already showed (#913). Only `host_session` from THIS attach's bridge (the
  // gateway saw the host edge while this was the only viewer, so no virtual login session exists
  // anywhere) or the reader's dismiss hides it. A genuinely new connection starts neutral.
  const [sawVirtualLogin, setSawVirtualLogin] = useState(false)
  const [consoleTookOver, setConsoleTookOver] = useState(false)
  const [loginBannerDismissed, setLoginBannerDismissed] = useState(false)
  const attachGeneration = useRef(0)
  const dialedAt = useRef(0)
  const rapidEvictions = useRef(0)

  const refresh = useCallback(async () => {
    // A reply that a newer request, a start result or a pushed event overtook is dropped by
    // the store; otherwise a slow `running: true` from before a stop repaints a dead screen.
    const request = beginScreenStatusRequest(bot)

    try {
      const next = await displayRequest<DisplayStatus>(bot, 'display.status')
      setScreenStatus(bot, next, request)
      setError(null)
    } catch (err) {
      if (isDisplayUnavailable(err)) {
        setScreenUnavailable(bot)
      }

      setError(err instanceof Error ? err.message : String(err))
    }
  }, [bot])

  useEffect(() => {
    void refresh()

    const offLease = host.onEvent('display.lease', (event: RpcEvent) => {
      const payload = event.payload as { lease?: DisplayLease } | undefined

      if (payload?.lease && isEventForBotScreen(bot, event, status?.profile_key)) {
        setScreenLease(bot, payload.lease)
      }
    })

    // A start/stop made outside this window (CLI, gateway auto-start, another Desktop) is
    // pushed by the serve-side runtime watcher. A stopped pane with no sibling portal or
    // hero mounted for this bot has no other way to learn of it.
    const offStatus = host.onEvent('display.status', (event: RpcEvent) => {
      const payload = event.payload as DisplayStatus | undefined

      if (payload?.profile_key && isEventForBotScreen(bot, event, status?.profile_key)) {
        setScreenStatus(bot, payload)
      }
    })

    return () => {
      offLease()
      offStatus()
    }
  }, [bot, refresh, status?.profile_key])

  const detach = useCallback((handBack = false) => {
    attachGeneration.current += 1

    // noVNC closes without a status. Intentional pane closure must send 1000
    // first; reconnect teardown must keep the human lease instead.
    if (handBack) {
      socket.current?.close(1000)
    }

    rfb.current?.disconnect()
    rfb.current = null
    socket.current?.close()
    socket.current = null
    retention.current?.()
    retention.current = null
    pasteCleanup.current?.()
    pasteCleanup.current = null
    visibilityCleanup.current?.()
    visibilityCleanup.current = null
  }, [])

  const attach = useCallback(
    async (auto = false, displayOverride?: number | null) => {
      if (!canvasHost.current) {
        return
      }

      if (!auto) {
        rapidEvictions.current = 0
      }

      detach()

      // The viewer hashes its lease id with crypto.subtle, and noVNC needs a secure context too.
      // A Webapp opened over plain HTTP from another machine has neither: never ask the bot for a
      // viewer there (the pane says why) instead of failing on a missing digest afterwards.
      if (!globalThis.crypto?.subtle) {
        setConn('error')

        return
      }

      const generation = attachGeneration.current
      setConn('attaching')
      setError(null)
      // Whatever the last connection negotiated does not describe this one.
      setInput(null)
      // Nor does its console session: a new socket has no switch evidence of its own yet, so the
      // latch and the reader's dismissal belong to the old attach and start over here.
      setSawVirtualLogin(false)
      setConsoleTookOver(false)
      setLoginBannerDismissed(false)

      try {
        // Load the client BEFORE dialing: noVNC's Websock installs its own `onopen`, so a socket that
        // opened while the dynamic import was still in flight never hands it the open event.
        const Rfb = await loadRfb()
        const retain = await retainBotScreen(bot)

        if (generation !== attachGeneration.current) {
          retain()

          return
        }

        retention.current = retain
        // Re-present the id this window already minted: a reconnect (network blip, 4000 eviction, Reconnect
        // button) must keep the human's lease bound to THIS pane, or the new stream is watch-only and the
        // old lease can only be cleared by force. The server honours a minted id only on the connection
        // that minted it; a foreign or stale id is silently replaced.
        const priorViewer = screenStateFor($screenState.get(), bot)?.viewer?.id

        const observe = await displayRequest<DisplayObserveResult>(
          bot,
          'display.observe',
          priorViewer ? { viewer_id: priorViewer } : {}
        )

        const minted = { id: observe.viewer_id, hash: await viewerHash(observe.viewer_id) }
        setScreenStatus(bot, observe)
        const url = await resolveScreenWsUrl(
          bot,
          observe.ticket,
          displayOverride === undefined ? displayId : displayOverride
        )

        if (generation !== attachGeneration.current || !canvasHost.current) {
          return
        }

        setScreenViewer(bot, minted)
        dialedAt.current = Date.now()
        const ws = new WebSocket(url)
        ws.binaryType = 'arraybuffer'
        socket.current = ws
        // noVNC 1.7's `disconnect` detail carries only {clean}; the bridge's verdict lives in
        // the raw close frame (4000 = control-taken). Listen here, before RFB installs its
        // own `onclose`, so the code is known by the time the disconnect event fires.
        let closeCode = 0
        ws.addEventListener('close', event => {
          closeCode = event.code
        })
        const client = new Rfb(canvasHost.current, ws, { shared: true })
        client.scaleViewport = true
        client.resizeSession = false
        client.focusOnClick = true
        client.background = 'transparent'
        client.qualityLevel = 7
        // Belt and braces for the pointer: the bridge mints a cursor shape (upstream carries Raw +
        // CopyRect only), and this dot still shows a pointer when a viewer format cannot carry it.
        client.showDotCursor = true
        // A fresh connection has no capability yet, so only the lease decides here; the first
        // `input_capability` frame corrects it through the effect below.
        client.viewOnly = !leaseHeldBy(observe.lease, minted)
        // The bridge speaks JSON beside the RFB bytes. noVNC would read a text frame as a run of
        // zero bytes, so the pane claims them first (it binds its own handler in the constructor).
        // The two text messages this pane may send (pause, frame_ack) are armed by the bridge's
        // `capabilities` frame below: a raw/passthrough route answers text with close 1003, so
        // before that frame arrives the pane stays binary-only, exactly like a plain VNC client.
        let pauseArmed = false
        let flowControl = false
        routeControlFrames(
          ws,
          payload => {
            if (generation !== attachGeneration.current) {
              return  // a frame from an attach the pane has already replaced
            }

            applyControlFrame(payload, {
              input: setInput,
              virtualLogin: () => setSawVirtualLogin(true),
              consoleTookOver: () => setConsoleTookOver(true),
              capabilities: next => {
                flowControl = next.flowControl

                if (next.pause && !pauseArmed) {
                  pauseArmed = true
                  // Load budget: a hidden pane tells the bridge to stop the picture. Armed only
                  // now, because the bridge just confirmed it re-encodes this connection and
                  // accepts the message; sent immediately so a pane opened hidden pauses at once.
                  visibilityCleanup.current = routeVisibility(ws)
                }
              }
            })
          },
          () => {
            // One ack per binary frame the socket received: the bridge's delivery credit stops at
            // MAX_FRAMES_IN_FLIGHT unacknowledged frames, which is what keeps a slow reader from
            // being handed seconds of stale picture.
            if (flowControl && ws.readyState === 1 /* WebSocket.OPEN */) {
              ws.send(frameAckFrame())
            }
          }
        )
        client.addEventListener('connect', () => {
          if (generation === attachGeneration.current) {
            setConn('live')
            setEvicted(false)
          }
        })
        client.addEventListener('disconnect', event => {
          // noVNC logs "Tried changing state of a disconnected RFB object" if we later call
          // disconnect() on a client that already closed itself (eviction, stream loss).
          if (rfb.current === client) {
            rfb.current = null
          }

          if (generation !== attachGeneration.current) {
            return
          }

          const reason = event.detail?.reason ?? ''

          if (closeCode === CLOSE_CONTROL_TAKEN || reason.includes('control-taken')) {
            // Evicted: the socket is dead, so the frozen frame must not stay up. Going idle
            // re-attaches in watch mode on a fresh ticket; a bridge that evicts every fresh
            // attach within the window is bounded, then lands in the error state + Reconnect.
            rapidEvictions.current =
              Date.now() - dialedAt.current < EVICTION_LOOP_WINDOW_MS ? rapidEvictions.current + 1 : 1

            if (rapidEvictions.current > MAX_RAPID_EVICTIONS) {
              setEvicted(false)
              setConn('error')
              setError(t.screen.controlTaken)
            } else {
              setEvicted(true)
              setConn('idle')
            }
          } else if (event.detail?.clean) {
            setConn('idle')
          } else {
            setConn('error')
            setError(reason || t.screen.streamLost)
          }

          void refresh()
        })
        rfb.current = client
        // Load budget: a hidden pane tells the bridge to stop the picture — but only once the
        // bridge's `capabilities` frame has confirmed this connection accepts the message (armed
        // in the control handler above). Until then the pane is a plain binary RFB client.
        // Explicit user paste only: a native `paste` event on the canvas (never polling, never
        // logged) forwarded as noVNC ClientCutText. `viewOnly` is read live off `client`, so a
        // paste after control changes hands mid-session is silently dropped, same as the gateway's
        // own lease-gated RFB filter would drop it.
        const pasteTarget = canvasHost.current

        const handlePaste = (event: ClipboardEvent) => {
          if (client.viewOnly) {
            return
          }

          const text = event.clipboardData?.getData('text')

          if (text && text.length <= MAX_PASTE_CUT_TEXT) {
            event.preventDefault()
            client.clipboardPasteFrom(text)
          }
        }

        pasteTarget.addEventListener('paste', handlePaste)
        pasteCleanup.current = () => pasteTarget.removeEventListener('paste', handlePaste)
      } catch (err) {
        if (generation === attachGeneration.current) {
          setConn('error')
          setError(err instanceof Error ? err.message : String(err))
        }
      }
    },
    [bot, detach, displayId, refresh, t.screen.controlTaken, t.screen.streamLost]
  )

  // Default to the main display until the user picks one; a display that disappeared (unplugged)
  // falls back to main instead of leaving the picker on a dead id.
  useEffect(() => {
    if (!displays.length) {
      return
    }

    if (displayId !== null && displays.some(display => display.id === displayId)) {
      return
    }

    const next = displays.find(display => display.main)?.id ?? displays[0].id
    setDisplayId(next)
    rememberDisplayId(bot, next)
  }, [bot, displayId, displays])

  // Visibility is not lifecycle: the stream stays attached while the pane is
  // hidden; only unmount tears it down (and hands control back server-side).
  useEffect(() => () => detach(true), [detach])

  useEffect(() => {
    if (status?.running && conn === 'idle') {
      void attach(true)
    }
  }, [attach, conn, status?.running])

  useEffect(() => {
    if (rfb.current) {
      // Two separate questions: the LEASE decides who may type, the CONNECTION decides whether
      // typing can reach the screen at all. Both must hold.
      const canType = iHold && input?.input !== false

      rfb.current.viewOnly = !canType

      if (canType) {
        rfb.current.focus()
      }
    }
  }, [iHold, input])

  const start = useCallback(async () => {
    setBusy(true)

    try {
      const next = await displayRequest<DisplayStatus>(bot, 'display.start')
      setScreenStatus(bot, next)
      setConn('idle')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [bot])

  // The pending default-image switch: both answers pin an image server-side, so the card
  // disappears after either; approve leaves the container to be recreated on next terminal use.
  const decideImageSwitch = useCallback(
    async (approve: boolean) => {
      setBusy(true)

      try {
        const next = await displayRequest<DisplayStatus>(bot, 'display.switchSandboxImage', { approve })
        setScreenStatus(bot, next)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setBusy(false)
      }
    },
    [bot]
  )

  const pickDisplay = useCallback(
    (next: number) => {
      setDisplayId(next)
      rememberDisplayId(bot, next)

      if (conn === 'live' || conn === 'attaching') {
        void attach(false, next)  // re-attach streams the same console, cropped to the chosen display
      }
    },
    [attach, bot, conn]
  )

  const takeOver = useCallback(async () => {
    // The button is disabled without a viewer; the guard keeps a keyboard-activated
    // stale closure from sending an empty viewer_id the server rejects.
    if (!viewer) {
      return
    }

    setBusy(true)

    try {
      const result = await displayRequest<{ lease: DisplayLease }>(bot, 'display.lease.acquire', {
        viewer_id: viewer.id,
        // This button is the explicit "take over": on the Mac's single console it is what may replace a human holder.
        takeover: true
      })

      setScreenLease(bot, result.lease)

      if (conn !== 'live') {
        void attach()
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }, [attach, bot, conn, viewer])

  // `force` is the escape hatch for a lease this window no longer owns (a reload
  // minted a fresh viewer id; the old one still holds): the server refuses a
  // plain release from anyone but the holder.
  const handBack = useCallback(
    async (force = false) => {
      setBusy(true)

      try {
        const params = force ? { force: true } : { viewer_id: viewer?.id }
        const result = await displayRequest<{ lease: DisplayLease }>(bot, 'display.lease.release', params)
        setScreenLease(bot, result.lease)
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        setBusy(false)
      }
    },
    [bot, viewer?.id]
  )

  if (state?.unavailable) {
    // A managed (Hermes Cloud) backend cannot be self-updated: its release is the platform's
    // choice, so say Screen has not reached it yet instead of an update instruction (#120852).
    const description = isManagedBackend(bot) ? t.screen.portalUnavailableManaged : t.screen.portalUnavailable

    return <EmptyState description={description} title={t.screen.unavailableTitle} />
  }

  if (status && !status.supported) {
    return <EmptyState description={t.screen.unsupportedBody} title={t.screen.unsupportedTitle} />
  }

  if (status && !status.installed) {
    return <ScreenNotInstalled bot={bot} onInstalled={next => setScreenStatus(bot, next)} status={status} />
  }

  // macOS: the real console of this Mac. Nothing to install or start, so no Start/Install is offered.
  const hostView = hostDisplayView(status)

  if (hostView && hostView.kind !== 'live') {
    const notConfigured = hostView.kind === 'not-configured'
    const body = notConfigured ? t.screen.hostNotConfiguredBody(hostView.passwordEnv) : t.screen.hostUnreachableBody
    // A config problem (a malformed password alias, a refused endpoint) is the reason, not "Screen Sharing is off".
    const description = hostView.error ? `${body} (${hostView.error})` : body

    return (
      <EmptyState
        description={description}
        title={notConfigured ? t.screen.hostNotConfiguredTitle : t.screen.hostUnreachableTitle}
      />
    )
  }

  if (status && !status.running && status.image_switch) {
    // Both answers pin an image server-side, so the card disappears after either.
    return (
      <ImageSwitchCard
        busy={busy}
        error={error}
        onDecide={approve => void decideImageSwitch(approve)}
        sw={status.image_switch}
        t={t}
      />
    )
  }

  if (status && !status.running) {
    return (
      <div className="grid min-h-48 place-items-center p-6 text-center">
        <div className="flex flex-col items-center gap-2">
          <div className="text-sm font-medium">{t.screen.stoppedTitle}</div>
          <div className="text-xs text-muted-foreground">{status.blocker ?? t.screen.stoppedBody}</div>
          <Button disabled={busy || Boolean(status.blocker)} onClick={() => void start()} size="sm">
            {busy ? <GlyphSpinner /> : <Codicon name="play" />}
            {t.screen.start}
          </Button>
          {error ? <div className="text-xs text-red-500">{error}</div> : null}
        </div>
      </div>
    )
  }

  const humanOther = lease?.holder === 'human' && !iHold
  // The lease grants control; the bridge says whether this CONNECTION can carry input at all.
  const inputAvailable = input === null || input.input
  const badge = badgeKind(iHold, inputAvailable, humanOther)
  const viewOnlyReason =
    input?.reason === 'pending' ? t.screen.viewOnlyNegotiating : t.screen.viewOnlyHostDisplay

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-2 border-b px-3 py-1.5 text-xs">
        <Codicon name="device-desktop" />
        <span className="font-medium">{t.screen.title}</span>
        {status?.display ? (
          <span className="text-muted-foreground">
            {status.display} · {status.geometry}
          </span>
        ) : null}
        {status?.placement?.startsWith('terminal:') ? (
          // Where the desktop lives matters for what a takeover can reach: inside the terminal's sandbox,
          // not on the gateway host.
          <span className="rounded bg-(--ui-bg-tertiary) px-1.5 py-0.5 text-muted-foreground">
            {t.screen.placementSandbox(status.placement.slice('terminal:'.length))}
          </span>
        ) : null}
        {hostView ? (
          <span className="rounded bg-(--ui-bg-tertiary) px-1.5 py-0.5 text-muted-foreground">
            {t.screen.hostRealConsole}
          </span>
        ) : null}
        {hostView?.kind === 'live' && displays.length > 1 ? (
          // macOS x2 displays: Screen Sharing merges every display into one framebuffer; the
          // bridge crops the one picked here and speaks Tight/JPEG instead of ZRLE.
          <label className="flex items-center gap-1 text-muted-foreground" title={t.screen.displayPickerHint}>
            <Codicon name="device-desktop" />
            <select
              aria-label={t.screen.displayPicker}
              className="rounded bg-(--ui-bg-tertiary) px-1.5 py-0.5 text-xs"
              disabled={conn === 'attaching'}
              onChange={event => pickDisplay(Number(event.target.value))}
              value={displayId ?? ''}
            >
              {displays.map(display => (
                <option key={display.id} value={display.id}>
                  {display.name}
                  {display.main ? ` · ${t.screen.displayMain}` : ''}
                </option>
              ))}
            </select>
          </label>
        ) : null}
        {hostView?.kind === 'live' && hostView.locked ? (
          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-600 dark:text-amber-400">
            <Codicon name="lock" /> {t.screen.hostLockedNote}
          </span>
        ) : null}
        <span className="grow" />
        {lease?.holder === 'human' && lease.reason ? (
          // Why control was taken stays readable while the human acts.
          <span
            className="max-w-[40%] truncate rounded bg-amber-500/15 px-2 py-0.5 text-amber-600 dark:text-amber-400"
            title={lease.reason}
          >
            <Codicon name="bell" /> {lease.reason}
          </span>
        ) : null}
        {badge === 'you' ? (
          <span className="rounded bg-red-500/15 px-2 py-0.5 font-medium text-red-600 dark:text-red-400">
            {t.screen.youControl}
          </span>
        ) : badge === 'viewOnly' ? (
          // Holding the lease is not the same as being able to type: this connection cannot carry
          // input at all, so say so instead of claiming control the bridge will drop.
          <span className="rounded bg-muted px-2 py-0.5 text-muted-foreground" title={viewOnlyReason}>
            {t.screen.viewOnly} — {viewOnlyReason}
          </span>
        ) : badge === 'other' ? (
          <span className="rounded bg-muted px-2 py-0.5 text-muted-foreground">{t.screen.otherControls}</span>
        ) : (
          <span className="rounded bg-muted px-2 py-0.5 text-muted-foreground">{t.screen.agentControls}</span>
        )}
        {iHold ? (
          <Button disabled={busy} onClick={() => void handBack()} size="sm" variant="secondary">
            <Codicon name="debug-continue" /> {t.screen.handBack}
          </Button>
        ) : (
          <>
            {humanOther ? (
              <Tip label={t.screen.handBackForceHint}>
                <Button disabled={busy} onClick={() => void handBack(true)} size="sm" variant="secondary">
                  <Codicon name="debug-continue" /> {t.screen.handBackForce}
                </Button>
              </Tip>
            ) : null}
            {/* The lease is granted to a server-minted viewer id; until `display.observe` has
                minted one for this attach a Take over could only send an empty id and dead-end
                on "viewer_id required". Reconnect is the way to mint one. */}
            <Button disabled={busy || conn === 'attaching' || !viewer} onClick={() => void takeOver()} size="sm">
              <Codicon name="record-keys" /> {t.screen.takeOver}
            </Button>
          </>
        )}
        <Tip label={t.screen.reconnect}>
          <Button
            aria-label={t.screen.reconnect}
            disabled={conn === 'attaching'}
            onClick={() => void attach()}
            size="sm"
            variant="ghost"
          >
            <Codicon name="refresh" />
          </Button>
        </Tip>
      </div>
      {hostView ? (
        // The pane is the real console: say so, and that a normal Screen Sharing session sits outside the lease.
        <div className="border-b px-3 py-1 text-[11px] text-muted-foreground">{t.screen.hostBypassNote}</div>
      ) : null}
      <div
        className={
          iHold ? 'relative min-h-0 grow bg-black ring-2 ring-inset ring-red-500/70' : 'relative min-h-0 grow bg-black'
        }
      >
        {/* data-terminal: the same keyboard-ownership marker the terminal pane uses, so the app's
            type-to-focus / bare-key shortcuts never steal keystrokes meant for the remote screen.
            data-remote-screen: tells the ⌘W close-tab router this is NOT a local terminal tab —
            the chord belongs to the remote desktop, nothing local should close. */}
        <div className="absolute inset-0" data-remote-screen="" data-terminal="" ref={canvasHost} />
        {conn === 'attaching' ? (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-white/70">
            <GlyphSpinner /> {t.screen.attaching}
          </div>
        ) : null}
        <div className="pointer-events-none absolute inset-x-0 top-0 flex flex-col">
          {sawVirtualLogin && !consoleTookOver && !loginBannerDismissed ? (
            // A locked Mac gives a password-only viewer its OWN login-window session. It is not the
            // console, and the host-global flag alone cannot tell this viewer whether it is still
            // in one: with a second viewer attached the gateway never claims a takeover, so the
            // hint stays up (unconfirmed) and can be dismissed for this attach. The same
            // connection becomes the console when the human logs in there, and its own bridge then
            // clears the hint without a redial (a redial lands in a fresh login window, #903).
            <div className="pointer-events-auto flex items-center justify-center gap-2 bg-amber-950/85 px-3 py-1.5 text-center text-xs text-amber-100">
              <span>{t.screen.virtualLoginBanner}</span>
              <Button
                aria-label={t.screen.virtualLoginDismiss}
                onClick={() => setLoginBannerDismissed(true)}
                size="icon-xs"
                variant="ghost"
              >
                <Codicon name="close" />
              </Button>
            </div>
          ) : null}
          {evicted ? (
            <div className="bg-amber-950/80 px-3 py-1.5 text-center text-xs text-amber-100">
              {t.screen.controlTaken}
            </div>
          ) : null}
        </div>
        {conn === 'error' && error ? (
          <div className="absolute inset-x-0 bottom-0 bg-red-950/80 px-3 py-1.5 text-xs text-red-200">{error}</div>
        ) : null}
        <ScreenNeedsHttps label={t.screen.needsHttps} />
      </div>
    </div>
  )
}
