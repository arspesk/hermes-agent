/**
 * Drive the SHIPPED noVNC 1.7.0 decoder through a real loopback WebSocket, and report what it
 * actually decoded.
 *
 * This is the missing oracle for the bridge's wire format. The scripted viewer in
 * `test_bot_desktop_continuous_updates.py` speaks the bridge's bytes back to itself, so it happily
 * "negotiated" a four-byte EndOfContinuousUpdates that noVNC 1.7 cannot survive (it consumes one
 * byte for message type 150 and reads the padding as the next message). This probe feeds the exact
 * bytes the production pipeline builds to the browser library itself, inside jsdom with a mocked
 * canvas, and counts the frames, the DesktopSize, the cursor and the pixel rects it decoded.
 *
 * Usage: node novnc_wire_probe.mjs <fixture.json>
 *
 * Fixture (written by tests/tools/test_bot_desktop_novnc_wire.py):
 *   {
 *     "initial": ["<hex>", ...],   // viewer-bound bytes sent right after ServerInit, in order
 *     "frames":  ["<hex>", ...],   // FramebufferUpdate messages carrying pixels
 *     "mode":    "continuous" | "request",
 *     "fps":     15,
 *     "durationMs": 3000
 *   }
 *
 * Output (stdout, one JSON object): connect, disconnect, clean, reason, framesSent, fbu, rows,
 * desktop, desktopSize, cursor, requests. Exit code 0 even when noVNC disconnects — the caller
 * asserts on the report, so a disconnect is data, not a crash.
 */

import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { readFileSync } from 'node:fs'
import path from 'node:path'

const repoRoot = process.env.HERMES_REPO_ROOT || path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..')
const appRoot = path.join(repoRoot, 'apps/desktop')
// The app's dependencies (jsdom, ws, @novnc/novnc) live in apps/desktop/node_modules of the
// PRIMARY checkout. A linked git worktree has none of its own, so the caller may point at the
// directory explicitly instead of duplicating a 400 MB install per worktree.
const modulesDir = process.env.HERMES_NOVNC_MODULES || path.join(appRoot, 'node_modules')
const req = createRequire(path.join(modulesDir, 'resolve-from-here.cjs'))
const { JSDOM } = req('jsdom')
const { WebSocketServer, WebSocket } = req('ws')

const fixture = JSON.parse(readFileSync(process.argv[2], 'utf8'))
const initial = (fixture.initial || []).map(hex => Buffer.from(hex, 'hex'))
const frames = (fixture.frames || []).map(hex => Buffer.from(hex, 'hex'))
const mode = fixture.mode || 'continuous'
const fps = fixture.fps || 15
const durationMs = fixture.durationMs || 3000

// ---- jsdom: a canvas that records nothing but never throws -------------------------------------

function fakeContext(canvas) {
  const noop = () => {}
  return {
    canvas, fillStyle: '#000', strokeStyle: '#000', globalAlpha: 1, imageSmoothingEnabled: false,
    save: noop, restore: noop, scale: noop, translate: noop, rotate: noop, clearRect: noop,
    fillRect: noop, strokeRect: noop, drawImage: noop, beginPath: noop, closePath: noop,
    createPattern: () => null,
    createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    getImageData: (x, y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: noop
  }
}

const dom = new JSDOM('<!doctype html><html><body><div id="screen"></div></body></html>',
  { pretendToBeVisual: true, url: 'http://127.0.0.1/' })
const { window } = dom
window.HTMLCanvasElement.prototype.getContext = function () {
  if (!this.__ctx) this.__ctx = fakeContext(this)
  return this.__ctx
}
globalThis.window = window
globalThis.document = window.document
Object.defineProperty(globalThis, 'navigator', { value: window.navigator, configurable: true })
globalThis.HTMLElement = window.HTMLElement
for (const key of Object.getOwnPropertyNames(window)) {
  if (key in globalThis) continue
  try {
    Object.defineProperty(globalThis, key, { value: window[key], configurable: true, writable: true })
  } catch { /* non-configurable browser internals */ }
}
globalThis.WebSocket = WebSocket
globalThis.MutationObserver = window.MutationObserver
globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} }
globalThis.Image = window.Image
globalThis.ImageData = class ImageData {
  constructor(data, width, height) {
    this.data = data
    this.width = width ?? (data instanceof Uint8ClampedArray ? data.length / 4 : 0)
    this.height = height ?? 1
  }
}

const errors = []
for (const level of ['error', 'warn']) {
  const original = console[level].bind(console)
  console[level] = (...args) => {
    errors.push(args.map(String).join(' ').slice(0, 300))
    if (errors.length > 20) errors.shift()
    if (process.env.HERMES_NOVNC_DEBUG) original(...args)
  }
}

const { default: RFB } = await import(
  pathToFileURL(path.join(modulesDir, '@novnc/novnc/core/rfb.js')).href)

// ---- the loopback RFB server ---------------------------------------------------------------

const report = {
  connect: 0, disconnect: 0, clean: null, reason: null, framesSent: 0, fbu: 0, rows: 0,
  desktop: 0, desktopSize: null, cursor: 0, requests: 0, errors, teardown: false
}

const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
await new Promise(resolve => server.once('listening', resolve))
const port = server.address().port
let sock = null
let stage = 0
let timer = null

server.on('connection', connection => {
  sock = connection
  connection.send(Buffer.from('RFB 003.008\n'))
  connection.on('message', data => {
    const bytes = Buffer.from(data)
    if (stage === 0) { stage = 1; connection.send(Buffer.from([1, 1])); return }   // client version
    if (stage === 1) { stage = 2; connection.send(Buffer.alloc(4)); return }        // security type
    if (stage === 2) {                                                        // ClientInit
      stage = 3
      // `initial` starts with the ServerInit the bridge forwards (production bytes), so this
      // server never invents one of its own.
      for (const chunk of initial) connection.send(chunk)
      if (mode === 'continuous') {
        let index = 0
        timer = setInterval(() => {
          if (!sock || index >= frames.length) return
          sock.send(frames[index++])
          report.framesSent++
        }, Math.max(1, Math.round(1000 / fps)))
      }
      return
    }
    if (bytes[0] === 3) {                                                   // FramebufferUpdateRequest
      report.requests++
      if (mode === 'request' && report.framesSent < frames.length) {
        connection.send(frames[report.framesSent++])
      }
    }
  })
})

const target = window.document.getElementById('screen')
const rfb = new RFB(target, `ws://127.0.0.1:${port}/`)
const display = rfb._display
const resize = display.resize.bind(display)
display.resize = (width, height) => {
  report.desktop++
  report.desktopSize = [width, height]
  return resize(width, height)
}
const fillRect = display.fillRect.bind(display)
display.fillRect = (...args) => { report.rows += args[3]; return fillRect(...args) }
const blitImage = display.blitImage.bind(display)
display.blitImage = (...args) => { report.rows += 1; return blitImage(...args) }
const updateCursor = rfb._updateCursor.bind(rfb)
rfb._updateCursor = (...args) => { report.cursor++; return updateCursor(...args) }
const framebufferUpdate = rfb._framebufferUpdate.bind(rfb)
rfb._framebufferUpdate = () => {
  const done = framebufferUpdate()
  if (done) report.fbu++
  return done
}

rfb.addEventListener('connect', () => { report.connect++ })
rfb.addEventListener('disconnect', event => {
  if (report.teardown) return  // the probe closed it: not a stream failure
  report.disconnect++
  report.clean = event.detail?.clean ?? null
  report.reason = rfb._failReason ?? null
})

setTimeout(() => {
  if (timer) clearInterval(timer)
  report.teardown = true
  report.errors = errors
  console.log(JSON.stringify(report))
  process.exit(0)
}, Math.min(durationMs + 400, 20000))
