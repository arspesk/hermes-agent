/**
 * S2: messages sent while a turn is compacting ("Summarizing thread").
 *
 * The turn's tool round pushes the request over the compaction threshold; the
 * summary request is held, two messages are typed meanwhile (busy submit =
 * redirect), then the summary completes. The agent merges the redirects into
 * one pending correction; the Desktop painted one local bubble per message.
 * Oracle: every stored user row renders once, in order, no transient
 * duplicates, across a chat switch away/back and a reload.
 */
import { expect, type Page, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  currentSessionId,
  launchCoreApp,
  recordWebSockets,
  renderedTranscript,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { installDuplicateSampler } from './oracle'
import { gate, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-${nonce}`
const A = (n: number) => `A${n}-${nonce}`

const HISTORY_CHARS = 24_000
const ROUND_CHARS = 48_000
const HEADROOM_TOKENS = 18_000

function filler(tag: string, chars: number): string {
  const out: string[] = []
  let len = 0

  for (let i = 0; len < chars; i++) {
    const word = `${tag}${i}`
    out.push(word)
    len += word.length + 1
  }

  return out.join(' ')
}

const compressionYaml = (thresholdTokens: number) =>
  [
    'compression:',
    '  in_place: true',
    `  threshold_tokens: ${thresholdTokens}`,
    '  tail_mode: legacy',
    '  protect_first_n: 0',
    '  protect_last_n: 2',
    // todo_list is deferred behind tool_search by default; the scripted model calls it directly.
    'tools:',
    '  tool_search:',
    '    defer: []',
    ''
  ].join('\n')

function viewport(page: Page) {
  return page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
}

async function settled(page: Page) {
  await expect
    .poll(() => page.locator('[data-slot="composer-root"] button[aria-label="Stop"]').count(), {
      timeout: 90_000,
      message: 'turn never settled'
    })
    .toBe(0)
}

async function openSession(page: Page, id: string) {
  await page.evaluate(sid => {
    window.location.hash = sid ? `#/${encodeURIComponent(sid)}` : '#/'
  }, id)
  await expect.poll(() => currentSessionId(page)).toBe(id)
}

/**
 * The user-visible shape after the corrections drained: each correction is ONE user
 * bubble, in order U3 < U4 < A4 < U5 < A5, and the sampler never saw one painted twice.
 * (The full transcript oracle does not apply: in-place compaction legitimately replaces
 * the older stored rows with a summary the live view never drew.)
 */
async function shapeCheck(page: Page, label: string) {
  const { bubbles } = await renderedTranscript(page)
  const at = (role: string, marker: string) => bubbles.findIndex(b => b.role === role && b.text.includes(marker))
  const users = (marker: string) => bubbles.filter(b => b.role === 'user' && b.text.includes(marker)).length

  const hits = await page.evaluate(
    markers =>
      ((window as any).__coreSampler?.violations ?? [])
        .filter((v: any) => markers.includes(v.marker))
        .map((v: any) => ({ marker: v.marker, bubbles: v.bubbles })),
    [U(3), U(4), U(5)]
  )

  const shown = JSON.stringify(bubbles.map(b => `${b.role}: ${b.text.slice(0, 40)}`))

  expect([U(3), U(4), U(5)].map(users), `[${label}] user bubble count per message ${shown}`).toEqual([1, 1, 1])
  const order = [at('user', U(3)), at('user', U(4)), at('assistant', A(4)), at('user', U(5)), at('assistant', A(5))]
  expect(order.every((n, i) => n >= 0 && (i === 0 || n > order[i - 1])), `[${label}] order ${order} ${shown}`).toBe(true)
  expect(hits, `[${label}] transient duplicate render`).toEqual([])
}

async function runS2() {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('s2')
  writeProviderHome(sandbox.hermesHome, provider.url, compressionYaml(250_000))
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  try {
    await waitForInteractive(app, page)
    await installDuplicateSampler(page)

    provider.script(U(0), [{ text: [`${A(0)} `, 'calibrated'] }])
    await send(page, `${U(0)} calibrate`, 'Enter', ws)
    await expect(viewport(page)).toContainText(A(0), { timeout: 60_000 })
    await settled(page)
    const calibration = provider.completions.find(c => c.marker === U(0))
    expect(calibration, 'calibration request reached the provider').toBeTruthy()
    const base = Math.ceil(JSON.stringify({ m: calibration!.body.messages, t: calibration!.body.tools }).length / 4)
    writeProviderHome(sandbox.hermesHome, provider.url, compressionYaml(base + HEADROOM_TOKENS))

    await openSession(page, '')
    provider.script(U(1), [{ text: [`${A(1)} `, 'short ', 'reply'] }])
    provider.script(U(2), [{ text: [`${A(2)} `, 'short ', 'reply'] }])

    for (const n of [1, 2]) {
      await send(page, `${U(n)} ${filler(`f${n}w`, HISTORY_CHARS)}`, 'Enter', ws)
      await expect(viewport(page)).toContainText(A(n), { timeout: 60_000 })
      await settled(page)
    }

    const sid = await currentSessionId(page)
    expect(sid).not.toBe('')

    // The compaction summary request is keyed by its first marker (U1): hold it.
    const summaryHold = gate()
    provider.script(U(1), [{ text: [`${A(1)} `, 'summary'], holdAfterFirstChunk: summaryHold }])
    provider.script(U(3), [
      {
        text: [`${A(3)}i `, filler('p', ROUND_CHARS)],
        toolCalls: [{ name: 'terminal', args: { command: 'echo s2-tool-ok' } }]
      },
      { text: [`${A(3)} `, 'compaction ', 'missed'] }
    ])
    // After the redirects land, the last user row is the merged correction (first marker U4).
    provider.script(U(4), [{ text: [`${A(4)} `, 'after ', 'compaction'] }])
    provider.script(U(5), [{ text: [`${A(5)} `, 'second ', 'turn'] }])

    const before = provider.completions.filter(c => c.marker === U(1)).length
    await send(page, `${U(3)} plan it`, 'Enter', ws)
    await expect
      .poll(() => provider.completions.filter(c => c.marker === U(1)).length, {
        timeout: 90_000,
        message: 'summary request never started'
      })
      .toBeGreaterThan(before)
    await expect
      .poll(() => provider.completions.some(c => c.marker === U(1) && !c.finished && c.sentText.length > 0), { timeout: 30_000 })
      .toBe(true)

    await send(page, `${U(4)} first correction`, 'Enter', ws)
    await send(page, `${U(5)} second correction`, 'Enter', ws)
    summaryHold.open()

    await expect
      .poll(() => provider.completions.some(c => c.marker === U(5) && c.finished), {
        timeout: 120_000,
        message: 'the second correction never got its reply'
      })
      .toBe(true)
    await expect(viewport(page)).toContainText(A(5), { timeout: 60_000 })
    await settled(page)
    await shapeCheck(page, 'S2 after drain')

    await openSession(page, '')
    await openSession(page, sid)
    await expect(viewport(page)).toContainText(A(5), { timeout: 60_000 })
    await shapeCheck(page, 'S2 after switch back')

    await page.reload()
    await waitForInteractive(app, page)
    await expect(viewport(page)).toContainText(U(4), { timeout: 60_000 })
    await installDuplicateSampler(page)
    await shapeCheck(page, 'S2 after reload')
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
}

test('S2: messages sent while compacting render once, in order', async () => {
  test.setTimeout(240_000)
  await runS2()
})
