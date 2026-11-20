/**
 * S1: a message sent mid-turn (display.busy_input_mode: interrupt) is a
 * correction the agent stores as a hidden empty assistant placeholder plus a
 * plain user row. The Desktop paints its own optimistic copy first. Across a
 * chat switch and back, and at turn end, the stored row and the local copy
 * must reconcile to ONE bubble, in order, above the reply.
 *
 * Shape: long tool turn -> Enter while busy -> switch to another chat -> switch
 * back -> turn finishes -> reload, all under the transcript oracle.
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
import { assertTranscriptOracle, installDuplicateSampler, type OracleTarget } from './oracle'
import { gate, startScriptedProvider } from './provider'

const nonce = Math.random()
  .toString(36)
  .slice(2, 8)
  .replace(/[^a-z0-9]/g, 'x')
  .padEnd(4, 'q')

const U = (n: number) => `U${n}-${nonce}`
const A = (n: number) => `A${n}-${nonce}`
const AI = (n: number) => `A${n}i-${nonce}`

const INTERRUPT_MODE = 'display:\n  busy_input_mode: interrupt\n'

function viewport(page: Page) {
  return page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()
}

async function openSession(page: Page, id: string) {
  await page.evaluate(sid => {
    window.location.hash = sid ? `#/${encodeURIComponent(sid)}` : '#/'
  }, id)
  await expect.poll(() => currentSessionId(page)).toBe(id)
}

type Variant = 'during-reply' | 'through-finish' | 'before-apply'

async function runS1(variant: Variant) {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox(`s1-${variant.slice(0, 4)}`)
  writeProviderHome(sandbox.hermesHome, provider.url, INTERRUPT_MODE)
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)

  try {
    await waitForInteractive(app, page)
    await installDuplicateSampler(page)

    // Another chat to switch to (warm, with its own transcript).
    provider.script(U(9), [{ text: [`${A(9)} `, 'other ', 'chat'] }])
    await send(page, `${U(9)} other chat`, 'Enter', ws)
    await expect(viewport(page)).toContainText(A(9), { timeout: 60_000 })
    const other = await currentSessionId(page)
    await openSession(page, '')

    const holdReasoning = gate()
    const replyHold = gate()

    provider.script(U(1), [
      {
        text: [`${AI(1)} `, 'checking ', 'first'],
        toolCalls: [{ name: 'terminal', args: { command: 'echo midturn-tool-ok' } }]
      },
      // Reasoning only after the tool: nothing visible streamed yet, so the redirect's
      // checkpoint is the hidden empty placeholder.
      {
        reasoning: ['thinking ', 'about ', 'it'],
        text: [`${A(1)} `, 'should ', 'not ', 'finish'],
        holdAfterFirstChunk: holdReasoning
      }
    ])
    provider.script(U(2), [{ text: [`${A(2)} `, 'corrected ', 'reply'], holdAfterFirstChunk: replyHold }])

    await send(page, `${U(1)} start a long turn`, 'Enter', ws)
    await provider.streamStarted(U(1), 1)
    await expect(viewport(page)).toContainText(AI(1))
    const sid = await currentSessionId(page)
    expect(sid).not.toBe('')

    // Mid-turn send while the model is still thinking after the tool round.
    await send(page, `${U(2)} change course`, 'Enter', ws)

    if (variant === 'before-apply') {
      await openSession(page, other)
      await expect(viewport(page)).toContainText(A(9))
      await openSession(page, sid)
    }

    await provider.streamStarted(U(2))
    await expect(viewport(page)).toContainText(A(2))

    if (variant === 'during-reply' || variant === 'through-finish') {
      await openSession(page, other)
      await expect(viewport(page)).toContainText(A(9))

      if (variant === 'through-finish') {
        replyHold.open()
        await expect
          .poll(() => provider.completions.some(c => c.marker === U(2) && c.finished), { timeout: 90_000 })
          .toBe(true)
      }

      await openSession(page, sid)
      await expect(viewport(page)).toContainText(U(2), { timeout: 60_000 })
    }

    replyHold.open()
    await expect
      .poll(() => provider.completions.some(c => c.marker === U(2) && c.finished), { timeout: 90_000 })
      .toBe(true)
    await expect
      .poll(() => page.locator('[data-slot="composer-root"] button[aria-label="Stop"]').count(), { timeout: 60_000 })
      .toBe(0)

    const target: OracleTarget = { sessionId: sid, expectUserMarkers: [U(1), U(2)] }
    await assertTranscriptOracle(page, ws, provider, target, `S1 ${variant} after turn end`)

    const view = await renderedTranscript(page)
    const lastReply = view.bubbles.findLastIndex(b => b.role === 'assistant' && b.text.includes(A(2)))
    expect(
      view.bubbles.slice(lastReply + 1).some(b => b.role === 'user'),
      'no user bubble below the final reply'
    ).toBe(false)

    await page.reload()
    await waitForInteractive(app, page)
    await expect(viewport(page)).toContainText(A(2), { timeout: 60_000 })
    await installDuplicateSampler(page)
    await assertTranscriptOracle(page, ws, provider, target, `S1 ${variant} after reload`)
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
}

for (const variant of ['during-reply', 'through-finish', 'before-apply'] as const) {
  test(`S1 (${variant}): a mid-turn correction renders once, in order, across a chat switch and reload`, async () => {
    await runS1(variant)
  })
}
