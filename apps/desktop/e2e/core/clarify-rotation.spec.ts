/**
 * An answered clarify card renders once when the turn that asked it compacts
 * with session rotation (`compression.in_place: false`) before it finishes.
 *
 * Shape: a turn calls `clarify`; the user answers; the tool completes; the
 * context then crosses the compaction threshold mid-turn, so the backend seals
 * the session (end_reason = compression) and continues the SAME turn on a child
 * session whose rows are a summary plus clones of the recent rows (same
 * message_uid / tool_call_id as the parent's). The turn finishes on the child.
 * Then: switch away and back, reload. At every stage the answered card (one
 * question, one pick) is on screen exactly once, and the in-page sampler never
 * saw it twice, even transiently.
 *
 * Tool parts are not covered by the transcript oracle's text markers, so the
 * card count is asserted explicitly (`[data-clarify-settled]` + the question
 * text). Compaction is driven by a threshold calibrated from a throwaway
 * session's real request size (as lineage-compaction-prompt.spec.ts does).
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
import { startScriptedProvider } from './provider'
import { sessionRows } from './remote-helpers'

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
    '  in_place: false',
    `  threshold_tokens: ${thresholdTokens}`,
    '  tail_mode: legacy',
    '  protect_first_n: 0',
    '  protect_last_n: 2',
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

/** In-page sampler: the most answered clarify cards (and question occurrences) ever on screen at once. */
async function installCardSampler(page: Page, question: string) {
  await page.evaluate(q => {
    const rec = { maxCards: 0, maxQuestions: 0, samples: 0 }

    ;(window as any).__clarifyCards = rec

    const sample = () => {
      rec.samples++

      const cards = [...document.querySelectorAll<HTMLElement>('[data-clarify-settled]')].filter(
        el => el.offsetParent !== null
      )

      const asks = cards.filter(el => (el.innerText || '').includes(q)).length
      rec.maxCards = Math.max(rec.maxCards, cards.length)
      rec.maxQuestions = Math.max(rec.maxQuestions, asks)
    }

    new MutationObserver(sample).observe(document.body, {
      attributes: true,
      characterData: true,
      childList: true,
      subtree: true
    })
    sample()
  }, question)
}

const readCardSampler = (page: Page): Promise<{ maxCards: number; maxQuestions: number; samples: number }> =>
  page.evaluate(() => (window as any).__clarifyCards)

test('an answered clarify card renders once after the turn rotates the session mid-turn', async () => {
  test.setTimeout(240_000)
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('clrot')
  writeProviderHome(sandbox.hermesHome, provider.url, compressionYaml(250_000))
  const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
  const ws = recordWebSockets(page)
  const question = `Q-${nonce} which drink`
  const pick = `mate-${nonce}`
  const other = `chai-${nonce}`

  const cards = async (label: string) => {
    await expect(viewport(page).getByText(question), `${label}: question text`).toHaveCount(1)
    await expect(
      page.locator('[data-clarify-settled]').filter({ visible: true }),
      `${label}: answered cards`
    ).toHaveCount(1)
    // The turn's other parts are drawn once too: its first segment and its final reply.
    const bubbles = (await renderedTranscript(page)).bubbles.map(b => b.text)
    const count = (marker: string) => bubbles.reduce((n, text) => n + text.split(marker).length - 1, 0)
    expect(count(`${A(3)}i`), `${label}: first segment painted once`).toBe(1)
    expect(count(A(9)), `${label}: final reply painted once (${bubbles.length} bubbles)`).toBe(1)
  }

  try {
    await waitForInteractive(app, page)
    await installDuplicateSampler(page)

    // Calibration session: measure the real base request, then write the threshold.
    provider.script(U(0), [{ text: [`${A(0)} `, 'calibrated'] }])
    await send(page, `${U(0)} calibrate`, 'Enter', ws)
    await expect(viewport(page)).toContainText(A(0), { timeout: 60_000 })
    await settled(page)
    const calibration = provider.completions.find(c => c.marker === U(0))
    expect(calibration, 'calibration request reached the provider').toBeTruthy()
    const base = Math.ceil(JSON.stringify({ m: calibration!.body.messages, t: calibration!.body.tools }).length / 4)
    writeProviderHome(sandbox.hermesHome, provider.url, compressionYaml(base + HEADROOM_TOKENS))

    await openSession(page, '')
    // The compaction summary request is keyed by the first marker in the
    // transcript it summarises (U1), so U1's reply doubles as the summary.
    provider.script(U(1), [{ text: [`${A(1)} `, 'short ', 'reply'] }])
    provider.script(U(2), [{ text: [`${A(2)} `, 'short ', 'reply'] }])

    for (const n of [1, 2]) {
      await send(page, `${U(n)} ${filler(`f${n}w`, HISTORY_CHARS)}`, 'Enter', ws)
      await expect(viewport(page)).toContainText(A(n), { timeout: 60_000 })
      await settled(page)
    }

    provider.script(U(3), [
      {
        text: [`${A(3)}i `, filler('p', ROUND_CHARS)],
        toolCalls: [{ name: 'clarify', args: { questions: [{ question, choices: [other, pick] }] } }]
      },
      { text: [`${A(9)} `, 'noted ', 'your ', 'choice'] }
    ])
    await installCardSampler(page, question)

    await send(page, `${U(3)} ask me`, 'Enter', ws)
    const openForms = page.locator('form[data-clarify-choices], form[data-clarify-batch]').filter({ visible: true })
    await expect(openForms).toHaveCount(1, { timeout: 120_000 })
    await openForms.getByRole('button', { name: new RegExp(pick) }).click()
    await openForms.locator('button[type="submit"]').click()

    // The turn compacts with rotation after the clarify completed, then finishes on the child.
    await expect(viewport(page)).toContainText(A(9), { timeout: 150_000 })
    await settled(page)

    const sid0 = await currentSessionId(page)
    const rows = sessionRows(sandbox)
    const sealed = rows.filter(r => r.end_reason === 'compression')
    expect(sealed.length, 'the clarify turn rotated the session (parent sealed by compression)').toBeGreaterThanOrEqual(
      1
    )
    await cards('settled live view')

    await openSession(page, '')
    await expect(viewport(page)).not.toContainText(A(9))

    // Back on whichever id Desktop now follows (the tip of the lineage).
    const tip = sessionRows(sandbox).find(
      r => !sessionRows(sandbox).some(c => c.parent_session_id === r.id) && r.parent_session_id
    )

    await openSession(page, tip?.id ?? sid0)
    await expect(viewport(page)).toContainText(A(9), { timeout: 60_000 })
    await cards('after switch away and back')

    const seen = await readCardSampler(page)
    const text = (await renderedTranscript(page)).bubbles.map(b => `${b.role}: ${b.text.slice(0, 50)}`)
    expect(
      seen.maxCards,
      `answered cards on screen at once (sampled ${seen.samples}); ${JSON.stringify(text)}`
    ).toBeLessThanOrEqual(1)
    expect(seen.maxQuestions).toBeLessThanOrEqual(1)
    // The oracle's sampler: no scenario marker (the turn's replies included) was ever rendered twice.
    const transient = await page.evaluate(() => (window as any).__coreSampler ?? { violations: [], order: [] })
    expect(transient.violations, 'a marker was rendered twice at some frame').toEqual([])
    expect(transient.order, 'messages rendered out of order at some frame').toEqual([])

    await page.reload()
    await waitForInteractive(app, page)
    await expect(viewport(page)).toContainText(A(9), { timeout: 60_000 })
    await cards('after reload')
  } finally {
    await app.close().catch(() => undefined)
    await provider.close()
    sandbox.cleanup()
  }
})
