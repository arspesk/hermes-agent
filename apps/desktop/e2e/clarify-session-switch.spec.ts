/**
 * A question card the agent is still waiting on survives a session switch.
 *
 * #139189: with a clarify pending, switching to another saved chat and back
 * left the turn running with no card to answer (a window reload brought it
 * back, the next switch lost it again). The backend keeps the request open the
 * whole time and lists it in `open_requests` on every activate, so the card
 * must be there again after the switch and must still answer the turn.
 *
 * The chat in that report was 145 stored rows long. When a reload restores such
 * a chat as a tab, the open clarify is re-delivered while `session.resume` is
 * still in flight; the tab used to keep that lone projected card as its whole
 * transcript, dropping the stored history, and the card remounted (losing its
 * picks) once an older page loaded above it. The long-history cases cover that.
 *
 * Runs on the Desktop gateway by default; E2E_CLARIFY_WIRE=serve runs the same
 * cases against `hermes serve` (plus the ones that need a backend outliving the app).
 */

import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import * as fs from 'node:fs'
import * as net from 'node:net'
import * as path from 'node:path'

import { writeEnvFile, writeMockProviderConfig } from '../../../tests-js/scripts/mock-provider-config'
import {
  BATCH_CLARIFY_QUESTIONS,
  BATCH_CLARIFY_TRIGGER,
  LONG_HISTORY_TRIGGER,
  MOCK_REPLY,
  REAL_CLARIFY_QUESTIONS,
  REAL_CLARIFY_TRIGGER,
  startMockServer
} from '../../../tests-js/scripts/mock-server'

import {
  buildAppEnv,
  createSandbox,
  launchDesktop,
  type MockBackendFixture,
  type MockBackendOptions,
  setupMockBackend,
  waitForAppReady
} from './fixtures'
import { expect, type Page, test } from './test'

const REPO_ROOT = path.resolve(import.meta.dirname, '..', '..', '..')

async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as net.AddressInfo
      server.close(() => resolve(port))
    })
  })
}

/**
 * The legacy wire: the app as a remote client of a plain `hermes serve`, the way a laptop reaches
 * another machine over SSH. That backend has no session authority, so `session.activate` answers
 * with the live `session_key` (the canonical local gateway omits it) and server requests come from
 * `tui_gateway/server_requests.py` directly.
 */
type ClarifyFixture = MockBackendFixture & {
  /** Serve wire only: stop the backend and start a fresh one on the same port, as a code
   *  update or crash does. Its runtimes die with it, so the client must resume every chat. */
  restartBackend?: () => Promise<void>
  /** Serve wire only: quit the app and start it again on the same profile (persisted tabs
   *  and all) while the backend keeps running, as quitting Hermes on a laptop does. */
  relaunchApp?: () => Promise<Page>
}

/** Seed named profiles beside the backend's default one, the way a multi-profile host lists them. */
function seedProfiles(home: string, names: string[]): void {
  for (const name of names) {
    const dir = path.join(home, 'profiles', name)
    fs.mkdirSync(dir, { recursive: true })
    fs.writeFileSync(path.join(dir, 'config.yaml'), '', 'utf8')
  }
}

const NAMED_CONNECTION_ID = 'mac-mini'

async function setupServeBackend(
  options: MockBackendOptions = {},
  { named = false }: { named?: boolean } = {}
): Promise<ClarifyFixture> {
  const mock = await startMockServer(options.mockServer)
  const sandbox = createSandbox('serve')
  writeMockProviderConfig(
    sandbox.hermesHome,
    mock.url,
    options.extraDisplayConfig,
    options.extraConfig,
    options.modelContextLength
  )
  writeEnvFile(sandbox.hermesHome)
  // A named connection is a saved primary gateway with its own home and profiles; the env
  // override is the older unnamed remote.
  const backendHome = named ? path.join(sandbox.root, 'remote-home') : sandbox.hermesHome

  if (named) {
    fs.mkdirSync(backendHome, { recursive: true })
    writeMockProviderConfig(
      backendHome,
      mock.url,
      options.extraDisplayConfig,
      options.extraConfig,
      options.modelContextLength
    )
    writeEnvFile(backendHome, undefined, mock.url)
    seedProfiles(backendHome, ['researcher', 'reviewer', 'codex'])
  }

  const port = await freePort()
  const token = randomBytes(24).toString('hex')
  const env = buildAppEnv(sandbox)
  const python = process.env.HERMES_DESKTOP_PYTHON || 'python3'

  // Its own process group, so cleanup takes the backend's children with it.
  const spawnBackend = () =>
    spawn(python, ['-m', 'hermes_cli.main', 'serve', '--host', '127.0.0.1', '--port', String(port), '--skip-build'], {
      cwd: REPO_ROOT,
      detached: true,
      env: { ...env, HERMES_HOME: backendHome, HERMES_DASHBOARD_SESSION_TOKEN: token, PYTHONPATH: REPO_ROOT },
      stdio: 'ignore'
    })

  let backend = spawnBackend()

  const stopBackend = async () => {
    if (backend.pid === undefined || backend.exitCode !== null) {
      return
    }

    const exited = new Promise<void>(resolve => backend.once('exit', () => resolve()))

    try {
      process.kill(-backend.pid, 'SIGTERM')
    } catch {
      return
    }

    await Promise.race([exited, new Promise(resolve => setTimeout(resolve, 10_000))])

    try {
      process.kill(-backend.pid, 'SIGKILL')
    } catch {
      // already gone
    }
  }

  const waitForBackend = async () => {
    const deadline = Date.now() + 90_000

    for (;;) {
      if (backend.exitCode !== null) {
        throw new Error(`hermes serve exited early (${backend.exitCode})`)
      }

      const ok = await fetch(`http://127.0.0.1:${port}/api/status`).then(
        r => r.ok,
        () => false
      )

      if (ok) {
        return
      }

      if (Date.now() > deadline) {
        throw new Error('hermes serve did not answer /api/status within 90 s')
      }

      await new Promise(resolve => setTimeout(resolve, 500))
    }
  }

  try {
    await waitForBackend()

    if (named) {
      fs.writeFileSync(
        path.join(sandbox.userDataDir, 'connections.json'),
        JSON.stringify({
          version: 2,
          primary: NAMED_CONNECTION_ID,
          launchMode: 'primary',
          lastUsed: NAMED_CONNECTION_ID,
          connections: [
            { id: 'local', kind: 'local', label: 'This device' },
            {
              id: NAMED_CONNECTION_ID,
              kind: 'remote',
              label: 'Mac Mini',
              url: `http://127.0.0.1:${port}`,
              authMode: 'token',
              token: { encoding: 'plain', value: token }
            }
          ]
        }),
        { encoding: 'utf8', mode: 0o600 }
      )
    }

    // One env for every launch: the app name in it keys the persisted renderer storage.
    const appEnv = named
      ? buildAppEnv(sandbox)
      : buildAppEnv(sandbox, {
          HERMES_DESKTOP_REMOTE_TOKEN: token,
          HERMES_DESKTOP_REMOTE_URL: `http://127.0.0.1:${port}`
        })

    const { app, page } = await launchDesktop(appEnv)

    const fx: ClarifyFixture = {
      app,
      page,
      mock,
      mockUrl: mock.url,
      sandbox,
      restartBackend: async () => {
        // The client is back once the new backend accepts its WebSocket (gui.log is shared).
        const guiLog = path.join(backendHome, 'logs', 'gui.log')

        const accepted = () =>
          fs.existsSync(guiLog) ? fs.readFileSync(guiLog, 'utf8').split('ws accepted').length - 1 : 0

        const before = accepted()

        await stopBackend()
        backend = spawnBackend()
        await waitForBackend()

        const deadline = Date.now() + 60_000

        while (accepted() <= before) {
          if (Date.now() > deadline) {
            throw new Error('the Desktop did not reconnect to the restarted backend within 60 s')
          }

          await new Promise(resolve => setTimeout(resolve, 250))
        }
      },
      relaunchApp: async () => {
        await fx.app.close()
        const relaunched = await launchDesktop(appEnv)
        fx.app = relaunched.app
        fx.page = relaunched.page

        return relaunched.page
      },
      cleanup: async () => {
        await fx.app.close().catch(() => undefined)
        await stopBackend()
        await mock.close()
        sandbox.cleanup()
      }
    }

    return fx
  } catch (error) {
    await stopBackend()
    await mock.close()
    sandbox.cleanup()
    throw error
  }
}

const OTHER_SESSION_PROMPT = 'E2E saved chat to switch to while a question waits.'
const CLARIFY_PROMPT = `${BATCH_CLARIFY_TRIGGER}: the card must survive a switch away and back.`
const REAL_CLARIFY_PROMPT = `${REAL_CLARIFY_TRIGGER}: so the researcher finished, what next?`
// A question that waits minutes for its answer (the shipped 90 s default would end it first).
const SLOW_ANSWER_CONFIG = 'agent:\n  clarify_timeout: 600\n'

// Inactive tabs stay mounted under a data-pane-hidden ancestor; only the visible surface counts.
const SURFACE = '[data-composer-target]:not([data-pane-hidden] [data-composer-target])'

const activeSurface = (page: Page) => page.locator(SURFACE).last()

async function send(page: Page, text: string): Promise<void> {
  const composer = activeSurface(page).locator('[contenteditable="true"]').first()
  await composer.waitFor({ state: 'visible', timeout: 15_000 })
  await composer.click()
  // One insert, not per-key typing: a re-render mid-type (a title or a compression landing) drops keys.
  await page.keyboard.insertText(text)
  await page.keyboard.press('Enter')
}

async function waitForTranscriptText(page: Page, text: string, timeout = 30_000): Promise<void> {
  await page.waitForFunction(
    ([expected, surfaceSelector]: [string, string]) => {
      const surfaces = document.querySelectorAll(surfaceSelector)
      const active = surfaces[surfaces.length - 1]

      return (active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(expected)
    },
    [text, SURFACE] as [string, string],
    { timeout }
  )
}

async function waitForReplyCount(page: Page, count: number): Promise<void> {
  await page.waitForFunction(
    ([expected, wanted, surfaceSelector]: [string, number, string]) => {
      const surfaces = document.querySelectorAll(surfaceSelector)
      const text = surfaces[surfaces.length - 1]?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? ''

      return text.split(expected).length - 1 >= wanted
    },
    [MOCK_REPLY, count, SURFACE] as [string, number, string],
    { timeout: 60_000 }
  )
}

async function openSidebarSession(page: Page, sidebarText: string, transcriptText: string): Promise<void> {
  // A reload can list a chat as "Untitled session" until its title is stored. The chat opened here is the
  // older one, so it is the lower of the matching rows; the transcript check below confirms the pick.
  const label = new RegExp(`${sidebarText.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}|Untitled session`)
  const row = page.locator('[data-slot="sidebar"] button').filter({ hasText: label }).last()
  await row.waitFor({ state: 'visible', timeout: 30_000 })
  await row.click()
  await waitForTranscriptText(page, transcriptText)
}

/** Close the other chat's tab: a plain sidebar click then reuses the waiting chat's tab, so its
 *  pane really unmounts and coming back goes through a resume instead of a tab focus. */
async function closeOtherTab(page: Page, { cardVisible = true } = {}): Promise<void> {
  const tabs = page.locator('[data-slot="pane-tab"][data-closeable]').filter({ visible: true })

  const otherTab = page
    .locator('[data-slot="pane-tab"][data-closeable]:not([data-active="true"])')
    .filter({ visible: true })
    .first()

  await expect(tabs).toHaveCount(2, { timeout: 10_000 })
  await otherTab.click({ button: 'middle' })
  await expect(tabs).toHaveCount(1, { timeout: 10_000 })
  await expect(visibleCard(page)).toHaveCount(cardVisible ? 1 : 0)
}

const visibleCard = (page: Page) => page.locator('form[data-clarify-batch]').filter({ visible: true })

test.describe('pending clarify across a session switch', () => {
  // Backend boot plus two saved chats and two switch rounds outlast the 90 s default.
  test.setTimeout(240_000)

  let fixture: ClarifyFixture | null = null

  async function boot(
    options?: MockBackendOptions,
    { named = false, serve = process.env.E2E_CLARIFY_WIRE === 'serve' } = {}
  ): Promise<Page> {
    fixture = await (named
      ? setupServeBackend(options, { named })
      : serve
        ? setupServeBackend(options)
        : setupMockBackend(options))
    await waitForAppReady(fixture, 120_000)

    return fixture.page
  }

  test.afterEach(async () => {
    await fixture?.cleanup()
    fixture = null
  })

  async function clarifyInSecondTab(page: Page, { awaitCard = true, prompt = CLARIFY_PROMPT } = {}): Promise<void> {
    // A real second saved chat, so the switch goes through session activation.
    await send(page, OTHER_SESSION_PROMPT)
    await waitForTranscriptText(page, MOCK_REPLY)
    // "+" opens a new tab beside the chat; wait for its empty surface before typing into it.
    await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
    await page.waitForFunction(
      ([prior, surfaceSelector]: [string, string]) => {
        const surfaces = document.querySelectorAll(surfaceSelector)
        const active = surfaces[surfaces.length - 1]

        return (
          surfaces.length > 0 &&
          !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
        )
      },
      [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
      { timeout: 15_000 }
    )

    await send(page, prompt)
    await waitForTranscriptText(page, prompt)

    if (awaitCard) {
      await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })
    }
  }

  async function switchAwayAndBack(
    page: Page,
    rounds: number,
    rowText: RegExp = /E2E_BATCH_CLARIFY_TRIGGER|Untitled session/
  ): Promise<void> {
    for (let round = 1; round <= rounds; round++) {
      await test.step(`switch away and back (${round})`, async () => {
        await openSidebarSession(page, OTHER_SESSION_PROMPT, MOCK_REPLY)
        await expect(visibleCard(page)).toHaveCount(0)

        // After a reload the waiting chat may list as "Untitled session" (no title yet).
        const row = page.locator('[data-slot="sidebar"] button').filter({ hasText: rowText }).first()

        await row.click()
        await expect(visibleCard(page)).toHaveCount(1, { timeout: 15_000 })
      })
    }
  }

  async function answerCard(page: Page, questions: { choices: string[] }[] = BATCH_CLARIFY_QUESTIONS): Promise<void> {
    // The card that came back is live: answering it finishes the waiting turn.
    const card = visibleCard(page)

    const confirm = card.locator('button[type="submit"]')

    for (const entry of questions) {
      await card.getByRole('button', { name: entry.choices[0]!, exact: false }).first().click()
    }

    await expect(confirm).toBeEnabled()
    await confirm.click()

    const settled = page.locator('[data-clarify-settled]').filter({ visible: true })
    await expect(settled).toHaveCount(1, { timeout: 30_000 })
    await expect(settled.getByText(questions[0]!.choices[0]!, { exact: true })).toBeVisible()
    await expect(visibleCard(page)).toHaveCount(0)
  }

  for (const reload of [false, true]) {
    test(`switching tabs away and back keeps the card live${reload ? ' after a window reload' : ''}`, async () => {
      const page = await boot()

      await clarifyInSecondTab(page)

      if (reload) {
        await test.step('reload the window (the card comes back from open_requests)', async () => {
          await page.reload()
          await waitForAppReady(fixture!, 120_000)
          // The reload may restore the other tab as the active one; open the waiting chat.
          await page
            .locator('[data-slot="sidebar"] button')
            .filter({ hasText: /E2E_BATCH_CLARIFY_TRIGGER|Untitled session/ })
            .first()
            .click()
          await expect(visibleCard(page)).toHaveCount(1, { timeout: 30_000 })
          await waitForTranscriptText(page, CLARIFY_PROMPT)
        })
      }

      await switchAwayAndBack(page, 2)
      await answerCard(page)
    })
  }

  for (const sameTab of [false, true]) {
    test(`a clarify asked mid-turn after tool rounds keeps the card across a ${sameTab ? 'same-tab' : 'tab'} switch`, async () => {
      const page = await boot({ extraConfig: SLOW_ANSWER_CONFIG })

      await clarifyInSecondTab(page, { prompt: REAL_CLARIFY_PROMPT })

      if (sameTab) {
        await closeOtherTab(page)
      }

      await switchAwayAndBack(page, 2, /E2E_REAL_CLARIFY_TRIGGER|Untitled session/)
      await answerCard(page, REAL_CLARIFY_QUESTIONS)
    })
  }

  for (const sameTab of [false, true]) {
    test(`over a named connection hosting several profiles, the card survives a ${sameTab ? 'same-tab' : 'tab'} switch`, async () => {
      const page = await boot({ extraConfig: SLOW_ANSWER_CONFIG }, { named: true })

      await clarifyInSecondTab(page, { prompt: REAL_CLARIFY_PROMPT })

      if (sameTab) {
        await closeOtherTab(page)
      }

      await switchAwayAndBack(page, 2, /E2E_REAL_CLARIFY_TRIGGER|Untitled session/)
      await answerCard(page, REAL_CLARIFY_QUESTIONS)
    })
  }

  test('navigating the same tab away and back brings the card back, and it still answers the turn', async () => {
    const page = await boot()

    await clarifyInSecondTab(page)

    await closeOtherTab(page)

    await switchAwayAndBack(page, 2)
    await answerCard(page)
  })

  for (const [sameTab, reload] of [
    [false, false],
    [true, false],
    [false, true]
  ] as const) {
    test(`a compressed chat (its live key rotated away from the row id) keeps the card across a ${sameTab ? 'same-tab' : 'tab'} switch${reload ? ' after a reload' : ''}`, async () => {
      // Manual /compress needs a summarizer that answers and a middle to summarize.
      // A small context keeps the protected tail small, so the seed turns land in the summarized middle.
      const page = await boot({
        modelContextLength: 64_000,
        extraConfig: `compression:
  threshold_tokens: 22000
  in_place: false
  tail_mode: legacy
  target_ratio: 0.10
  protect_first_n: 0
  protect_last_n: 1
auxiliary:
  title_generation:
    enabled: false
  compression:
    provider: custom
    model: mock-model`
      })

      await send(page, OTHER_SESSION_PROMPT)
      await waitForTranscriptText(page, MOCK_REPLY)
      await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
      await page.waitForFunction(
        ([prior, surfaceSelector]: [string, string]) => {
          const surfaces = document.querySelectorAll(surfaceSelector)
          const active = surfaces[surfaces.length - 1]

          return (
            surfaces.length > 0 &&
            !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
          )
        },
        [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
        { timeout: 15_000 }
      )

      // Three finished exchanges leave a compressible middle; /compress then rotates the live
      // session to a child, so the sidebar row id and the live session_key no longer match
      // (a long chat that auto-compressed between turns).
      // Long seeds: the compressor refuses a result (summary plus its wrapper) larger than the
      // turns it replaces. Pasted, not typed, so the seeds cost no typing time.
      const filler = ' A seed line long enough that its summary comes out shorter.'.repeat(45)

      for (const [index, text] of [
        'E2E_COMPRESSED_SEED one',
        'E2E_COMPRESSED_SEED two',
        'E2E_COMPRESSED_SEED three'
      ].entries()) {
        const seedComposer = activeSurface(page).locator('[contenteditable="true"]').first()
        await seedComposer.click()
        await page.keyboard.insertText(text + filler)
        await expect.poll(() => seedComposer.textContent()).toContain(text)
        await page.keyboard.press('Enter')
        await waitForReplyCount(page, index + 1)
      }

      await expect
        .poll(() => activeSurface(page).locator('button[aria-label="Stop"]').count(), { timeout: 30_000 })
        .toBe(0)

      const composer = activeSurface(page).locator('[contenteditable="true"]').first()
      await composer.click()
      await page.keyboard.insertText('/compress keep the seed turns')
      await expect.poll(() => composer.textContent()).toContain('keep the seed turns')
      await activeSurface(page).getByRole('button', { name: 'Send', exact: true }).click()
      await expect
        .poll(() => activeSurface(page).locator('[data-slot="aui_thread-viewport"]').textContent(), { timeout: 90_000 })
        .toMatch(/Compressed/)

      if (reload) {
        await test.step('reload, then reopen the compressed chat (a fresh runtime resumes the rotated lineage)', async () => {
          await page.reload()
          await waitForAppReady(fixture!, 120_000)
          await page
            .locator('[data-slot="sidebar"] button')
            .filter({ hasText: /E2E_COMPRESSED_SEED/ })
            .first()
            .click()
          await expect
            .poll(() => activeSurface(page).locator('[data-slot="aui_thread-viewport"]').textContent(), {
              timeout: 30_000
            })
            .toMatch(/E2E_COMPRESSED_SEED three/)
        })
      }

      await send(page, CLARIFY_PROMPT)
      await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })

      if (sameTab) {
        await closeOtherTab(page)
      }

      for (let round = 1; round <= 2; round++) {
        await test.step(`switch away and back (${round})`, async () => {
          await openSidebarSession(page, OTHER_SESSION_PROMPT, MOCK_REPLY)
          await expect(visibleCard(page)).toHaveCount(0)
          await page
            .locator('[data-slot="sidebar"] button')
            .filter({ hasText: /E2E_COMPRESSED_SEED/ })
            .first()
            .click()
          await expect(visibleCard(page)).toHaveCount(1, { timeout: 15_000 })
        })
      }

      await answerCard(page)
    })
  }

  for (const reload of [false, true]) {
    test(`in a chat longer than one history page, the card survives a switch${reload ? ' after a reload' : ''}`, async () => {
      const page = await boot({ extraConfig: SLOW_ANSWER_CONFIG })
      const row = /E2E_LONG_HISTORY_TRIGGER|Untitled session/

      await send(page, OTHER_SESSION_PROMPT)
      await waitForTranscriptText(page, MOCK_REPLY)
      await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
      await page.waitForFunction(
        ([prior, surfaceSelector]: [string, string]) => {
          const surfaces = document.querySelectorAll(surfaceSelector)
          const active = surfaces[surfaces.length - 1]

          return (
            surfaces.length > 0 &&
            !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
          )
        },
        [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
        { timeout: 15_000 }
      )

      // ~130 stored rows before the question, like the 145-row chat in the report.
      await send(page, `${LONG_HISTORY_TRIGGER}: read every file before deciding.`)
      await waitForTranscriptText(page, 'Long history done.', 180_000)
      await send(page, REAL_CLARIFY_PROMPT)
      await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })

      if (reload) {
        await page.reload()
        await waitForAppReady(fixture!, 120_000)
        await page.locator('[data-slot="sidebar"] button').filter({ hasText: row }).first().click()
        await expect(visibleCard(page)).toHaveCount(1, { timeout: 30_000 })
        // The restored chat keeps its history, not only the waiting card.
        await waitForTranscriptText(page, REAL_CLARIFY_PROMPT)
      }

      await switchAwayAndBack(page, 2, row)
      // Every pick must still be staged when Confirm is pressed: a remounted card drops them.
      await answerCard(page, REAL_CLARIFY_QUESTIONS)
    })
  }

  test('the card survives switching through a chat that is mid-turn', async () => {
    const BUSY = 'E2E_BUSY_OTHER: keep working on the other chat.'

    const page = await boot({
      extraConfig: SLOW_ANSWER_CONFIG,
      mockServer: { holdFirstStreamForPrompt: 'E2E_BUSY_OTHER' }
    })

    await send(page, OTHER_SESSION_PROMPT)
    await waitForTranscriptText(page, MOCK_REPLY)
    // The other chat starts a turn that keeps streaming until the test releases it.
    await send(page, BUSY)
    await fixture!.mock.waitForHeldStream()

    await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
    await page.waitForFunction(
      ([prior, surfaceSelector]: [string, string]) => {
        const surfaces = document.querySelectorAll(surfaceSelector)
        const active = surfaces[surfaces.length - 1]

        return (
          surfaces.length > 0 &&
          !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
        )
      },
      [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
      { timeout: 15_000 }
    )
    await send(page, REAL_CLARIFY_PROMPT)
    await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })

    await switchAwayAndBack(page, 2, /E2E_REAL_CLARIFY_TRIGGER|Untitled session/)

    await test.step('the other turn finishes while the question still waits', async () => {
      fixture!.mock.releaseHeldStream()
      await openSidebarSession(page, OTHER_SESSION_PROMPT, MOCK_REPLY)
      await waitForReplyCount(page, 2)
    })

    await switchAwayAndBack(page, 1, /E2E_REAL_CLARIFY_TRIGGER|Untitled session/)
    await answerCard(page, REAL_CLARIFY_QUESTIONS)
  })

  test('a chat restored by an app relaunch keeps the card across a tab switch', async () => {
    test.skip(process.env.E2E_CLARIFY_WIRE !== 'serve', 'needs a backend that outlives the app')
    let page = await boot({ extraConfig: SLOW_ANSWER_CONFIG })

    await send(page, OTHER_SESSION_PROMPT)
    await waitForTranscriptText(page, MOCK_REPLY)
    await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
    await page.waitForFunction(
      ([prior, surfaceSelector]: [string, string]) => {
        const surfaces = document.querySelectorAll(surfaceSelector)
        const active = surfaces[surfaces.length - 1]

        return (
          surfaces.length > 0 &&
          !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
        )
      },
      [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
      { timeout: 15_000 }
    )
    await send(page, 'E2E_RELAUNCH_SEED: a chat the app reopens on launch.')
    await waitForReplyCount(page, 1)

    await test.step('quit and relaunch the app (the backend keeps running)', async () => {
      page = await fixture!.relaunchApp!()
      await waitForAppReady(fixture!, 120_000)
      await page
        .locator('[data-slot="sidebar"] button')
        .filter({ hasText: /E2E_RELAUNCH_SEED/ })
        .first()
        .click()
      await waitForTranscriptText(page, 'E2E_RELAUNCH_SEED')
    })

    await send(page, REAL_CLARIFY_PROMPT)
    await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })

    await switchAwayAndBack(page, 2, /E2E_RELAUNCH_SEED/)
    await answerCard(page, REAL_CLARIFY_QUESTIONS)
  })

  test('a chat resumed after a backend restart keeps the card across a tab switch', async () => {
    test.skip(process.env.E2E_CLARIFY_WIRE !== 'serve', 'needs a backend the test can restart')
    const page = await boot()

    await send(page, OTHER_SESSION_PROMPT)
    await waitForTranscriptText(page, MOCK_REPLY)
    await page.locator('[data-slot="sidebar"] button[aria-label="New session"]').first().click()
    await page.waitForFunction(
      ([prior, surfaceSelector]: [string, string]) => {
        const surfaces = document.querySelectorAll(surfaceSelector)
        const active = surfaces[surfaces.length - 1]

        return (
          surfaces.length > 0 &&
          !(active?.querySelector('[data-slot="aui_thread-viewport"]')?.textContent ?? '').includes(prior)
        )
      },
      [OTHER_SESSION_PROMPT, SURFACE] as [string, string],
      { timeout: 15_000 }
    )
    await send(page, 'E2E_RESTART_SEED: a chat that outlives its backend.')
    await waitForReplyCount(page, 1)

    await test.step('restart the backend (its runtimes die; the client resumes)', async () => {
      await fixture!.restartBackend!()
      await page.waitForTimeout(3_000)
    })

    await send(page, CLARIFY_PROMPT)
    await expect(visibleCard(page)).toHaveCount(1, { timeout: 60_000 })

    for (let round = 1; round <= 2; round++) {
      await test.step(`switch away and back (${round})`, async () => {
        await openSidebarSession(page, OTHER_SESSION_PROMPT, MOCK_REPLY)
        await expect(visibleCard(page)).toHaveCount(0)
        await page
          .locator('[data-slot="sidebar"] button')
          .filter({ hasText: /E2E_RESTART_SEED/ })
          .first()
          .click()
        await expect(visibleCard(page)).toHaveCount(1, { timeout: 15_000 })
      })
    }

    await answerCard(page)
  })

  for (const sameTab of [false, true]) {
    test(`a question that arrives while the chat is in the background shows on return (${sameTab ? 'same tab' : 'tab switch'})`, async () => {
      const page = await boot({ mockServer: { holdFirstCompletionContaining: BATCH_CLARIFY_TRIGGER } })

      await clarifyInSecondTab(page, { awaitCard: false })
      // The clarify turn is parked at the mock; leave the chat before the question exists.
      await fixture!.mock.waitForHeldCompletion()

      if (sameTab) {
        await closeOtherTab(page, { cardVisible: false })
      }

      await openSidebarSession(page, OTHER_SESSION_PROMPT, MOCK_REPLY)
      fixture!.mock.releaseHeldStream()
      // Let the question land on the background chat (the released turn asks it at once).
      await page.waitForTimeout(3_000)

      await page
        .locator('[data-slot="sidebar"] button')
        .filter({ hasText: /E2E_BATCH_CLARIFY_TRIGGER|Untitled session/ })
        .first()
        .click()
      await expect(visibleCard(page)).toHaveCount(1, { timeout: 15_000 })

      await switchAwayAndBack(page, 2)
      await answerCard(page)
    })
  }
})
