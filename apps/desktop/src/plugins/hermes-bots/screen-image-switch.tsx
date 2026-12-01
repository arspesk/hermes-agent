/**
 * The pending default-image switch card — a bot whose image changed while it was stopped.
 *
 * Both answers pin an image server-side (`display.decide_image_switch`), so the card disappears
 * after either one; picking "keep" leaves the container to be recreated on the next terminal use.
 * Lifted out of `screen-pane.tsx` so that pane keeps only the one branch.
 */

import { Button, Codicon, GlyphSpinner } from '@hermes/plugin-sdk'

import type { useBots } from './i18n'
import type { DisplayStatus } from './screen-connection'

interface ImageSwitchCardProps {
  busy: boolean
  error: string | null
  onDecide: (approve: boolean) => void
  sw: NonNullable<DisplayStatus['image_switch']>
  t: ReturnType<typeof useBots>
}

export function ImageSwitchCard(props: ImageSwitchCardProps) {
  const { busy, error, onDecide, sw, t } = props

  return (
    <div className="grid min-h-48 place-items-center p-6 text-center">
      <div className="flex max-w-md flex-col items-center gap-2">
        <div className="text-sm font-medium">{t.screen.imageSwitchTitle}</div>
        <div className="text-xs text-muted-foreground">
          {t.screen.imageSwitchBody(sw.current_image, sw.target_image)}
        </div>
        <div className="flex gap-2">
          <Button disabled={busy} onClick={() => onDecide(true)} size="sm">
            {busy ? <GlyphSpinner /> : <Codicon name="arrow-swap" />}
            {t.screen.imageSwitchApprove}
          </Button>
          <Button disabled={busy} onClick={() => onDecide(false)} size="sm" variant="ghost">
            {t.screen.imageSwitchKeep}
          </Button>
        </div>
        {error ? <div className="text-xs text-red-500">{error}</div> : null}
      </div>
    </div>
  )
}
