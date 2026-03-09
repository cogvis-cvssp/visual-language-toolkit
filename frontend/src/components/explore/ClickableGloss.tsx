import { useState } from 'react'
import { GlossVideoPopup } from './GlossVideoPopup'
import { formatLabel } from '@/lib/tierColors'

interface ClickableGlossProps {
  gloss: string
  className?: string
  /** Tier category – controls case formatting (gloss→UPPER, nonmanual→lower) */
  category?: string
}

export function ClickableGloss({ gloss, className, category }: ClickableGlossProps) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className={className ?? 'hover:underline cursor-pointer font-mono text-left'}
      >
        {formatLabel(gloss, category)}
      </button>
      <GlossVideoPopup open={open} onOpenChange={setOpen} gloss={gloss} />
    </>
  )
}
