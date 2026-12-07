import { useState } from 'react'

import { Spinner } from './primitives'

export function QuestionForm({
  label,
  placeholder,
  action,
  busy,
  onAsk,
}: {
  label: string
  placeholder: string
  action: string
  busy: boolean
  onAsk: (question: string) => void
}) {
  const [value, setValue] = useState('')
  const ready = value.trim().length >= 3 && !busy

  return (
    <form
      className="flex gap-2"
      onSubmit={(event) => {
        event.preventDefault()
        if (ready) onAsk(value.trim())
      }}
    >
      <input
        value={value}
        onChange={(event) => setValue(event.target.value)}
        aria-label={label}
        placeholder={placeholder}
        maxLength={500}
        className="min-w-0 flex-1 rounded-lg border border-control bg-surface px-3 py-2 text-sm text-strong placeholder:text-faint focus:border-accent-500 focus:ring-accent-500"
      />
      <button
        type="submit"
        disabled={!ready}
        className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-accent-600 px-4 text-sm font-semibold text-accent-fg transition hover:bg-accent-500 disabled:cursor-not-allowed disabled:opacity-40"
      >
        {busy ? <Spinner className="h-4 w-4" /> : null}
        {action}
      </button>
    </form>
  )
}
