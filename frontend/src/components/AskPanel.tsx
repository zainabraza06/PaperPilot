import { useEffect, useRef, useState } from 'react'

import { ask } from '@/lib/api'
import type { AskResponse } from '@/types/domain'

import { AnswerView } from './AnswerView'
import { QuestionForm } from './QuestionForm'

/** Ask a question of the current result set. */
export function AskPanel({
  paperIds,
  onOpenSource,
}: {
  paperIds: string[]
  onOpenSource: (paperId: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<AskResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const inFlight = useRef<AbortController | null>(null)

  useEffect(() => () => inFlight.current?.abort(), [])

  async function handleAsk(question: string) {
    const controller = new AbortController()
    inFlight.current = controller
    setBusy(true)
    setError(null)
    setAnswer(null)
    try {
      setAnswer(await ask(question, paperIds, controller.signal))
    } catch (caught: unknown) {
      if (controller.signal.aborted) return
      setError(caught instanceof Error ? caught.message : 'Could not get an answer.')
    }
    setBusy(false)
  }

  return (
    <section className="surface-panel space-y-3 p-4">
      <h2 className="text-sm font-semibold text-strong">Ask these papers</h2>
      <QuestionForm
        label="Question about these papers"
        placeholder="What are the main limitations?"
        action="Ask"
        busy={busy}
        onAsk={(question) => void handleAsk(question)}
      />
      <div aria-live="polite">
        {error ? <p className="text-sm text-critical">{error}</p> : null}
        {answer ? <AnswerView answer={answer} onOpenSource={onOpenSource} /> : null}
      </div>
    </section>
  )
}
